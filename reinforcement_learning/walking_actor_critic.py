"""Isaac Lab에서 학습한 보행의 두 신경망, 액터(actor)와 크리틱(critic)을 불러와서 입력을 늘린다.

액터는 모터에 보낼 명령(action)을 정하는 신경망(정책)이고, 크리틱은 지금 상태가 얼마나 좋은지 예측하는 신경망이다.
지연을 넣어 학습하는 액터는 직전에 보낸 명령 3개를 입력으로 받는다. 아직 모터에 도착하지 않은 명령이 무엇인지 알아야
하기 때문이다.
크리틱은 지금의 지연이 몇 스텝인지도 입력으로 받는다. 크리틱은 학습할 때만 쓰므로, 실제 로봇이 알 수 없는 값을
받아도 된다.

새로 늘린 입력에 곱하는 가중치는 0에서 시작한다. 그래서 입력을 늘린 직후의 신경망은 원래 신경망과 똑같은 값을 낸다.
이미 학습한 것을 잃지 않고 거기서부터 추가로 학습한다.
"""

import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch

POLICY_FILE_NAME = "policy.pt"
# 액터와 크리틱을 함께 저장한 파일(체크포인트). 이 파일을 읽어서 추가 학습을 이어 갈 수 있다.
CHECKPOINT_FILE_NAME = "networks.pt"
# Isaac Lab이 저장한 체크포인트(model_<번호>.pt)에 들어 있는 층의 이름. 층과 층 사이에는 ELU가 있다.
LAYER_NAMES = ("mlp.0", "mlp.2", "mlp.4", "mlp.6")
# torch.jit.save가 소스 파일의 경로와 줄 번호를 적어 두는 기록의 이름은 이 글자로 끝난다.
DEBUG_RECORD_SUFFIX = ".debug_pkl"
MIN_ACTION_STANDARD_DEVIATION = 0.05


@dataclass(frozen=True)
class ObservationLayout:
    """신경망의 입력이 종류별로 몇 개씩인지. 관측 배열에는 이 순서로 놓인다."""

    original_size: int  # Isaac Lab에서 학습할 때의 관측
    action_history_size: int  # 그 이전에 보낸 명령들
    privileged_size: int  # 크리틱만 받는 값(지금의 지연)


def build_network(state_dict: dict[str, torch.Tensor], extra_input_count: int) -> torch.nn.Sequential:
    """체크포인트에서 층을 읽어 신경망을 만든다. 첫 층에는 늘린 입력의 자리를 가중치 0으로 추가한다."""
    layers: list[torch.nn.Module] = []
    for name in LAYER_NAMES:
        weight, bias = state_dict[f"{name}.weight"], state_dict[f"{name}.bias"]
        if name == LAYER_NAMES[0]:
            weight = torch.cat([weight, torch.zeros(weight.shape[0], extra_input_count)], dim=1)
        layer = torch.nn.Linear(weight.shape[1], weight.shape[0])
        layer.weight.data.copy_(weight)
        layer.bias.data.copy_(bias)
        layers += [layer, torch.nn.ELU()]
    return torch.nn.Sequential(*layers[:-1])


class ActorCritic(torch.nn.Module):
    """액터와 크리틱. 이 저장소의 PPO(ppo.py)가 학습시킬 수 있는 모양으로 만든다."""

    def __init__(self, pretrained_path: Path, layout: ObservationLayout) -> None:
        super().__init__()
        pretrained = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        actor_state, critic_state = pretrained["actor_state_dict"], pretrained["critic_state_dict"]
        self.layout = layout
        self.actor = build_network(actor_state, layout.action_history_size)
        self.critic = build_network(critic_state, layout.action_history_size + layout.privileged_size)
        self.log_action_standard_deviation = torch.nn.Parameter(torch.log(actor_state["distribution.std_param"]))

    def make_action_distribution(self, observations: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor(observations[:, : -self.layout.privileged_size])
        standard_deviation = torch.exp(self.log_action_standard_deviation).clamp(min=MIN_ACTION_STANDARD_DEVIATION)
        return torch.distributions.Normal(mean, standard_deviation.expand_as(mean))

    def predict_value(self, observations: torch.Tensor) -> torch.Tensor:
        return self.critic(observations).squeeze(-1)


def strip_source_paths(path: Path) -> None:
    """저장한 정책 파일에서 소스 파일의 경로와 줄 번호 기록을 지운다. 신경망의 계산은 바뀌지 않는다.

    torch.jit.save는 계산마다 그 계산이 적힌 소스 파일의 경로를 함께 저장한다. 그대로 두면 학습한 PC의 폴더 이름이
    파일에 남는다. 이 기록은 오류가 났을 때 몇 번째 줄인지 알려 주는 데만 쓰이고, 정책을 실행하는 데는 쓰이지 않는다.
    """
    stripped_path = path.with_name(path.name + ".cleaned")
    with zipfile.ZipFile(path) as source_archive, zipfile.ZipFile(stripped_path, "w") as stripped_archive:
        for record in source_archive.infolist():
            if record.filename.endswith(DEBUG_RECORD_SUFFIX):
                continue
            stripped_archive.writestr(record, source_archive.read(record.filename), compress_type=record.compress_type)
    stripped_path.replace(path)


def save_checkpoint(actor_critic: ActorCritic, directory: Path) -> None:
    """액터와 크리틱을 저장한다. 파일은 두 개다.

    policy.pt에는 액터만 들어 있다. 평가 프로그램(evaluate_walking_in_mujoco.py)이 Isaac Lab의 정책 파일과 같은 방법으로
    읽는다. networks.pt에는 액터와 크리틱이 함께 들어 있다. 추가 학습을 이어 갈 때 읽는다.
    """
    actor = actor_critic.actor
    traced = torch.jit.trace(actor, torch.zeros(1, actor[0].in_features))
    policy_path = directory / POLICY_FILE_NAME
    torch.jit.save(traced, str(policy_path))
    strip_source_paths(policy_path)
    torch.save(actor_critic.state_dict(), directory / CHECKPOINT_FILE_NAME)


def load_checkpoint(actor_critic: ActorCritic, directory: Path) -> None:
    """저장해 둔 체크포인트(networks.pt)를 읽는다. 추가 학습한 신경망에서 학습을 이어 갈 때 쓴다."""
    actor_critic.load_state_dict(torch.load(directory / CHECKPOINT_FILE_NAME, map_location="cpu", weights_only=True))
