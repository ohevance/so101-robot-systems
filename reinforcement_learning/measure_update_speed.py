"""신경망의 계산을 CPU와 GPU에서 1초에 몇 번 할 수 있는지 측정한다.

3가지를 측정한다. 환경은 실행하지 않고, 모은 경험 대신 무작위 숫자를 쓴다(신경망의 계산 시간만 측정한다).

- SAC의 한 스텝에서 환경을 뺀 것: 명령 하나 계산하기, 저장한 경험에서 256개 고르기, 신경망 한 번 업데이트하기.
  학습 스크립트(train_reach_policy_with_sac.py)와 sac.py의 함수를 그대로 호출한다.
- PPO의 신경망(은닉층 64개씩 2개)으로 관측 8개의 명령과 가치를 한 번 계산하기(경험을 모을 때 스텝마다 하는 일).
- PPO의 신경망을 경험 64개(미니배치 하나)로 한 번 업데이트하기.

GPU는 PyTorch가 쓸 수 있을 때만 측정한다. GPU에서 측정하다가 오류가 나면 그 오류를 출력하고 CPU의 값만 적는다.
둘 다 측정했으면 마지막에 GPU가 CPU의 몇 배인지 적는다.

실행: python measure_update_speed.py [--measurement-duration-s 10]
"""

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy
import torch
from ppo import ActorCriticNetworks
from sac import ReplayBuffer, SacNetworks, SacSettings, make_optimizers, update_networks
from so101_reach_environment import OBSERVATION_SIZE, REACHING_JOINT_COUNT
from train_reach_policy_with_sac import make_empty_result, sample_action

DEFAULT_MEASUREMENT_DURATION_S = 10.0
MEASUREMENT_SEED = 1
CPU_DEVICE_NAME = "cpu"
GPU_DEVICE_NAME = "cuda"
TORCH_THREAD_COUNT = 1
REPLAY_BUFFER_STEP_COUNT = 10_000
WARMUP_REPETITION_COUNT = 50
REPETITIONS_PER_TIME_CHECK = 20
PPO_ENVIRONMENT_COUNT = 8
PPO_BATCH_SIZE = 64
PPO_LEARNING_RATE = 3e-4


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="신경망의 계산이 CPU와 GPU에서 1초에 몇 번 되는지 측정한다.")
    parser.add_argument(
        "--measurement-duration-s",
        type=float,
        default=DEFAULT_MEASUREMENT_DURATION_S,
        help="한 가지를 측정하는 시간(초)",
    )
    return parser.parse_args()


def wait_for_gpu(device: torch.device) -> None:
    """GPU에 맡긴 계산이 다 끝날 때까지 기다린다. GPU는 계산을 받아 두고 바로 응답하므로, 시간을 측정하려면 기다려야
    한다."""
    if device.type == GPU_DEVICE_NAME:
        torch.cuda.synchronize()


def measure_repetitions_per_second(
    run_repetition: Callable[[], None], device: torch.device, duration_s: float
) -> float:
    """같은 계산을 정해진 시간 동안 반복하고, 1초에 몇 번 했는지 돌려준다. 측정하기 전에 50번을 먼저 실행해 둔다."""
    for _ in range(WARMUP_REPETITION_COUNT):
        run_repetition()
    wait_for_gpu(device)
    start_time_s = time.monotonic()
    repetitions = 0
    while time.monotonic() - start_time_s < duration_s:
        for _ in range(REPETITIONS_PER_TIME_CHECK):
            run_repetition()
        repetitions += REPETITIONS_PER_TIME_CHECK
    wait_for_gpu(device)
    return repetitions / (time.monotonic() - start_time_s)


class SacStepBenchmark:
    """SAC의 학습 한 스텝에서 환경을 뺀 계산을 반복할 수 있게 모은 것."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.settings = SacSettings()
        self.random_generator = numpy.random.default_rng(MEASUREMENT_SEED)
        self.networks = SacNetworks(OBSERVATION_SIZE, REACHING_JOINT_COUNT, device)
        self.optimizers = make_optimizers(self.networks, self.settings)
        self.memory = ReplayBuffer(REPLAY_BUFFER_STEP_COUNT, OBSERVATION_SIZE, REACHING_JOINT_COUNT)
        for _ in range(REPLAY_BUFFER_STEP_COUNT):
            observation = self.random_generator.normal(size=OBSERVATION_SIZE).astype(numpy.float32)
            action = self.random_generator.uniform(-1.0, 1.0, size=REACHING_JOINT_COUNT).astype(numpy.float32)
            reward = float(self.random_generator.normal())
            self.memory.add(observation, action, reward, observation, is_terminated=False)
        self.observation = self.random_generator.normal(size=OBSERVATION_SIZE).astype(numpy.float32)
        self.result = make_empty_result()
        self.step_number = 0

    def run_once(self) -> None:
        self.step_number += 1
        sample_action(self.networks, self.observation, self.device)
        batch = self.memory.sample_batch(self.settings.batch_size, self.random_generator, self.device)
        self.result = update_networks(
            self.networks, self.optimizers, batch, self.settings, self.step_number, self.result
        )


class PpoBenchmark:
    """PPO의 신경망으로 하는 계산 2가지를 반복할 수 있게 모은 것."""

    def __init__(self, device: torch.device) -> None:
        self.networks = ActorCriticNetworks(OBSERVATION_SIZE, REACHING_JOINT_COUNT).to(device)
        self.optimizer = torch.optim.Adam(self.networks.parameters(), lr=PPO_LEARNING_RATE)
        self.environment_observations = torch.randn(PPO_ENVIRONMENT_COUNT, OBSERVATION_SIZE, device=device)
        self.batch_observations = torch.randn(PPO_BATCH_SIZE, OBSERVATION_SIZE, device=device)
        self.batch_actions = torch.randn(PPO_BATCH_SIZE, REACHING_JOINT_COUNT, device=device)

    def run_inference_once(self) -> None:
        """관측 8개의 명령을 확률분포에서 고르고 가치를 계산한다. 결과는 학습할 때처럼 CPU의 numpy 배열로 가져온다."""
        with torch.no_grad():
            distribution = self.networks.make_action_distribution(self.environment_observations)
            actions = distribution.sample()
            values = self.networks.predict_value(self.environment_observations)
        actions.cpu().numpy()
        values.cpu().numpy()

    def run_update_once(self) -> None:
        """경험 64개로 확률의 로그와 가치를 계산하고, 기울기를 구해 신경망을 한 번 업데이트한다."""
        distribution = self.networks.make_action_distribution(self.batch_observations)
        log_probabilities = distribution.log_prob(self.batch_actions).sum(dim=1)
        values = self.networks.predict_value(self.batch_observations)
        loss = -log_probabilities.mean() + values.pow(2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


@dataclass
class DeviceSpeeds:
    """한 장치(CPU나 GPU)에서 측정한 3가지 계산의 1초당 횟수."""

    sac_steps_per_second: float
    ppo_inferences_per_second: float
    ppo_updates_per_second: float


def measure_device(device_name: str, duration_s: float) -> DeviceSpeeds:
    """한 장치에서 3가지를 측정해 출력하고, 측정한 값을 돌려준다."""
    device = torch.device(device_name)
    torch.manual_seed(MEASUREMENT_SEED)
    sac_benchmark = SacStepBenchmark(device)
    ppo_benchmark = PpoBenchmark(device)
    device_speeds = DeviceSpeeds(
        sac_steps_per_second=measure_repetitions_per_second(sac_benchmark.run_once, device, duration_s),
        ppo_inferences_per_second=measure_repetitions_per_second(ppo_benchmark.run_inference_once, device, duration_s),
        ppo_updates_per_second=measure_repetitions_per_second(ppo_benchmark.run_update_once, device, duration_s),
    )
    device_label = f"  [{device_name}]"
    print(
        f"{device_label} SAC의 한 스텝에서 환경을 뺀 것(명령 계산, 경험 256개 고르기, 업데이트 한 번):"
        f" 1초에 {device_speeds.sac_steps_per_second:,.0f}번",
        flush=True,
    )
    print(
        f"{device_label} PPO의 신경망으로 관측 8개의 명령과 가치:"
        f" 1초에 {device_speeds.ppo_inferences_per_second:,.0f}번",
        flush=True,
    )
    print(
        f"{device_label} PPO의 신경망을 경험 64개로 한 번 업데이트:"
        f" 1초에 {device_speeds.ppo_updates_per_second:,.0f}번",
        flush=True,
    )
    return device_speeds


def print_speed_ratios(cpu_speeds: DeviceSpeeds, gpu_speeds: DeviceSpeeds) -> None:
    """GPU의 1초당 횟수를 CPU의 1초당 횟수로 나눈 값. 1보다 크면 GPU가 빠르다."""
    sac_speed_ratio = gpu_speeds.sac_steps_per_second / cpu_speeds.sac_steps_per_second
    action_speed_ratio = gpu_speeds.ppo_inferences_per_second / cpu_speeds.ppo_inferences_per_second
    batch_speed_ratio = gpu_speeds.ppo_updates_per_second / cpu_speeds.ppo_updates_per_second
    print(
        f"  GPU는 CPU(스레드 1개)의 몇 배인가: SAC의 한 스텝 {sac_speed_ratio:.2f}배"
        f", PPO의 명령과 가치 {action_speed_ratio:.2f}배, PPO의 업데이트 한 번 {batch_speed_ratio:.2f}배"
    )


def main() -> None:
    arguments = parse_arguments()
    torch.set_num_threads(TORCH_THREAD_COUNT)
    print(f"[속도] 한 가지를 {arguments.measurement_duration_s:.0f}초씩 측정합니다.")
    print(f"  PyTorch {torch.__version__}, CPU의 스레드 {torch.get_num_threads()}개")
    cpu_speeds = measure_device(CPU_DEVICE_NAME, arguments.measurement_duration_s)
    if not torch.cuda.is_available():
        print("  [cuda] PyTorch가 GPU를 쓸 수 없어 측정하지 않았습니다.")
        return
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    try:
        gpu_speeds = measure_device(GPU_DEVICE_NAME, arguments.measurement_duration_s)
    except RuntimeError as error:
        print(f"  [cuda] 측정하다가 오류가 났습니다: {str(error).splitlines()[0]}")
        return
    print_speed_ratios(cpu_speeds, gpu_speeds)


if __name__ == "__main__":
    main()
