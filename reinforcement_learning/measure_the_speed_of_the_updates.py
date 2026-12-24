"""신경망의 계산이 CPU와 GPU에서 1초에 몇 번 되는지 잰다.

재는 것은 셋이다. 환경은 돌리지 않고, 겪은 경험 대신 고르게 뽑은 숫자를 쓴다(신경망의 계산만 본다).

- SAC의 한 스텝에서 환경을 뺀 것: 행동 하나 뽑기, 모아 둔 것에서 묶음 256개 뽑기, 갱신 한 번.
  학습 스크립트(train_so101_reach_with_sac.py)와 sac.py의 함수를 그대로 부른다.
- PPO의 신경망(은닉층 64개씩 둘)으로 관측 8개의 행동과 가치를 한 번 내는 계산(경험을 모을 때 스텝마다 하는 일).
- PPO의 신경망으로 묶음 64개의 기울기를 한 번 구해 고치는 계산(고칠 때 묶음마다 하는 일).

GPU는 PyTorch가 쓸 수 있을 때만 잰다. GPU에서 재다가 오류가 나면 그 오류를 찍고 CPU의 값만 남긴다.
둘 다 쟀으면 끝에 GPU가 CPU의 몇 배인지 적는다.

실행: python measure_the_speed_of_the_updates.py [--seconds 10]
"""

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy
import torch
from ppo import PolicyAndValueNetworks
from sac import MemoryOfExperience, NetworksOfSac, SettingsOfSac, optimizers_for, update_the_networks
from so101_reach_environment import NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_REACHING_JOINTS
from train_so101_reach_with_sac import action_with_noise, result_before_the_first_update

DEFAULT_SECONDS_OF_ONE_MEASUREMENT = 10.0
SEED_OF_THE_MEASUREMENT = 1
NAME_OF_THE_CPU = "cpu"
NAME_OF_THE_GPU = "cuda"
NUMBER_OF_THREADS_OF_TORCH = 1
STEPS_IN_THE_MEMORY = 10_000
REPETITIONS_BEFORE_THE_MEASUREMENT = 50
REPETITIONS_BETWEEN_LOOKS_AT_THE_CLOCK = 20
ENVIRONMENTS_OF_PPO = 8
SIZE_OF_A_BATCH_OF_PPO = 64
LEARNING_RATE_OF_PPO = 3e-4


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="신경망의 계산이 CPU와 GPU에서 1초에 몇 번 되는지 잰다.")
    parser.add_argument(
        "--seconds", type=float, default=DEFAULT_SECONDS_OF_ONE_MEASUREMENT, help="한 가지를 재는 시간(초)"
    )
    return parser.parse_args()


def wait_for_the_gpu(device: torch.device) -> None:
    """GPU에 맡긴 계산이 다 끝나기를 기다린다. GPU는 일을 받아 두고 바로 돌아오므로, 시간을 재려면 기다려야 한다."""
    if device.type == NAME_OF_THE_GPU:
        torch.cuda.synchronize()


def repetitions_per_second(one_repetition: Callable[[], None], device: torch.device, seconds: float) -> float:
    """같은 계산을 정해 둔 시간 동안 되풀이하고, 1초에 몇 번 했는지 돌려준다. 재기 전에 50번을 먼저 돌려 둔다."""
    for _ in range(REPETITIONS_BEFORE_THE_MEASUREMENT):
        one_repetition()
    wait_for_the_gpu(device)
    started_at = time.monotonic()
    repetitions = 0
    while time.monotonic() - started_at < seconds:
        for _ in range(REPETITIONS_BETWEEN_LOOKS_AT_THE_CLOCK):
            one_repetition()
        repetitions += REPETITIONS_BETWEEN_LOOKS_AT_THE_CLOCK
    wait_for_the_gpu(device)
    return repetitions / (time.monotonic() - started_at)


class StepOfSacWithoutTheEnvironment:
    """SAC의 학습 한 스텝에서 환경을 뺀 것을 되풀이할 수 있게 묶은 것."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.settings = SettingsOfSac()
        self.random_numbers = numpy.random.default_rng(SEED_OF_THE_MEASUREMENT)
        self.networks = NetworksOfSac(NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_REACHING_JOINTS, device)
        self.optimizers = optimizers_for(self.networks, self.settings)
        self.memory = MemoryOfExperience(STEPS_IN_THE_MEMORY, NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_REACHING_JOINTS)
        for _ in range(STEPS_IN_THE_MEMORY):
            observation = self.random_numbers.normal(size=NUMBER_OF_OBSERVED_VALUES).astype(numpy.float32)
            action = self.random_numbers.uniform(-1.0, 1.0, size=NUMBER_OF_REACHING_JOINTS).astype(numpy.float32)
            reward = float(self.random_numbers.normal())
            self.memory.add(observation, action, reward, observation, ended_by_itself=False)
        self.observation = self.random_numbers.normal(size=NUMBER_OF_OBSERVED_VALUES).astype(numpy.float32)
        self.result = result_before_the_first_update()
        self.number_of_the_step = 0

    def run_once(self) -> None:
        self.number_of_the_step += 1
        action_with_noise(self.networks, self.observation, self.device)
        batch = self.memory.random_batch(self.settings.size_of_a_batch, self.random_numbers, self.device)
        self.result = update_the_networks(
            self.networks, self.optimizers, batch, self.settings, self.number_of_the_step, self.result
        )


class CalculationsOfPpo:
    """PPO의 신경망으로 하는 계산 둘을 되풀이할 수 있게 묶은 것."""

    def __init__(self, device: torch.device) -> None:
        self.networks = PolicyAndValueNetworks(NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_REACHING_JOINTS).to(device)
        self.optimizer = torch.optim.Adam(self.networks.parameters(), lr=LEARNING_RATE_OF_PPO)
        self.observations_of_the_environments = torch.randn(
            ENVIRONMENTS_OF_PPO, NUMBER_OF_OBSERVED_VALUES, device=device
        )
        self.observations_of_a_batch = torch.randn(SIZE_OF_A_BATCH_OF_PPO, NUMBER_OF_OBSERVED_VALUES, device=device)
        self.actions_of_a_batch = torch.randn(SIZE_OF_A_BATCH_OF_PPO, NUMBER_OF_REACHING_JOINTS, device=device)

    def give_actions_and_values_once(self) -> None:
        """관측 8개의 행동을 뽑고 가치를 낸다. 결과는 학습 때처럼 CPU의 numpy 배열로 가져온다."""
        with torch.no_grad():
            distribution = self.networks.distribution_of_the_actions(self.observations_of_the_environments)
            actions = distribution.sample()
            values = self.networks.value_of(self.observations_of_the_environments)
        actions.cpu().numpy()
        values.cpu().numpy()

    def update_with_one_batch_once(self) -> None:
        """묶음 64개로 확률의 로그와 가치를 내고, 기울기를 구해 한 번 고친다."""
        distribution = self.networks.distribution_of_the_actions(self.observations_of_a_batch)
        logarithms = distribution.log_prob(self.actions_of_a_batch).sum(dim=1)
        values = self.networks.value_of(self.observations_of_a_batch)
        loss = -logarithms.mean() + values.pow(2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


@dataclass
class SpeedsOnOneDevice:
    """한 곳(CPU나 GPU)에서 잰 세 가지의 1초당 횟수."""

    steps_of_sac_without_the_environment: float
    actions_and_values_of_ppo: float
    updates_of_ppo_with_one_batch: float


def measure_on(name_of_the_device: str, seconds: float) -> SpeedsOnOneDevice:
    """한 곳에서 세 가지를 재서 찍고, 잰 값을 돌려준다."""
    device = torch.device(name_of_the_device)
    torch.manual_seed(SEED_OF_THE_MEASUREMENT)
    step_of_sac = StepOfSacWithoutTheEnvironment(device)
    calculations_of_ppo = CalculationsOfPpo(device)
    speeds = SpeedsOnOneDevice(
        steps_of_sac_without_the_environment=repetitions_per_second(step_of_sac.run_once, device, seconds),
        actions_and_values_of_ppo=repetitions_per_second(
            calculations_of_ppo.give_actions_and_values_once, device, seconds
        ),
        updates_of_ppo_with_one_batch=repetitions_per_second(
            calculations_of_ppo.update_with_one_batch_once, device, seconds
        ),
    )
    place = f"  [{name_of_the_device}]"
    print(
        f"{place} SAC의 한 스텝에서 환경을 뺀 것(행동 뽑기, 묶음 256개 뽑기, 갱신 한 번):"
        f" 1초에 {speeds.steps_of_sac_without_the_environment:,.0f}번",
        flush=True,
    )
    print(
        f"{place} PPO의 신경망으로 관측 8개의 행동과 가치: 1초에 {speeds.actions_and_values_of_ppo:,.0f}번", flush=True
    )
    print(
        f"{place} PPO의 신경망을 묶음 64개로 한 번 고침: 1초에 {speeds.updates_of_ppo_with_one_batch:,.0f}번",
        flush=True,
    )
    return speeds


def print_the_ratios(speeds_on_the_cpu: SpeedsOnOneDevice, speeds_on_the_gpu: SpeedsOnOneDevice) -> None:
    """GPU의 1초당 횟수를 CPU의 1초당 횟수로 나눈 값. 1보다 크면 GPU가 빠르다."""
    ratio_of_sac = (
        speeds_on_the_gpu.steps_of_sac_without_the_environment / speeds_on_the_cpu.steps_of_sac_without_the_environment
    )
    ratio_of_the_actions = speeds_on_the_gpu.actions_and_values_of_ppo / speeds_on_the_cpu.actions_and_values_of_ppo
    ratio_of_the_batches = (
        speeds_on_the_gpu.updates_of_ppo_with_one_batch / speeds_on_the_cpu.updates_of_ppo_with_one_batch
    )
    print(
        f"  GPU는 CPU(스레드 1개)의 몇 배인가: SAC의 한 스텝 {ratio_of_sac:.2f}배"
        f", PPO의 행동과 가치 {ratio_of_the_actions:.2f}배, PPO의 한 번 고침 {ratio_of_the_batches:.2f}배"
    )


def main() -> None:
    arguments = parsed_arguments()
    torch.set_num_threads(NUMBER_OF_THREADS_OF_TORCH)
    print(f"[속도] 한 가지를 {arguments.seconds:.0f}초씩 잽니다.")
    print(f"  PyTorch {torch.__version__}, CPU의 스레드 {torch.get_num_threads()}개")
    speeds_on_the_cpu = measure_on(NAME_OF_THE_CPU, arguments.seconds)
    if not torch.cuda.is_available():
        print("  [cuda] PyTorch가 GPU를 쓸 수 없어 재지 않았습니다.")
        return
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    try:
        speeds_on_the_gpu = measure_on(NAME_OF_THE_GPU, arguments.seconds)
    except RuntimeError as error:
        print(f"  [cuda] 재다가 오류가 났습니다: {str(error).splitlines()[0]}")
        return
    print_the_ratios(speeds_on_the_cpu, speeds_on_the_gpu)


if __name__ == "__main__":
    main()
