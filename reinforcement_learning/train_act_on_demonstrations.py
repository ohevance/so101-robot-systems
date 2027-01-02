"""시뮬레이션에서 재생한 시범으로 ACT를 학습한다.

1. 추정한 장면에서 시범 49개를 재생해서, 성공한 것을 모은다.
2. 시범의 수를 늘린다(데이터 증강). 팔의 시작 자세와 블록의 위치를 조금씩 바꿔 20번씩 더 재생하고, 성공한 것만 더한다.
3. 스텝마다 (관절 각도, 블록의 위치와 방향)과 앞으로 100스텝의 관절 목표를 한 쌍으로 묶는다.
4. ACT를 학습한다. 학습할 때 줄이려는 값(손실, loss)은 LeRobot의 것을 그대로 쓴다
   (목표와의 차이의 절댓값, 그리고 VAE의 KL 항).

    python train_act_on_demonstrations.py --scene <장면 json> --motors <모터 json> --output <결과 폴더> --seed 1
"""

import argparse
import csv
import time
from pathlib import Path

import numpy
import torch
from act_imitation_policy import (
    ACTION_KEY,
    ACTION_PADDING_KEY,
    ActImitationPolicy,
    ActSettings,
    build_act_network,
    compute_normalization_statistics,
    save_imitation_policy,
)
from demonstration_selection import (
    TrainingDemonstration,
    augment_demonstrations,
    collect_successful_demonstrations,
    save_demonstration_csv,
)
from motors_of_the_so101 import load_the_motors
from real_table_environment import load_scene

IMITATION_FILE_NAME = "act.pt"
TRAINING_LOG_NAME = "training_log.csv"
DEMONSTRATION_CSV_NAME = "demonstrations_that_were_learned.csv"

DEFAULT_AUGMENTATION_ROUNDS = 20
DEFAULT_TRAINING_STEPS = 20_000
DEFAULT_BATCH_SIZE = 64
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
MAX_GRADIENT_NORM = 10.0
STEPS_BETWEEN_LOG_LINES = 500
GPU_DEVICE = "cuda"


class DemonstrationSampler:
    """시범들에서 스텝을 같은 확률로 무작위로 골라, 그 스텝의 관측과 그 뒤의 관절 목표(명령 묶음)를 돌려준다."""

    def __init__(self, demonstrations: list[TrainingDemonstration], chunk_steps: int, seed: int) -> None:
        self.observations = numpy.concatenate([demonstration.observations for demonstration in demonstrations])
        self.chunk_steps = chunk_steps
        self.random_generator = numpy.random.default_rng(seed)
        targets = []
        chunk_indices = []
        is_padding = []
        start_index = 0
        for demonstration in demonstrations:
            demonstration_steps = len(demonstration.desired_targets)
            targets.append(demonstration.desired_targets)
            step_indices = numpy.arange(demonstration_steps)[:, None] + numpy.arange(chunk_steps)[None, :]
            chunk_indices.append(start_index + numpy.minimum(step_indices, demonstration_steps - 1))
            is_padding.append(step_indices >= demonstration_steps)
            start_index += demonstration_steps
        self.targets = numpy.concatenate(targets)
        self.chunk_indices = numpy.concatenate(chunk_indices)
        self.is_padding = numpy.concatenate(is_padding)

    def sample_batch(self, batch_size: int) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        sample_indices = self.random_generator.integers(0, len(self.observations), batch_size)
        action_chunks = self.targets[self.chunk_indices[sample_indices]]
        return self.observations[sample_indices], action_chunks, self.is_padding[sample_indices]


def main() -> None:
    parser = argparse.ArgumentParser(description="시뮬레이션에서 재생한 시범으로 ACT를 학습한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=DEFAULT_TRAINING_STEPS)
    parser.add_argument("--augmentation-rounds", type=int, default=DEFAULT_AUGMENTATION_ROUNDS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--model-width", type=int, default=ActSettings.model_width)
    parser.add_argument("--feedforward-width", type=int, default=ActSettings.feedforward_width)
    parser.add_argument("--without-vae", action="store_true", help="VAE를 쓰지 않는다(CPU로 학습할 때)")
    parser.add_argument("--device", default=GPU_DEVICE)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    scene = load_scene(arguments.scene)
    motors = load_the_motors(arguments.motors)
    demonstrations = collect_successful_demonstrations(scene, motors)
    original_count = len(demonstrations)
    demonstrations += augment_demonstrations(scene, motors, arguments.augmentation_rounds, arguments.seed)
    save_demonstration_csv(demonstrations, arguments.output / DEMONSTRATION_CSV_NAME)
    settings = ActSettings(
        model_width=arguments.model_width,
        feedforward_width=arguments.feedforward_width,
        uses_vae=not arguments.without_vae,
    )
    sampler = DemonstrationSampler(demonstrations, settings.chunk_steps, arguments.seed)
    print(
        f"학습에 쓸 시범 {original_count}개에, 조금씩 바꿔 재생한 것을 더해 모두 {len(demonstrations)}개. "
        f"스텝 {len(sampler.observations):,}개",
        flush=True,
    )

    torch.manual_seed(arguments.seed)
    statistics = compute_normalization_statistics(sampler.observations, sampler.targets)
    policy = ActImitationPolicy(build_act_network(settings, arguments.device), statistics, settings, arguments.device)
    network = policy.network
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        fused=arguments.device == GPU_DEVICE,
    )
    log_rows = []
    start_time_s = time.monotonic()
    network.train()
    for step in range(1, arguments.steps + 1):
        observations, action_chunks, is_padding = sampler.sample_batch(arguments.batch_size)
        batch = policy.build_network_inputs(observations)
        normalized_chunks = (action_chunks - statistics.target_mean) / statistics.target_standard_deviation
        batch[ACTION_KEY] = torch.as_tensor(normalized_chunks, dtype=torch.float32, device=policy.device)
        batch[ACTION_PADDING_KEY] = torch.as_tensor(is_padding, device=policy.device)
        # GPU에서는 곱셈을 16비트로 계산한다(bfloat16). 가중치와 기울기는 32비트 그대로여서, 학습 결과는 같고 더 빠르다.
        with torch.autocast(arguments.device, dtype=torch.bfloat16, enabled=arguments.device == GPU_DEVICE):
            loss, loss_terms = network.forward(batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), MAX_GRADIENT_NORM)
        optimizer.step()
        if step % STEPS_BETWEEN_LOG_LINES == 0 or step == arguments.steps:
            elapsed_s = time.monotonic() - start_time_s
            log_rows.append([step, round(elapsed_s, 1), loss_terms["l1_loss"], loss_terms.get("kld_loss", 0.0)])
            print(
                f"  {step:,}스텝 {elapsed_s:.0f}초 | 목표와의 차이 {loss_terms['l1_loss']:.3f}(표준편차의 배수)",
                flush=True,
            )
    with (arguments.output / TRAINING_LOG_NAME).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["step", "elapsed_s", "l1_loss", "kld_loss"])
        writer.writerows(log_rows)
    network.eval()
    facts = {
        "seed": arguments.seed,
        "training_steps": arguments.steps,
        "batch_size": arguments.batch_size,
        "original_demonstration_count": original_count,
        "augmented_demonstration_count": len(demonstrations),
    }
    save_imitation_policy(policy, arguments.output / IMITATION_FILE_NAME, facts)
    print(f"[모방 정책] 저장: {arguments.output / IMITATION_FILE_NAME}", flush=True)


if __name__ == "__main__":
    main()
