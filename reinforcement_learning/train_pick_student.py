"""상태를 보고 움직이는 teacher로, 카메라 이미지를 보고 움직이는 student를 학습시킨다(DAgger).

  1라운드: teacher가 움직인다. 명령에 잡음을 더해, 길에서 벗어났다가 돌아오는 데이터도 모은다.
  2라운드부터: student가 움직이고, teacher는 같은 상태에서 자기가 낼 명령(정답)만 기록한다.
    4라운드까지는 teacher가 가끔 대신 움직인다.
  라운드마다 모은 데이터를 모두 합쳐 student를 다시 학습시킨다.
  student가 스스로 만든 상태에서 정답을 학습하므로, 자기 실수에서 돌아오는 방법도 학습한다.
근거: Ross 외, A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning, 2011.

마지막 라운드의 정책을 쓴다. 라운드마다의 평가(에피소드 50번)는 변화를 확인하는 것이고, 정책을 고르는 데 쓰지 않는다.

실행: MUJOCO_GL=egl python train_pick_student.py --teacher <teacher 정책 폴더> --output <폴더>
      [--cameras both|top|wrist] [--seed 1] [--rounds 6] [--workers 4]
"""

import argparse
import csv
import multiprocessing
import multiprocessing.pool
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import torch
from pictures_of_the_pick_task import NUMBER_OF_COLORS, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_WRIST_PICTURE
from so101_pick_environments import (
    HIGHEST_ACTION,
    LOWEST_ACTION,
    MAX_TRAINING_BLOCK_YAW_RAD,
    NUMBER_OF_JOINTS,
    POSITION_MARGIN_M,
)
from so101_pick_policy import NAME_OF_THE_POLICY_FILE, TrialToRun, load_the_policy, trials_of_the_evaluation
from so101_student_policy import (
    BOTH_CAMERAS,
    CAMERA_CHOICES,
    NUMBER_OF_JOINT_VALUES,
    STUDENT_FILE_NAME,
    StudentNetwork,
    TableEnvironmentStudent,
    action_of_the_student,
    load_the_student,
    save_student,
)
from so101_table_scene import places_of_the_block

DEFAULT_ROUND_COUNT = 6
FIRST_ROUND_EPISODE_COUNT = 300
LATER_ROUND_EPISODE_COUNT = 150
STEPS_PER_EPISODE = 220
SAMPLE_INTERVAL_STEPS = 2
DRIVER_CHANGE_INTERVAL_STEPS = 8
# 라운드마다 teacher가 대신 움직이는 비율. 그 뒤의 라운드에서는 student만 움직인다.
TEACHER_FRACTIONS = (1.0, 0.5, 0.25, 0.1)
PUSH_STANDARD_DEVIATION = 0.35
LAST_PUSH_FRACTION = 0.7
FIRST_ROUND_UPDATE_COUNT = 1500
LATER_ROUND_UPDATE_COUNT = 900
SAMPLES_PER_UPDATE = 128
FIRST_LEARNING_RATE = 6e-4
LEARNING_RATE_DECAY_FRACTION = 0.8
WEIGHT_DECAY = 1e-4
MAX_GRADIENT_NORM = 1.0
HUBER_LOSS_THRESHOLD = 0.3
TRAINING_EVALUATION_EPISODES_PER_POSITION = 10
PRINTED_LOSS_UPDATE_COUNT = 100
EPISODE_CHUNK_SIZE = 5
SEEDS_BETWEEN_TRAININGS = 1_000_000
SEEDS_BETWEEN_ROUNDS = 10_000
PERCENT = 100.0
LOG_FILE_NAME = "training_log.csv"


@dataclass(frozen=True)
class CollectionEpisode:
    """데이터를 모을 에피소드 하나. student의 파일이 없으면 teacher만 움직인다."""

    seed: int
    teacher_fraction: float
    student_file: Path | None


@dataclass(frozen=True)
class EpisodeSamples:
    """에피소드 하나에서 모은 데이터: student의 입력과 teacher의 명령."""

    top_images: numpy.ndarray
    wrist_images: numpy.ndarray
    joint_values: numpy.ndarray
    teacher_actions: numpy.ndarray
    is_success: bool


@dataclass(frozen=True)
class LogRow:
    """한 라운드의 기록."""

    round: int
    samples: int
    collection_success_rate: float
    loss: float
    evaluation_success_rate: float
    elapsed_s: float


class HelperProcess:
    """작업 프로세스 하나가 저장해 두는 것. 프로세스마다 한 번 만든다."""

    environment: TableEnvironmentStudent | None = None
    student_file: Path | None = None
    student: StudentNetwork | None = None


def start_worker(teacher_directory: Path) -> None:
    torch.set_num_threads(1)
    teacher, _ = load_the_policy(teacher_directory / NAME_OF_THE_POLICY_FILE)
    HelperProcess.environment = TableEnvironmentStudent(teacher)


def load_student_from_weights(path: Path) -> StudentNetwork:
    """같은 파일은 한 번만 읽는다. 라운드마다 파일의 이름이 다르다."""
    if HelperProcess.student_file != path:
        HelperProcess.student, _ = load_the_student(path)
        HelperProcess.student_file = path
    return HelperProcess.student


def sample_random_episode(random_generator: numpy.random.Generator) -> TrialToRun:
    """평가의 위치보다 조금 넓은 범위에 블록을 놓는다. teacher를 학습할 때와 같은 범위다."""
    positions = numpy.array(list(places_of_the_block().values()))
    min_position = positions.min(axis=0) - POSITION_MARGIN_M
    max_position = positions.max(axis=0) + POSITION_MARGIN_M
    forward, left = random_generator.uniform(min_position, max_position)
    yaw = random_generator.uniform(-MAX_TRAINING_BLOCK_YAW_RAD, MAX_TRAINING_BLOCK_YAW_RAD)
    return TrialToRun(number_of_the_place=1, forward=float(forward), left=float(left), turn=float(yaw))


def collect_episode(episode: CollectionEpisode) -> EpisodeSamples:
    environment = HelperProcess.environment
    runner = environment.runner
    random_generator = numpy.random.default_rng(episode.seed)
    runner.start(sample_random_episode(random_generator))
    kept = []
    answers = []
    push = numpy.zeros(NUMBER_OF_JOINTS)
    teacher_moves = True
    information: dict[str, object] = {}
    for step in range(STEPS_PER_EPISODE):
        if step % DRIVER_CHANGE_INTERVAL_STEPS == 0:
            teacher_moves = random_generator.random() < episode.teacher_fraction
        answer = runner.policy.predict_actions_without_noise(runner.observation()[None, :])[0]
        answer = numpy.clip(answer, LOWEST_ACTION, HIGHEST_ACTION)
        is_kept = step % SAMPLE_INTERVAL_STEPS == 0
        if is_kept or not teacher_moves:
            observed = environment.make_student_observation()
        if is_kept:
            kept.append(observed)
            answers.append(answer)
        if teacher_moves:
            new_push = random_generator.normal(0.0, PUSH_STANDARD_DEVIATION, NUMBER_OF_JOINTS)
            push = LAST_PUSH_FRACTION * push + new_push
            action = answer + push
        else:
            action = action_of_the_student(load_student_from_weights(episode.student_file), observed)
        is_episode_over, information = runner.step_with(action)
        if is_episode_over:
            break
    return EpisodeSamples(
        top_images=numpy.stack([observed.top_picture for observed in kept]),
        wrist_images=numpy.stack([observed.wrist_picture for observed in kept]),
        joint_values=numpy.stack([observed.joint_values for observed in kept]),
        teacher_actions=numpy.stack(answers).astype(numpy.float32),
        is_success=bool(information["is_success"]),
    )


def evaluate_student(job: tuple[Path, TrialToRun]) -> bool:
    path, episode = job
    return HelperProcess.environment.run(load_student_from_weights(path), episode).is_success


class CollectedSamples:
    """지금까지 모은 모든 데이터. 이미지는 0~255의 정수로 저장한다."""

    def __init__(self, max_sample_count: int) -> None:
        top_shape = (max_sample_count, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_TOP_PICTURE, NUMBER_OF_COLORS)
        wrist_shape = (max_sample_count, SIDE_OF_THE_WRIST_PICTURE, SIDE_OF_THE_WRIST_PICTURE, NUMBER_OF_COLORS)
        self.top_images = numpy.zeros(top_shape, dtype=numpy.uint8)
        self.wrist_images = numpy.zeros(wrist_shape, dtype=numpy.uint8)
        self.joint_values = numpy.zeros((max_sample_count, NUMBER_OF_JOINT_VALUES), dtype=numpy.float32)
        self.teacher_actions = numpy.zeros((max_sample_count, NUMBER_OF_JOINTS), dtype=numpy.float32)
        self.size = 0

    def add(self, samples: EpisodeSamples) -> None:
        new_size = self.size + len(samples.joint_values)
        self.top_images[self.size : new_size] = samples.top_images
        self.wrist_images[self.size : new_size] = samples.wrist_images
        self.joint_values[self.size : new_size] = samples.joint_values
        self.teacher_actions[self.size : new_size] = samples.teacher_actions
        self.size = new_size

    def select_samples(self, indices: numpy.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        tensors = []
        for values in (self.top_images, self.wrist_images, self.joint_values, self.teacher_actions):
            tensors.append(torch.from_numpy(values[indices]).to(device))
        return tuple(tensors)


def compute_max_sample_count(round_count: int) -> int:
    episodes = FIRST_ROUND_EPISODE_COUNT + (round_count - 1) * LATER_ROUND_EPISODE_COUNT
    return episodes * (STEPS_PER_EPISODE // SAMPLE_INTERVAL_STEPS)


def train_student(
    student: StudentNetwork,
    optimizer: torch.optim.Optimizer,
    samples: CollectedSamples,
    update_count: int,
    random_generator: numpy.random.Generator,
) -> float:
    """모은 데이터에서 무작위로 골라 student를 업데이트한다. 마지막 100번의 손실의 평균을 돌려준다."""
    device = next(student.parameters()).device
    student.train()
    losses = []
    for _ in range(update_count):
        indices = random_generator.integers(0, samples.size, SAMPLES_PER_UPDATE)
        top_images, wrist_images, joint_values, answers = samples.select_samples(indices, device)
        actions = student(top_images, wrist_images, joint_values)
        loss = torch.nn.functional.smooth_l1_loss(actions, answers, beta=HUBER_LOSS_THRESHOLD)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), MAX_GRADIENT_NORM)
        optimizer.step()
        losses.append(loss.item())
    return float(numpy.mean(losses[-PRINTED_LOSS_UPDATE_COUNT:]))


def make_round_episodes(round_index: int, seed: int, student_file: Path | None) -> list[CollectionEpisode]:
    """round_index는 0부터 센다. 첫 라운드는 teacher만 움직인다."""
    episode_count = LATER_ROUND_EPISODE_COUNT
    teacher_success_rate = 0.0
    if round_index == 0:
        episode_count = FIRST_ROUND_EPISODE_COUNT
    if round_index < len(TEACHER_FRACTIONS):
        teacher_success_rate = TEACHER_FRACTIONS[round_index]
    first_seed = seed * SEEDS_BETWEEN_TRAININGS + round_index * SEEDS_BETWEEN_ROUNDS
    episodes = []
    for index in range(episode_count):
        episodes.append(CollectionEpisode(first_seed + index, teacher_success_rate, student_file))
    return episodes


def save_log(rows: list[LogRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(LogRow.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(arguments: argparse.Namespace, pool: multiprocessing.pool.Pool) -> None:
    torch.manual_seed(arguments.seed)
    random_generator = numpy.random.default_rng(arguments.seed)
    device = choose_device()
    student = StudentNetwork(arguments.cameras).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=FIRST_LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    samples = CollectedSamples(compute_max_sample_count(arguments.rounds))
    evaluation_episodes = trials_of_the_evaluation(TRAINING_EVALUATION_EPISODES_PER_POSITION)
    print(f"  학습하는 장치: {device} | 카메라: {arguments.cameras} | 시드 {arguments.seed}", flush=True)

    rows: list[LogRow] = []
    student_file = None
    start_time_s = time.monotonic()
    for round_index in range(arguments.rounds):
        episodes = make_round_episodes(round_index, arguments.seed, student_file)
        successes = []
        for collected in pool.imap(collect_episode, episodes, chunksize=EPISODE_CHUNK_SIZE):
            samples.add(collected)
            successes.append(collected.is_success)
        update_count = LATER_ROUND_UPDATE_COUNT
        if round_index == 0:
            update_count = FIRST_ROUND_UPDATE_COUNT
        for group in optimizer.param_groups:
            group["lr"] = FIRST_LEARNING_RATE * (1.0 - LEARNING_RATE_DECAY_FRACTION * round_index / arguments.rounds)
        loss = train_student(student, optimizer, samples, update_count, random_generator)
        student_file = arguments.output / f"student_after_round_{round_index + 1}.pt"
        metadata = {"seed": arguments.seed, "rounds": round_index + 1, "samples": samples.size}
        save_student(student, student_file, metadata)
        jobs = [(student_file, episode) for episode in evaluation_episodes]
        results = pool.map(evaluate_student, jobs, chunksize=EPISODE_CHUNK_SIZE)
        row = LogRow(
            round=round_index + 1,
            samples=samples.size,
            collection_success_rate=float(numpy.mean(successes)),
            loss=loss,
            evaluation_success_rate=float(numpy.mean(results)),
            elapsed_s=round(time.monotonic() - start_time_s, 1),
        )
        rows.append(row)
        save_log(rows, arguments.output / LOG_FILE_NAME)
        print(
            f"  {row.round}라운드 {row.elapsed_s:5.0f}초 | 모은 데이터 {row.samples:6d}개 | 손실 {row.loss:.4f} | "
            f"student의 에피소드 50번의 성공 {row.evaluation_success_rate * PERCENT:5.1f}%",
            flush=True,
        )
    metadata = {
        "seed": arguments.seed,
        "rounds": arguments.rounds,
        "samples": samples.size,
        "training_time_s": rows[-1].elapsed_s,
        "device": str(device),
    }
    save_student(student, arguments.output / STUDENT_FILE_NAME, metadata)
    print(f"[student] 저장: {arguments.output / STUDENT_FILE_NAME}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="상태를 보고 움직이는 teacher로 카메라 이미지를 보고 움직이는 student를 학습시킨다."
    )
    parser.add_argument("--teacher", type=Path, required=True, help="teacher 정책의 폴더(policy.pt가 있는 곳)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cameras", choices=CAMERA_CHOICES, default=BOTH_CAMERAS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUND_COUNT)
    parser.add_argument("--workers", type=int, default=4, help="데이터를 모으는 프로세스의 수")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    with context.Pool(arguments.workers, start_worker, (arguments.teacher,)) as pool:
        train(arguments, pool)


if __name__ == "__main__":
    main()
