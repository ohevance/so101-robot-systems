"""상태를 보는 teacher가 카메라를 보는 student를 가르친다(DAgger).

  1회: teacher가 움직인다. 행동에 잡음을 더해, 길에서 벗어났다가 돌아오는 장면도 모은다.
  2회부터: student가 움직이고 teacher는 옆에서 답(그 상태에서 자기가 낼 행동)만 적는다.
    4회까지는 teacher가 가끔 대신 움직인다.
회마다 모은 것을 모두 합쳐 student를 다시 가르친다.
student가 스스로 만든 상태에서 답을 배우므로, 제 실수를 고치는 법도 배운다.
근거: Ross 외, A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning, 2011.

쓰는 정책은 언제나 마지막 회의 것이다. 회마다의 평가(시도 50번)는 흐름을 보는 것이고, 고르는 데 쓰지 않는다.

실행: MUJOCO_GL=egl python train_the_student_of_the_pick_task.py --teacher <teacher 정책 폴더> --output <폴더>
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
    LARGEST_TURN_OF_THE_BLOCK_IN_TRAINING,
    LOWEST_ACTION,
    MARGIN_AROUND_THE_PLACES,
    NUMBER_OF_JOINTS,
)
from so101_pick_policy import NAME_OF_THE_POLICY_FILE, TrialToRun, load_the_policy, trials_of_the_evaluation
from so101_student_policy import (
    BOTH_CAMERAS,
    CHOICES_OF_THE_CAMERAS,
    NAME_OF_THE_STUDENT_FILE,
    NUMBER_OF_JOINT_VALUES,
    StudentInTheTableEnvironment,
    StudentNetwork,
    action_of_the_student,
    load_the_student,
    save_the_student,
)
from so101_table_scene import places_of_the_block

DEFAULT_NUMBER_OF_ROUNDS = 6
EPISODES_OF_THE_FIRST_ROUND = 300
EPISODES_OF_A_LATER_ROUND = 150
STEPS_OF_ONE_EPISODE = 220
STEPS_BETWEEN_KEPT_SAMPLES = 2
STEPS_BETWEEN_CHANGES_OF_THE_DRIVER = 8
# 회마다 teacher가 대신 움직이는 몫. 그 뒤의 회는 student만 움직인다.
SHARES_OF_THE_TEACHER = (1.0, 0.5, 0.25, 0.1)
SPREAD_OF_THE_PUSHES = 0.35
SHARE_OF_THE_LAST_PUSH = 0.7
UPDATES_OF_THE_FIRST_ROUND = 1500
UPDATES_OF_A_LATER_ROUND = 900
SAMPLES_OF_ONE_UPDATE = 128
FIRST_LEARNING_RATE = 6e-4
SHARE_THE_LEARNING_RATE_LOSES = 0.8
WEIGHT_DECAY = 1e-4
LARGEST_GRADIENT = 1.0
ERROR_WHERE_THE_LOSS_TURNS_STRAIGHT = 0.3
TRIALS_ON_EACH_PLACE_DURING_TRAINING = 10
UPDATES_OF_THE_PRINTED_LOSS = 100
EPISODES_HANDED_OUT_AT_ONCE = 5
SEEDS_BETWEEN_TRAININGS = 1_000_000
SEEDS_BETWEEN_ROUNDS = 10_000
PERCENT = 100.0
NAME_OF_THE_LOG = "training_log.csv"


@dataclass(frozen=True)
class EpisodeToCollect:
    """모을 에피소드 하나. student의 파일이 없으면 teacher만 움직인다."""

    seed: int
    share_of_the_teacher: float
    file_of_the_student: Path | None


@dataclass(frozen=True)
class SamplesOfAnEpisode:
    """에피소드 하나에서 모은 것: student가 본 것과 teacher의 답."""

    top_pictures: numpy.ndarray
    wrist_pictures: numpy.ndarray
    joint_values: numpy.ndarray
    answers_of_the_teacher: numpy.ndarray
    is_success: bool


@dataclass(frozen=True)
class RowOfTheLog:
    """한 회의 기록."""

    round: int
    samples: int
    share_of_successes_while_collecting: float
    loss: float
    share_of_successes_in_the_evaluation: float
    seconds: float


class HelperProcess:
    """일꾼 프로세스 하나가 들고 있는 것. 프로세스마다 한 번 만든다."""

    environment: StudentInTheTableEnvironment | None = None
    file_of_the_student: Path | None = None
    student: StudentNetwork | None = None


def start_the_helper(folder_of_the_teacher: Path) -> None:
    torch.set_num_threads(1)
    teacher, _ = load_the_policy(folder_of_the_teacher / NAME_OF_THE_POLICY_FILE)
    HelperProcess.environment = StudentInTheTableEnvironment(teacher)


def student_from(path: Path) -> StudentNetwork:
    """같은 파일은 한 번만 읽는다. 회마다 파일의 이름이 다르다."""
    if HelperProcess.file_of_the_student != path:
        HelperProcess.student, _ = load_the_student(path)
        HelperProcess.file_of_the_student = path
    return HelperProcess.student


def random_trial(random_numbers: numpy.random.Generator) -> TrialToRun:
    """평가의 자리보다 조금 넓은 곳에 블록을 놓는다. teacher를 학습할 때와 같은 범위다."""
    places = numpy.array(list(places_of_the_block().values()))
    lowest = places.min(axis=0) - MARGIN_AROUND_THE_PLACES
    highest = places.max(axis=0) + MARGIN_AROUND_THE_PLACES
    forward, left = random_numbers.uniform(lowest, highest)
    turn = random_numbers.uniform(-LARGEST_TURN_OF_THE_BLOCK_IN_TRAINING, LARGEST_TURN_OF_THE_BLOCK_IN_TRAINING)
    return TrialToRun(number_of_the_place=1, forward=float(forward), left=float(left), turn=float(turn))


def collect_an_episode(episode: EpisodeToCollect) -> SamplesOfAnEpisode:
    environment = HelperProcess.environment
    runner = environment.runner
    random_numbers = numpy.random.default_rng(episode.seed)
    runner.start(random_trial(random_numbers))
    kept = []
    answers = []
    push = numpy.zeros(NUMBER_OF_JOINTS)
    teacher_moves = True
    information: dict[str, object] = {}
    for step in range(STEPS_OF_ONE_EPISODE):
        if step % STEPS_BETWEEN_CHANGES_OF_THE_DRIVER == 0:
            teacher_moves = random_numbers.random() < episode.share_of_the_teacher
        answer = runner.policy.actions_without_noise(runner.observation()[None, :])[0]
        answer = numpy.clip(answer, LOWEST_ACTION, HIGHEST_ACTION)
        is_kept = step % STEPS_BETWEEN_KEPT_SAMPLES == 0
        if is_kept or not teacher_moves:
            seen = environment.what_the_student_sees()
        if is_kept:
            kept.append(seen)
            answers.append(answer)
        if teacher_moves:
            new_push = random_numbers.normal(0.0, SPREAD_OF_THE_PUSHES, NUMBER_OF_JOINTS)
            push = SHARE_OF_THE_LAST_PUSH * push + new_push
            action = answer + push
        else:
            action = action_of_the_student(student_from(episode.file_of_the_student), seen)
        trial_is_over, information = runner.step_with(action)
        if trial_is_over:
            break
    return SamplesOfAnEpisode(
        top_pictures=numpy.stack([seen.top_picture for seen in kept]),
        wrist_pictures=numpy.stack([seen.wrist_picture for seen in kept]),
        joint_values=numpy.stack([seen.joint_values for seen in kept]),
        answers_of_the_teacher=numpy.stack(answers).astype(numpy.float32),
        is_success=bool(information["is_success"]),
    )


def try_the_student(work: tuple[Path, TrialToRun]) -> bool:
    path, trial = work
    return HelperProcess.environment.run(student_from(path), trial).is_success


class CollectedSamples:
    """지금까지 모은 모든 것. 그림은 0~255의 정수로 둔다."""

    def __init__(self, most_samples: int) -> None:
        top_shape = (most_samples, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_TOP_PICTURE, NUMBER_OF_COLORS)
        wrist_shape = (most_samples, SIDE_OF_THE_WRIST_PICTURE, SIDE_OF_THE_WRIST_PICTURE, NUMBER_OF_COLORS)
        self.top_pictures = numpy.zeros(top_shape, dtype=numpy.uint8)
        self.wrist_pictures = numpy.zeros(wrist_shape, dtype=numpy.uint8)
        self.joint_values = numpy.zeros((most_samples, NUMBER_OF_JOINT_VALUES), dtype=numpy.float32)
        self.answers_of_the_teacher = numpy.zeros((most_samples, NUMBER_OF_JOINTS), dtype=numpy.float32)
        self.size = 0

    def add(self, samples: SamplesOfAnEpisode) -> None:
        new_size = self.size + len(samples.joint_values)
        self.top_pictures[self.size : new_size] = samples.top_pictures
        self.wrist_pictures[self.size : new_size] = samples.wrist_pictures
        self.joint_values[self.size : new_size] = samples.joint_values
        self.answers_of_the_teacher[self.size : new_size] = samples.answers_of_the_teacher
        self.size = new_size

    def chosen(self, indices: numpy.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        tensors = []
        for values in (self.top_pictures, self.wrist_pictures, self.joint_values, self.answers_of_the_teacher):
            tensors.append(torch.from_numpy(values[indices]).to(device))
        return tuple(tensors)


def most_samples_of(number_of_rounds: int) -> int:
    episodes = EPISODES_OF_THE_FIRST_ROUND + (number_of_rounds - 1) * EPISODES_OF_A_LATER_ROUND
    return episodes * (STEPS_OF_ONE_EPISODE // STEPS_BETWEEN_KEPT_SAMPLES)


def teach(
    student: StudentNetwork,
    optimizer: torch.optim.Optimizer,
    samples: CollectedSamples,
    number_of_updates: int,
    random_numbers: numpy.random.Generator,
) -> float:
    """모은 것에서 뽑아 student를 고친다. 마지막 100번의 손실의 평균을 돌려준다."""
    device = next(student.parameters()).device
    student.train()
    losses = []
    for _ in range(number_of_updates):
        indices = random_numbers.integers(0, samples.size, SAMPLES_OF_ONE_UPDATE)
        top_pictures, wrist_pictures, joint_values, answers = samples.chosen(indices, device)
        actions = student(top_pictures, wrist_pictures, joint_values)
        loss = torch.nn.functional.smooth_l1_loss(actions, answers, beta=ERROR_WHERE_THE_LOSS_TURNS_STRAIGHT)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), LARGEST_GRADIENT)
        optimizer.step()
        losses.append(loss.item())
    return float(numpy.mean(losses[-UPDATES_OF_THE_PRINTED_LOSS:]))


def episodes_of_the_round(number: int, seed: int, file_of_the_student: Path | None) -> list[EpisodeToCollect]:
    """number는 0부터 센다. 첫 회는 teacher만 움직인다."""
    number_of_episodes = EPISODES_OF_A_LATER_ROUND
    share_of_the_teacher = 0.0
    if number == 0:
        number_of_episodes = EPISODES_OF_THE_FIRST_ROUND
    if number < len(SHARES_OF_THE_TEACHER):
        share_of_the_teacher = SHARES_OF_THE_TEACHER[number]
    first_seed = seed * SEEDS_BETWEEN_TRAININGS + number * SEEDS_BETWEEN_ROUNDS
    episodes = []
    for index in range(number_of_episodes):
        episodes.append(EpisodeToCollect(first_seed + index, share_of_the_teacher, file_of_the_student))
    return episodes


def save_the_log(rows: list[RowOfTheLog], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(RowOfTheLog.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def device_to_teach_on() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(arguments: argparse.Namespace, pool: multiprocessing.pool.Pool) -> None:
    torch.manual_seed(arguments.seed)
    random_numbers = numpy.random.default_rng(arguments.seed)
    device = device_to_teach_on()
    student = StudentNetwork(arguments.cameras).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=FIRST_LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    samples = CollectedSamples(most_samples_of(arguments.rounds))
    trials = trials_of_the_evaluation(TRIALS_ON_EACH_PLACE_DURING_TRAINING)
    print(f"  가르치는 장치: {device} | 카메라: {arguments.cameras} | 시드 {arguments.seed}", flush=True)

    rows: list[RowOfTheLog] = []
    file_of_the_student = None
    start = time.monotonic()
    for number in range(arguments.rounds):
        episodes = episodes_of_the_round(number, arguments.seed, file_of_the_student)
        successes = []
        for collected in pool.imap(collect_an_episode, episodes, chunksize=EPISODES_HANDED_OUT_AT_ONCE):
            samples.add(collected)
            successes.append(collected.is_success)
        number_of_updates = UPDATES_OF_A_LATER_ROUND
        if number == 0:
            number_of_updates = UPDATES_OF_THE_FIRST_ROUND
        for group in optimizer.param_groups:
            group["lr"] = FIRST_LEARNING_RATE * (1.0 - SHARE_THE_LEARNING_RATE_LOSES * number / arguments.rounds)
        loss = teach(student, optimizer, samples, number_of_updates, random_numbers)
        file_of_the_student = arguments.output / f"student_after_round_{number + 1}.pt"
        facts = {"seed": arguments.seed, "rounds": number + 1, "samples": samples.size}
        save_the_student(student, file_of_the_student, facts)
        work = [(file_of_the_student, trial) for trial in trials]
        results = pool.map(try_the_student, work, chunksize=EPISODES_HANDED_OUT_AT_ONCE)
        row = RowOfTheLog(
            round=number + 1,
            samples=samples.size,
            share_of_successes_while_collecting=float(numpy.mean(successes)),
            loss=loss,
            share_of_successes_in_the_evaluation=float(numpy.mean(results)),
            seconds=round(time.monotonic() - start, 1),
        )
        rows.append(row)
        save_the_log(rows, arguments.output / NAME_OF_THE_LOG)
        print(
            f"  {row.round}회 {row.seconds:5.0f}초 | 모은 장면 {row.samples:6d}개 | 손실 {row.loss:.4f} | "
            f"student의 시도 50번의 성공 {row.share_of_successes_in_the_evaluation * PERCENT:5.1f}%",
            flush=True,
        )
    facts = {
        "seed": arguments.seed,
        "rounds": arguments.rounds,
        "samples": samples.size,
        "seconds": rows[-1].seconds,
        "device": str(device),
    }
    save_the_student(student, arguments.output / NAME_OF_THE_STUDENT_FILE, facts)
    print(f"[student] 저장: {arguments.output / NAME_OF_THE_STUDENT_FILE}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="상태를 보는 teacher가 카메라를 보는 student를 가르친다.")
    parser.add_argument("--teacher", type=Path, required=True, help="teacher 정책의 폴더(policy.pt가 든 곳)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cameras", choices=CHOICES_OF_THE_CAMERAS, default=BOTH_CAMERAS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=DEFAULT_NUMBER_OF_ROUNDS)
    parser.add_argument("--workers", type=int, default=4, help="장면을 모으는 프로세스의 수")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    with context.Pool(arguments.workers, start_the_helper, (arguments.teacher,)) as pool:
        train(arguments, pool)


if __name__ == "__main__":
    main()
