"""SAC로 학습하는 팔 뻗기 정책의 저장, 읽기, 평가, 학습의 테스트.

보는 파일: reinforcement_learning/so101_reach_policy.py, train_so101_reach_with_sac.py

PyTorch, MuJoCo, Gymnasium 가운데 하나라도 없거나 SO-101 모델을 아직 받지 않은 곳에서는 건너뛴다.
"""

import csv
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import sac  # noqa: E402  torch나 mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
import so101_reach_environment as reach  # noqa: E402  위와 같은 이유다.
import so101_reach_policy as reach_policy  # noqa: E402  위와 같은 이유다.
import so101_table_scene as scene  # noqa: E402  위와 같은 이유다.
import train_so101_reach_with_sac as training  # noqa: E402  위와 같은 이유다.

SEED_OF_THE_TEST = 5
EPISODES_OF_THE_TEST = 1
SMALL_DIFFERENCE = 1e-6
STEPS_BEFORE_THE_UPDATES_IN_THE_TEST = 1_000
SIZE_OF_A_BATCH_IN_THE_TEST = 32
NAME_OF_THE_CPU = "cpu"

pytestmark = pytest.mark.skipif(
    not scene.FILE_OF_THE_SO101_MODEL.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


def test_a_saved_sac_policy_gives_the_same_action_after_it_is_read_back(tmp_path: Path) -> None:
    torch.manual_seed(SEED_OF_THE_TEST)
    policy = reach_policy.new_sac_reach_policy()
    random_numbers = numpy.random.default_rng(SEED_OF_THE_TEST)
    observation = random_numbers.normal(size=reach.NUMBER_OF_OBSERVED_VALUES).astype(numpy.float32)
    file_of_the_policy = tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE
    facts = {"algorithm": reach_policy.NAME_OF_SAC, "steps_done": 0, "seed": SEED_OF_THE_TEST}
    reach_policy.save_the_sac_policy(policy, file_of_the_policy, facts)

    policy_read_back, facts_read_back = reach_policy.load_the_policy(file_of_the_policy)
    assert isinstance(policy_read_back, reach_policy.SacReachPolicy)
    assert facts_read_back == facts
    difference = policy_read_back.action_without_noise(observation) - policy.action_without_noise(observation)
    assert float(numpy.max(numpy.abs(difference))) < SMALL_DIFFERENCE


def test_a_policy_file_without_the_name_of_an_algorithm_is_read_as_a_ppo_policy(tmp_path: Path) -> None:
    file_of_the_policy = tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE
    reach_policy.save_the_policy(reach_policy.new_reach_policy(), file_of_the_policy, {"steps_done": 0})
    policy_read_back, _ = reach_policy.load_the_policy(file_of_the_policy)
    assert isinstance(policy_read_back, reach_policy.ReachPolicy)


def test_a_sac_policy_is_evaluated_with_the_same_evaluation_as_a_ppo_policy() -> None:
    torch.manual_seed(SEED_OF_THE_TEST)
    environment = reach.So101ReachEnvironment(reach.build_the_model_of_the_reach_environment())
    policy = reach_policy.new_sac_reach_policy()
    results = reach_policy.evaluate_without_noise(policy, environment, EPISODES_OF_THE_TEST)
    environment.close()
    assert len(results) == EPISODES_OF_THE_TEST * reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE
    for result in results:
        # 행동의 크기는 -1에서 1 사이로 자른 행동의 절댓값의 평균이다. tanh를 거친 행동은 자르지 않아도 그 안에 있다.
        assert 0.0 <= result.mean_size_of_the_action_in_the_last_second <= 1.0


def test_a_short_sac_training_leaves_a_table_and_a_policy_that_can_be_read(tmp_path: Path) -> None:
    settings = sac.SettingsOfSac(
        steps_before_the_updates=STEPS_BEFORE_THE_UPDATES_IN_THE_TEST, size_of_a_batch=SIZE_OF_A_BATCH_IN_THE_TEST
    )
    training.train(training.STEPS_OF_ONE_ROW, SEED_OF_THE_TEST, tmp_path, NAME_OF_THE_CPU, settings)
    with (tmp_path / training.NAME_OF_THE_LOG).open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert tuple(rows[0].keys()) == training.COLUMNS_OF_THE_LOG
    assert int(rows[0]["steps_done"]) == training.STEPS_OF_ONE_ROW
    assert rows[0]["mean_distance_of_the_evaluation_cm"] != ""
    # 1,000스텝 뒤부터 고쳤으므로, 엔트로피 계수는 처음 값 1에서 달라져 있어야 한다.
    assert float(rows[0]["entropy_coefficient"]) != 1.0
    policy, facts = reach_policy.load_the_policy(tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE)
    assert isinstance(policy, reach_policy.SacReachPolicy)
    assert facts["algorithm"] == reach_policy.NAME_OF_SAC
    assert facts["steps_done"] == training.STEPS_OF_ONE_ROW
    assert facts["seed"] == SEED_OF_THE_TEST
