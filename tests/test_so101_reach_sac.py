"""SAC로 학습하는 팔 뻗기 정책의 저장, 읽기, 평가, 학습의 테스트.

테스트하는 파일: reinforcement_learning/so101_reach_policy.py, train_reach_policy_with_sac.py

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
import train_reach_policy_with_sac as training  # noqa: E402  위와 같은 이유다.

TEST_SEED = 5
TEST_EPISODES = 1
SMALL_DIFFERENCE = 1e-6
TEST_WARMUP_STEP_COUNT = 1_000
TEST_BATCH_SIZE = 32
CPU_DEVICE_NAME = "cpu"

pytestmark = pytest.mark.skipif(
    not scene.SO101_MODEL_FILE.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


def test_loaded_sac_policy_gives_same_action(tmp_path: Path) -> None:
    torch.manual_seed(TEST_SEED)
    policy = reach_policy.make_sac_reach_policy()
    random_generator = numpy.random.default_rng(TEST_SEED)
    observation = random_generator.normal(size=reach.OBSERVATION_SIZE).astype(numpy.float32)
    policy_file = tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE
    metadata = {"algorithm": reach_policy.SAC_NAME, "environment_steps": 0, "seed": TEST_SEED}
    reach_policy.save_sac_policy(policy, policy_file, metadata)

    policy_read_back, facts_read_back = reach_policy.load_the_policy(policy_file)
    assert isinstance(policy_read_back, reach_policy.SacReachPolicy)
    assert facts_read_back == metadata
    difference = policy_read_back.action_without_noise(observation) - policy.action_without_noise(observation)
    assert float(numpy.max(numpy.abs(difference))) < SMALL_DIFFERENCE


def test_policy_file_without_algorithm_name_is_loaded_as_ppo(tmp_path: Path) -> None:
    policy_file = tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE
    reach_policy.save_policy(reach_policy.make_reach_policy(), policy_file, {"environment_steps": 0})
    policy_read_back, _ = reach_policy.load_the_policy(policy_file)
    assert isinstance(policy_read_back, reach_policy.ReachPolicy)


def test_sac_policy_uses_same_evaluation_as_ppo() -> None:
    torch.manual_seed(TEST_SEED)
    environment = reach.So101ReachEnvironment(reach.build_the_model_of_the_reach_environment())
    policy = reach_policy.make_sac_reach_policy()
    results = reach_policy.evaluate_without_noise(policy, environment, TEST_EPISODES)
    environment.close()
    assert len(results) == TEST_EPISODES * reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE
    for result in results:
        # 명령의 크기는 -1에서 1 사이로 제한한 명령의 절댓값의 평균이다. tanh를 적용한 명령은 제한하지 않아도 이미 그
        # 안에 있다.
        assert 0.0 <= result.mean_size_of_the_action_in_the_last_second <= 1.0


def test_short_sac_training_saves_readable_log_and_policy(tmp_path: Path) -> None:
    settings = sac.SacSettings(warmup_step_count=TEST_WARMUP_STEP_COUNT, batch_size=TEST_BATCH_SIZE)
    training.train(training.STEPS_PER_ROW, TEST_SEED, tmp_path, CPU_DEVICE_NAME, settings)
    with (tmp_path / training.LOG_FILE_NAME).open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert tuple(rows[0].keys()) == training.LOG_COLUMNS
    assert int(rows[0]["environment_steps"]) == training.STEPS_PER_ROW
    assert rows[0]["evaluation_mean_error_cm"] != ""
    # 1,000스텝 뒤부터 업데이트했으므로, 엔트로피 계수는 처음 값 1에서 달라져 있어야 한다.
    assert float(rows[0]["entropy_coefficient"]) != 1.0
    policy, metadata = reach_policy.load_the_policy(tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE)
    assert isinstance(policy, reach_policy.SacReachPolicy)
    assert metadata["algorithm"] == reach_policy.SAC_NAME
    assert metadata["environment_steps"] == training.STEPS_PER_ROW
    assert metadata["seed"] == TEST_SEED
