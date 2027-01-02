"""모방 정책에 더하는 보정: 명령 묶음을 한 스텝씩 꺼내 쓰는지, 보정의 크기, 저장과 불러오기, 갱신 한 번."""

from pathlib import Path

import numpy
import pytest
import torch
from action_chunk_queue import ActionChunkPolicy, ActionChunkQueue
from demonstration_replay import SceneFromJointRecords
from motors_of_the_so101 import MotorsOfTheTraining, load_the_motors
from normalized_policy import load_policy, save_policy
from real_table_environment import RealTablePickEnvironment, build_real_table
from residual_action import (
    MAX_RESIDUAL_CHANGE_PER_STEP_RAD,
    MAX_RESIDUAL_RAD,
    RESIDUAL_OBSERVATION_SIZE,
    ImitationWithResidual,
    ResidualTargets,
    make_residual_policy,
)
from residual_policy_training import (
    CRITIC_ONLY_UPDATES,
    STEPS_PER_ROLLOUT,
    SUCCESS_REWARD,
    ResidualPolicyTrainer,
)
from so101_table_scene import FILE_OF_THE_SO101_MODEL

REAL_ARM_MOTORS_PATH = (
    Path(__file__).resolve().parents[1] / "results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json"
)
SCENE = SceneFromJointRecords(2.0, 3.7, 2.0, 0.005, (0.02, 0.02))


class CountingChunkPolicy(ActionChunkPolicy):
    """명령 묶음마다 0, 1, 2, ...를 출력하고, 몇 번 호출되었는지 센다."""

    def __init__(self, chunk_steps: int = 3) -> None:
        super().__init__(chunk_steps)
        self.observation_counts: list[int] = []

    def predict_chunks(self, observations: numpy.ndarray) -> numpy.ndarray:
        self.observation_counts.append(len(observations))
        steps = numpy.arange(self.chunk_steps, dtype=numpy.float64)
        return numpy.broadcast_to(steps[None, :, None], (len(observations), self.chunk_steps, 6))


def test_chunk_is_used_up_before_next_chunk() -> None:
    policy = CountingChunkPolicy()
    chunk_queue = ActionChunkQueue(policy, environment_count=2)
    targets = []
    was_refilled = []
    for _ in range(7):
        was_refilled.append(bool(chunk_queue.refill(numpy.zeros((2, 38)))[0]))
        targets.append(chunk_queue.get_targets_after(0)[0, 0])
        chunk_queue.advance()
    assert targets == [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0]
    assert was_refilled == [True, False, False, True, False, False, True]
    assert policy.observation_counts == [2, 2, 2]


def test_only_reset_environment_gets_new_chunk() -> None:
    policy = CountingChunkPolicy()
    chunk_queue = ActionChunkQueue(policy, environment_count=2)
    chunk_queue.refill(numpy.zeros((2, 38)))
    chunk_queue.advance()
    chunk_queue.reset(numpy.array([True, False]))
    assert chunk_queue.refill(numpy.zeros((2, 38))).tolist() == [True, False]
    assert chunk_queue.get_targets_after(0)[:, 0].tolist() == [0.0, 1.0]
    assert policy.observation_counts == [2, 1]


def test_lookahead_targets_stop_at_chunk_end() -> None:
    chunk_queue = ActionChunkQueue(CountingChunkPolicy(), environment_count=1)
    chunk_queue.refill(numpy.zeros((1, 38)))
    assert [chunk_queue.get_targets_after(lookahead_steps)[0, 0] for lookahead_steps in (0, 1, 2, 9)] == [
        0.0,
        1.0,
        2.0,
        2.0,
    ]


def test_residual_accumulates_up_to_limit() -> None:
    residual_targets = ResidualTargets(ActionChunkQueue(CountingChunkPolicy(chunk_steps=40), 1), 1)
    observations, current_targets = numpy.zeros((1, 38)), numpy.zeros((1, 6))
    for step in range(1, 31):
        residual_targets.build_policy_observation(observations, current_targets)
        residual_targets.compute_actions(numpy.full((1, 6), 5.0), current_targets)
        expected = min(step * MAX_RESIDUAL_CHANGE_PER_STEP_RAD[0], MAX_RESIDUAL_RAD[0])
        assert residual_targets.accumulated_residual_rad[0, 0] == pytest.approx(expected)
    assert residual_targets.accumulated_residual_rad[0] == pytest.approx(MAX_RESIDUAL_RAD)


def test_new_chunk_resets_residual() -> None:
    residual_targets = ResidualTargets(ActionChunkQueue(CountingChunkPolicy(), 1), 1)
    observations, current_targets = numpy.zeros((1, 38)), numpy.zeros((1, 6))
    for _ in range(3):
        residual_targets.build_policy_observation(observations, current_targets)
        residual_targets.compute_actions(numpy.ones((1, 6)), current_targets)
    assert residual_targets.accumulated_residual_rad[0, 0] == pytest.approx(0.06)
    policy_observation = residual_targets.build_policy_observation(observations, current_targets)
    assert policy_observation.shape == (1, RESIDUAL_OBSERVATION_SIZE)
    assert residual_targets.accumulated_residual_rad[0].tolist() == [0.0] * 6


def test_observing_twice_does_not_advance_chunk() -> None:
    residual_targets = ResidualTargets(ActionChunkQueue(CountingChunkPolicy(), 1), 1)
    observations, current_targets = numpy.zeros((1, 38)), numpy.zeros((1, 6))
    first_observation = residual_targets.build_policy_observation(observations, current_targets)
    assert numpy.array_equal(
        first_observation, residual_targets.build_policy_observation(observations, current_targets)
    )
    residual_targets.compute_actions(numpy.zeros((1, 6)), current_targets)
    residual_targets.build_policy_observation(observations, current_targets)
    assert residual_targets.imitation_targets[0, 0] == 1.0


def test_policy_without_residual_follows_imitation() -> None:
    policy = ImitationWithResidual(ActionChunkQueue(CountingChunkPolicy(), 1), None, 1)
    policy.reset(numpy.array([True]))
    observations = numpy.zeros((1, 38))
    assert policy.select_actions(observations, numpy.zeros((1, 6)))[0].tolist() == [0.0] * 6
    assert policy.select_actions(observations, numpy.zeros((1, 6)))[0].tolist() == [1.0] * 6


def test_output_is_action_without_imitation() -> None:
    residual_targets = ResidualTargets(None, 1)
    current_targets = numpy.full((1, 6), 0.4)
    residual_targets.build_policy_observation(numpy.zeros((1, 38)), current_targets)
    assert residual_targets.compute_actions(numpy.array([[0.3, -2.0, 0.0, 0.0, 0.0, 1.0]]), current_targets)[
        0
    ] == pytest.approx([0.3, -1.0, 0.0, 0.0, 0.0, 1.0])


def test_saved_residual_policy_reproduces_actions(tmp_path: Path) -> None:
    torch.manual_seed(4)
    residual_policy = make_residual_policy()
    residual_policy.observation_normalizer.add(
        numpy.random.default_rng(0).normal(2.0, 3.0, (50, RESIDUAL_OBSERVATION_SIZE))
    )
    save_policy(residual_policy, tmp_path / "correction.pt", {"seed": 4})
    loaded, facts = load_policy(tmp_path / "correction.pt")
    observations = numpy.random.default_rng(1).normal(size=(5, RESIDUAL_OBSERVATION_SIZE))
    assert facts == {"seed": 4}
    assert loaded.select_deterministic_actions(observations) == pytest.approx(
        residual_policy.select_deterministic_actions(observations)
    )


@pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않았다")
def test_update_changes_residual_but_not_imitation() -> None:
    torch.manual_seed(1)
    motors = load_the_motors(REAL_ARM_MOTORS_PATH)
    environment = RealTablePickEnvironment(6, 1, build_real_table(SCENE, motors), MotorsOfTheTraining(motors))
    residual_policy = make_residual_policy()
    before = residual_policy.networks.logarithm_of_the_standard_deviation.detach().clone()
    value_before_update = residual_policy.networks.network_of_the_value[0].weight.detach().clone()
    policy = CountingChunkPolicy()
    trainer = ResidualPolicyTrainer(
        residual_policy, environment, ActionChunkQueue(policy, 6), SUCCESS_REWARD, update_count=2, seed=1
    )
    _, statistics = trainer.update()
    # 처음에는 크리틱(critic)만 학습한다.
    assert torch.equal(before, residual_policy.networks.logarithm_of_the_standard_deviation)
    assert not torch.equal(value_before_update, residual_policy.networks.network_of_the_value[0].weight)
    trainer.completed_updates = CRITIC_ONLY_UPDATES
    trainer.update_count = CRITIC_ONLY_UPDATES + 1
    trainer.update()
    after = residual_policy.networks.logarithm_of_the_standard_deviation
    assert trainer.get_steps_per_update() == 6 * STEPS_PER_ROLLOUT
    assert len(statistics.grasped_fractions) == STEPS_PER_ROLLOUT
    assert not torch.equal(before, after)
    # 명령 묶음 하나가 3스텝이므로, 48스텝 동안 환경마다 16번 새로 받는다. 마지막에 관측을 만들 때 한 번 더 받는다.
    assert sum(policy.observation_counts) >= 6 * 17


@pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않았다")
def test_success_ends_episode_with_single_reward() -> None:
    motors = load_the_motors(REAL_ARM_MOTORS_PATH)
    environment = RealTablePickEnvironment(2, 1, build_real_table(SCENE, motors), MotorsOfTheTraining(motors))
    environment.steps_done[:] = 0
    # 첫째 환경의 블록을 상자 안에 놓는다. 팔은 시작 자세에 있어서 블록에 닿지 않는다.
    box_center = numpy.array([environment.task_table.box_center_m])
    environment.put_the_blocks(numpy.array([0]), box_center, numpy.array([0.0]))
    trainer = ResidualPolicyTrainer(
        make_residual_policy(has_imitation=False), environment, None, SUCCESS_REWARD, 1, seed=1
    )
    rewards = []
    for _ in range(45):
        result = environment.step(numpy.zeros((2, 6)))
        step_rewards, has_succeeded = trainer.compute_rewards_and_successes(result)
        rewards.append(step_rewards)
        trainer.reset_finished(has_succeeded, has_succeeded)
    total_rewards = numpy.sum(rewards, axis=0)
    assert total_rewards.tolist() == [1.0, 0.0]
    # 성공한 환경은 새 에피소드를 시작했으므로, 블록이 다시 상자 밖에 있다.
    assert not environment.blocks_in_the_box(environment.seen)[0]
