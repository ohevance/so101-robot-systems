"""손으로 정육면체를 돌리는 과제가 정해 둔 대로 동작하는지 확인한다. 손마다, 그 손의 모델을 받은 PC에서만 실행한다."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

REPOSITORY_DIRECTORY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "reinforcement_learning"))

import allex_hand as allex_hand_module  # noqa: E402  위와 같은 이유다.
import check_hand_simulation  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import mujoco  # noqa: E402  위와 같은 이유다.
from allex_hand import FINGER_NAMES, HOLDING_POSE, PALM_BODY_NAME, load_allex_hand  # noqa: E402  위와 같은 이유다.
from check_hand_simulation import is_rotation_same_with_finer_physics  # noqa: E402  위와 같은 이유다.
from cube_rotation_environment import (  # noqa: E402  위와 같은 이유다.
    ACTION_SCALE_RAD,
    CONTROL_PERIOD_S,
    CUBE_OBSERVATION_SIZE,
    DROP_PENALTY_RADPS,
    EPISODE_LENGTH_STEPS,
    MAX_REWARDED_ROTATION_RAD,
    PHASE_OBSERVATION_SIZE,
    PHASE_PERIOD_STEPS,
    ParallelCubeRotationEnvironment,
    RewardSettings,
    compute_visible_cube_orientation,
    compute_yaw_rotation_rad,
    sample_random_quaternions,
)
from evaluate_cube_rotation_policies import (  # noqa: E402  위와 같은 이유다.
    CONDITION_FINER_PHYSICS,
    CONDITION_NOMINAL,
    CONDITION_RANDOMIZED,
    PolicyResultRow,
    find_passing_policies,
)
from hand_options import ALLEX_MODEL_PATH  # noqa: E402  위와 같은 이유다.
from hand_policy import HandActorCritic, load_policy, save_policy  # noqa: E402  위와 같은 이유다.
from leap_hand import LEAP_MODEL_PATH, load_leap_hand  # noqa: E402  위와 같은 이유다.
from measure_finger_joint_speeds import compute_joint_speeds  # noqa: E402  위와 같은 이유다.
from ppo import RunningAverage  # noqa: E402  위와 같은 이유다.
from rotation_hand import (  # noqa: E402  위와 같은 이유다.
    CUBE_FRICTION,
    LINK_FRICTION,
    TIP_FRICTION,
    RotationHand,
)
from search_cube_holding_pose import (  # noqa: E402  위와 같은 이유다.
    MAX_FINGER_ABDUCTION_RAD,
    HoldingPoseSearch,
    is_hand_self_colliding,
)
from train_cube_rotation_with_ppo import (  # noqa: E402  위와 같은 이유다.
    SETTINGS,
    TARGET_KL_DIVERGENCE,
    EvaluationResult,
    HandPolicyTrainer,
    TrainingPlan,
    adapt_learning_rate,
)

needs_allex = pytest.mark.skipif(not ALLEX_MODEL_PATH.is_file(), reason="ALLEX 모델을 받지 않은 PC")
needs_leap = pytest.mark.skipif(not LEAP_MODEL_PATH.is_file(), reason="LEAP 손의 모델을 받지 않은 PC")
HAND_PARAMETERS = [pytest.param("leap", marks=needs_leap), pytest.param("allex", marks=needs_allex)]

EPISODE_COUNT = 32
FIVE_SECOND_STEPS = 100
NOISE_STEPS = 400
MAX_PALM_TILT_DEG = 35


# 처음부터 값을 전체 범위에서 바꾸는 학습 계획.
FULL_RANDOMIZATION_PLAN = TrainingPlan(
    settings=SETTINGS,
    update_count=100,
    nominal_hand_fraction=0.0,
    full_randomization_fraction=0.0,
    observes_cube=False,
    observes_phase=True,
    seed=1,
    device="cpu",
)


@pytest.fixture(scope="module", params=HAND_PARAMETERS)
def hand(request: pytest.FixtureRequest) -> RotationHand:
    if request.param == "leap":
        return load_leap_hand(LEAP_MODEL_PATH)
    return load_allex_hand(ALLEX_MODEL_PATH)


@pytest.fixture(scope="module")
def allex() -> RotationHand:
    return load_allex_hand(ALLEX_MODEL_PATH)


def make_environment(hand: RotationHand, randomization_scale: float = 0.0) -> ParallelCubeRotationEnvironment:
    return ParallelCubeRotationEnvironment(
        hand, EPISODE_COUNT, seed=3, randomization_scale=randomization_scale, thread_count=2
    )


def make_zero_actions(hand: RotationHand) -> numpy.ndarray:
    return numpy.zeros((EPISODE_COUNT, hand.motor_count))


def place_hand_at_home(hand: RotationHand) -> mujoco.MjData:
    """처음 자세의 손을 만든다. 끝마디의 각도는 앞마디에 맞춰 계산하고, 정육면체는 멀리 둔다."""
    model = hand.model
    data = mujoco.MjData(model)
    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = hand.home_targets_rad
    for coupling_index in range(model.neq):
        follower = model.jnt_qposadr[model.eq_obj1id[coupling_index]]
        leader = model.jnt_qposadr[model.eq_obj2id[coupling_index]]
        data.qpos[follower] = numpy.polynomial.polynomial.polyval(data.qpos[leader], model.eq_data[coupling_index, :5])
    first_cube_index = hand.joint_count
    data.qpos[first_cube_index : first_cube_index + 3] = (0.0, 0.0, 5.0)
    mujoco.mj_forward(model, data)
    return data


@needs_allex
def test_allex_model_contains_only_right_hand(allex: RotationHand) -> None:
    assert allex.motor_count == 15
    assert allex.joint_count == 20
    assert allex.model.neq == len(FINGER_NAMES)
    names = {allex.model.body(body).name for body in range(1, allex.model.nbody)}
    assert PALM_BODY_NAME in names
    assert not any(name.startswith("L_") for name in names)


@needs_allex
def test_motor_stiffness_is_tenth_of_published_value(allex: RotationHand) -> None:
    whole_robot = mujoco.MjModel.from_xml_path(str(ALLEX_MODEL_PATH))
    for motor in range(allex.model.nu):
        name = allex.model.actuator(motor).name
        our_actuator, published_actuator = allex.model.actuator(name), whole_robot.actuator(name)
        assert our_actuator.gainprm[0] == pytest.approx(0.1 * published_actuator.gainprm[0])
        # 버티는 힘이 들어가는 두 항(gain과 bias)이 함께 바뀌어야 목표 각도에서 멈춘다.
        assert our_actuator.biasprm[1] == pytest.approx(-our_actuator.gainprm[0])
        assert our_actuator.biasprm[2] == pytest.approx(numpy.sqrt(0.1) * published_actuator.biasprm[2])


@needs_allex
def test_allex_palm_faces_up(allex: RotationHand) -> None:
    palm = place_hand_at_home(allex).body(PALM_BODY_NAME).xmat.reshape(3, 3)
    # 모델에서 손바닥은 앞(+x)을 본다.
    assert palm[2, 0] > numpy.cos(numpy.radians(MAX_PALM_TILT_DEG))


def test_hand_has_no_contacts_at_home(hand: RotationHand) -> None:
    assert place_hand_at_home(hand).ncon == 0


@needs_allex
def test_allex_pose_holds_cube_while_fingers_shake(allex: RotationHand) -> None:
    search = HoldingPoseSearch(ALLEX_MODEL_PATH, seed=1, thread_count=2)
    # 세 번의 시험을 모두 통과해야 점수가 3을 넘는다.
    assert search.compute_score(allex) > 3.0


@needs_allex
def test_search_proposes_poses_within_motor_ranges() -> None:
    search = HoldingPoseSearch(ALLEX_MODEL_PATH, seed=2, thread_count=2)
    new_pose = search.clip_to_ranges(search.sample_new_pose())
    perturbed_pose = search.clip_to_ranges(search.perturb_pose(new_pose))
    for pose in (new_pose, perturbed_pose):
        angles = numpy.array(pose.joint_angles_rad)
        assert len(angles) == 15
        assert (angles >= search.min_angles_rad).all()
        assert (angles <= search.max_angles_rad).all()
        assert numpy.abs(angles[3::3]).max() <= MAX_FINGER_ABDUCTION_RAD
    assert perturbed_pose != new_pose
    search.try_next_pose()
    assert search.tried_pose_count == 1


@needs_allex
def test_self_collision_is_detected(allex: RotationHand) -> None:
    assert not is_hand_self_colliding(allex)
    crossed = list(HOLDING_POSE.joint_angles_rad)
    crossed[3], crossed[6] = 0.5, -0.5
    assert is_hand_self_colliding(
        load_allex_hand(ALLEX_MODEL_PATH, pose=replace(HOLDING_POSE, joint_angles_rad=tuple(crossed)))
    )


def test_friction_matches_published_values(hand: RotationHand) -> None:
    model = hand.model
    cube = model.geom("cube").id
    touching = [shape for shape in range(model.ngeom) if model.geom_contype[shape] > 0 and shape != cube]
    links = [shape for shape in touching if shape not in hand.tip_geom_ids]
    assert model.geom_friction[cube, 0] == pytest.approx(CUBE_FRICTION)
    assert set(model.geom_friction[links, 0]) == {LINK_FRICTION}
    assert set(model.geom_friction[list(hand.tip_geom_ids), 0]) == {TIP_FRICTION}


def test_still_hand_holds_cube(hand: RotationHand) -> None:
    environment = make_environment(hand)
    dropped = numpy.zeros(EPISODE_COUNT, dtype=bool)
    for _ in range(FIVE_SECOND_STEPS):
        dropped |= environment.step(make_zero_actions(hand)).is_dropped
    assert dropped.mean() <= 0.1


def test_still_hand_does_not_rotate_cube_at_any_timestep(hand: RotationHand) -> None:
    """모터의 힘이 너무 세거나 물리 계산의 시간 간격이 너무 길면, 가만히 있는 손이 떨리면서 정육면체를 돌린다."""
    for stiffness_scales in (1.0, 0.5):
        finer_hand = replace(hand, physics_timestep_s=stiffness_scales * hand.physics_timestep_s)
        environment = make_environment(finer_hand)
        assert environment.model.opt.timestep * environment.physics_steps_per_control_step == pytest.approx(0.05)
        for _ in range(FIVE_SECOND_STEPS):
            before = environment.revolutions.copy()
            environment.step(make_zero_actions(hand))
        # 정육면체가 손 위에 내려앉은 뒤의 마지막 스텝에서 비교한다.
        assert numpy.median(numpy.abs(environment.revolutions - before)) < 1e-3


@needs_allex
def test_rotation_caused_by_simulation_jitter_is_detected(allex: RotationHand, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check_hand_simulation, "SHAKEN_HAND_COUNT", 48)
    assert is_rotation_same_with_finer_physics(allex, thread_count=2)
    # 모델에 적힌 힘을 그대로 쓰고, 물리는 LEAP 손의 과제처럼 10ms 간격으로 계산한다.
    monkeypatch.setattr(allex_hand_module, "STIFFNESS_SCALE", 1.0)
    monkeypatch.setattr(allex_hand_module, "PHYSICS_TIMESTEP_S", 0.01)
    assert not is_rotation_same_with_finer_physics(load_allex_hand(ALLEX_MODEL_PATH), thread_count=2)


def test_same_action_moves_joints_by_same_angle(hand: RotationHand) -> None:
    environment = make_environment(hand)
    environment.states[:, environment.first_cube_column + 2] += 50.0
    for _ in range(FIVE_SECOND_STEPS):
        environment.step(make_zero_actions(hand) + 0.1)
    moved = environment.states[:, environment.motor_position_columns] - environment.home_targets_rad
    # 버티는 힘이 약해서 손가락의 무게만큼 처지고, 관절의 마찰 때문에 덜 움직인다.
    numpy.testing.assert_allclose(numpy.median(moved, axis=0), 0.1 * ACTION_SCALE_RAD, atol=0.05)


def compute_yaw_rotation_with_mujoco(before: numpy.ndarray, after: numpy.ndarray) -> float:
    """같은 값을 MuJoCo의 함수로 하나씩 계산한다."""
    inverse_quaternion, difference, rotation = numpy.zeros(4), numpy.zeros(4), numpy.zeros(3)
    mujoco.mju_negQuat(inverse_quaternion, before)
    mujoco.mju_mulQuat(difference, after, inverse_quaternion)
    mujoco.mju_quat2Vel(rotation, difference, 1.0)
    return float(rotation[2])


def test_yaw_rotation_matches_mujoco() -> None:
    random_generator = numpy.random.default_rng(11)
    before, after = sample_random_quaternions(random_generator, 40), sample_random_quaternions(random_generator, 40)
    expected = [compute_yaw_rotation_with_mujoco(*poses) for poses in zip(before, after, strict=True)]
    numpy.testing.assert_allclose(compute_yaw_rotation_rad(before, after), expected, atol=1e-9)
    numpy.testing.assert_allclose(compute_yaw_rotation_rad(before, before), 0.0, atol=1e-9)
    # 흔들었다가 제자리로 돌아오면, 중간에 어떻게 움직였든 더한 값이 0이다.
    round_trip_rad = compute_yaw_rotation_rad(before, after) + compute_yaw_rotation_rad(after, before)
    numpy.testing.assert_allclose(round_trip_rad, 0.0, atol=1e-9)


def test_reward_is_rotation_minus_drop_penalty(hand: RotationHand) -> None:
    environment = make_environment(hand)
    first = environment.first_cube_column
    environment.states[0, first + 2] = hand.drop_height_m - 0.1
    before = environment.states[:, first + 3 : first + 7].copy()
    step_result = environment.step(make_zero_actions(hand))
    after = environment.states[:, first + 3 : first + 7]
    rotation_rad = [compute_yaw_rotation_with_mujoco(*poses) for poses in zip(before, after, strict=True)]
    rewarded_rotation_rad = numpy.clip(rotation_rad, -MAX_REWARDED_ROTATION_RAD, MAX_REWARDED_ROTATION_RAD)
    assert step_result.is_dropped[0]
    assert not step_result.is_dropped[1:].any()
    numpy.testing.assert_allclose(step_result.rewards[1:], rewarded_rotation_rad[1:], atol=1e-9)
    assert step_result.rewards[0] == pytest.approx(rewarded_rotation_rad[0] - DROP_PENALTY_RADPS * CONTROL_PERIOD_S)
    numpy.testing.assert_allclose(step_result.revolutions, numpy.array(rotation_rad) / (2 * numpy.pi), atol=1e-9)


def test_reward_can_use_angular_velocity_reading(hand: RotationHand) -> None:
    our_actuator, published_actuator = make_environment(hand), make_environment(hand)
    published_actuator.reward_settings = RewardSettings(uses_actual_rotation=False, drop_penalty_radps=0.0)
    first = published_actuator.first_cube_column
    for environment in (our_actuator, published_actuator):
        environment.states[0, first + 2] = hand.drop_height_m - 0.1
    random_generator = numpy.random.default_rng(4)
    # 정육면체가 손 위에 떨어져서 구르기 시작할 때까지 두 환경을 똑같이 움직인다.
    for _ in range(6):
        actions = random_generator.uniform(-1.0, 1.0, (EPISODE_COUNT, hand.motor_count))
        step_result, our_step_result = published_actuator.step(actions), our_actuator.step(actions)
    velocity_reading_rad = published_actuator.get_sensor_values("cube_angvel")[:, 2] * CONTROL_PERIOD_S
    rewarded_rotation_rad = numpy.clip(velocity_reading_rad, -MAX_REWARDED_ROTATION_RAD, MAX_REWARDED_ROTATION_RAD)
    assert step_result.is_dropped[0]
    numpy.testing.assert_allclose(step_result.rewards, rewarded_rotation_rad, atol=1e-12)
    # 보상만 다르고 나머지 결과는 같다.
    numpy.testing.assert_array_equal(step_result.revolutions, our_step_result.revolutions)
    assert not numpy.allclose(step_result.rewards[1:], our_step_result.rewards[1:])


def test_only_last_observations_describe_cube_position(hand: RotationHand) -> None:
    environment, moved = make_environment(hand), make_environment(hand)
    first = moved.first_cube_column
    moved.states[:, first : first + 3] += 0.05
    difference = moved.build_observations() - environment.build_observations()
    numpy.testing.assert_array_equal(difference[:, :-CUBE_OBSERVATION_SIZE], 0.0)
    position_differences = difference[:, -CUBE_OBSERVATION_SIZE:][:, :3]
    numpy.testing.assert_allclose(position_differences, 0.05, atol=1e-9)


def test_quarter_turn_of_cube_is_not_visible() -> None:
    random_generator = numpy.random.default_rng(8)
    quaternions = sample_random_quaternions(random_generator, 50)
    noise = numpy.zeros((50, 3))
    visible_orientations = compute_visible_cube_orientation(quaternions, noise)
    for axis in numpy.eye(3):
        rotation_rad = numpy.empty_like(quaternions)
        for index, quaternion in enumerate(quaternions):
            quarter = numpy.empty(4)
            mujoco.mju_axisAngle2Quat(quarter, axis, numpy.pi / 2)
            mujoco.mju_mulQuat(rotation_rad[index], quaternion, quarter)
        numpy.testing.assert_allclose(
            compute_visible_cube_orientation(rotation_rad, noise)[:, :2], visible_orientations[:, :2], atol=1e-9
        )
    # 똑바로 놓인 정육면체를 위에서 보면서 돌리면, 90도마다 같은 값이 되고 45도에서는 부호가 반대가 된다.
    flat = numpy.zeros((3, 4))
    for index, angle in enumerate((0.0, numpy.pi / 4, numpy.pi / 2)):
        mujoco.mju_axisAngle2Quat(flat[index], numpy.array([0.0, 0.0, 1.0]), angle)
    edge_directions = compute_visible_cube_orientation(flat, numpy.zeros((3, 3)))[:, 2:]
    numpy.testing.assert_allclose(edge_directions[2], edge_directions[0], atol=1e-9)
    numpy.testing.assert_allclose(edge_directions[1], -edge_directions[0], atol=1e-9)


def get_phase_observation(environment: ParallelCubeRotationEnvironment) -> numpy.ndarray:
    return environment.build_observations()[:, :-CUBE_OBSERVATION_SIZE][:, -2:]


def test_phase_repeats_every_second(hand: RotationHand) -> None:
    environment = make_environment(hand)
    phase_observations = [get_phase_observation(environment)]
    for _ in range(PHASE_PERIOD_STEPS):
        environment.step(make_zero_actions(hand))
        phase_observations.append(get_phase_observation(environment))
    numpy.testing.assert_allclose(phase_observations[-1], phase_observations[0], atol=1e-12)
    assert not numpy.allclose(phase_observations[PHASE_PERIOD_STEPS // 2], phase_observations[0], atol=0.1)
    # 환경마다 주기의 다른 시점에서 시작한다.
    assert len(numpy.unique(numpy.round(phase_observations[0], 6), axis=0)) > PHASE_PERIOD_STEPS // 2


def test_episode_times_out_after_last_step(hand: RotationHand) -> None:
    environment = make_environment(hand)
    environment.episode_steps[:] = EPISODE_LENGTH_STEPS - 1
    assert environment.step(make_zero_actions(hand)).is_timed_out.all()


def test_randomized_values_stay_within_ranges(hand: RotationHand) -> None:
    environment = make_environment(hand, 1.0)
    cube = environment.model.body("cube").id
    masses = numpy.array([model.body_mass[cube] for model in environment.models]) / hand.cube.mass_kg
    assert masses.min() >= 0.8
    assert masses.max() <= 1.2
    assert len(numpy.unique(masses)) == EPISODE_COUNT
    frictions = numpy.array([model.geom_friction[list(hand.tip_geom_ids), 0] for model in environment.models])
    assert frictions.min() >= 0.5
    assert frictions.max() <= 1.0
    stiffness = numpy.array([model.actuator_gainprm[:, 0] for model in environment.models])
    stiffness_scales = stiffness / environment.model.actuator_gainprm[:, 0]
    assert stiffness_scales.min() >= 0.8
    assert stiffness_scales.max() <= 1.2
    # 버티는 힘이 들어가는 두 항(gain과 bias)이 함께 바뀌어야 목표 각도에서 멈춘다.
    numpy.testing.assert_allclose(
        [model.actuator_biasprm[:, 1] for model in environment.models], -stiffness, rtol=1e-12
    )


def test_still_hand_holds_cube_with_randomized_mass(hand: RotationHand) -> None:
    """무게에서 나오는 상수를 다시 계산하지 않았을 때는 계산이 발산해서, 정육면체의 무게만 바꿔도 10번 가운데 7번을
    떨어뜨렸다."""
    environment = make_environment(hand, 1.0)
    cube = environment.model.body("cube").id
    for model in environment.models:
        stiffness_scales = model.body_mass[cube] / hand.cube.mass_kg
        assert model.body_invweight0[cube, 0] == pytest.approx(hand.model.body_invweight0[cube, 0] / stiffness_scales)
    dropped = numpy.zeros(EPISODE_COUNT, dtype=bool)
    for _ in range(FIVE_SECOND_STEPS):
        dropped |= environment.step(make_zero_actions(hand)).is_dropped
    assert dropped.mean() <= 0.1


def test_randomization_grows_with_scale(hand: RotationHand) -> None:
    max_changes = []
    for randomization_scale in (0.0, 0.25, 1.0):
        models = make_environment(hand, randomization_scale).models
        stiffness = numpy.array([model.actuator_gainprm[:, 0] for model in models])
        max_changes.append(float(numpy.max(numpy.abs(stiffness / hand.model.actuator_gainprm[:, 0] - 1.0))))
    assert max_changes[0] == 0.0
    assert 0.04 < max_changes[1] <= 0.05
    assert 0.18 < max_changes[2] <= 0.2


def test_action_standard_deviation_decreases() -> None:
    plan = replace(FULL_RANDOMIZATION_PLAN, nominal_hand_fraction=0.2, full_randomization_fraction=0.6)
    assert [plan.compute_max_action_standard_deviation(progress) for progress in (0.0, 0.4, 0.7, 1.0)] == pytest.approx(
        [0.7, 0.7, 0.475, 0.25]
    )
    networks = HandActorCritic(32, 63, 15, 0.7)
    networks.limit_action_standard_deviation(0.4)
    standard_deviations = torch.exp(networks.logarithm_of_the_standard_deviation.detach())
    numpy.testing.assert_allclose(standard_deviations.numpy(), 0.4, rtol=1e-6)
    networks.limit_action_standard_deviation(0.6)
    numpy.testing.assert_allclose(
        torch.exp(networks.logarithm_of_the_standard_deviation.detach()).numpy(), 0.4, rtol=1e-6
    )


@pytest.mark.parametrize(("observes_cube", "observes_phase"), [(False, True), (True, True), (False, False)])
def test_policy_learns_only_from_allowed_observations(
    hand: RotationHand, *, observes_cube: bool, observes_phase: bool
) -> None:
    plan = replace(FULL_RANDOMIZATION_PLAN, update_count=1, observes_cube=observes_cube, observes_phase=observes_phase)
    trainer = HandPolicyTrainer(make_environment(hand), plan)
    before = trainer.export_policy()
    trainer.update()
    after = trainer.export_policy()
    # 관절 각도와 직전에 보낸 명령이 모터마다 하나씩이고, 그 뒤에 주기 신호, 마지막에 카메라로 본 정육면체가 온다.
    expected_observation_size = 2 * hand.motor_count
    expected_observation_size += PHASE_OBSERVATION_SIZE * int(observes_phase)
    expected_observation_size += CUBE_OBSERVATION_SIZE * int(observes_cube)
    assert after.observation_size == expected_observation_size
    assert not numpy.allclose(before.weights[0], after.weights[0])
    assert after.compute_actions(trainer.environment.build_observations()).shape == (32, hand.motor_count)


def make_result_row(policy: str, condition: str, *, meets_criteria: bool) -> PolicyResultRow:
    return PolicyResultRow(policy, condition, 8, 0.0, 0.0, 0.0, 0.0, meets_criteria)


def test_policy_must_also_pass_with_finer_physics() -> None:
    rows = [
        make_result_row("real", CONDITION_NOMINAL, meets_criteria=True),
        make_result_row("trembling", CONDITION_NOMINAL, meets_criteria=True),
        make_result_row("real", CONDITION_FINER_PHYSICS, meets_criteria=True),
        make_result_row("trembling", CONDITION_FINER_PHYSICS, meets_criteria=False),
        make_result_row("real", CONDITION_RANDOMIZED, meets_criteria=False),
        make_result_row("trembling", CONDITION_RANDOMIZED, meets_criteria=True),
    ]
    assert find_passing_policies(rows) == ["real"]


def test_best_policy_drops_little_and_rotates_most() -> None:
    careful, fast, careless = EvaluationResult(1.2, 0.0), EvaluationResult(2.3, 0.05), EvaluationResult(4.0, 0.3)
    assert max([careful, fast, careless], key=EvaluationResult.compute_score) is fast


def test_learning_rate_follows_kl_divergence() -> None:
    assert adapt_learning_rate(3e-4, 3.0 * TARGET_KL_DIVERGENCE) == pytest.approx(2e-4)
    assert adapt_learning_rate(3e-4, 0.1 * TARGET_KL_DIVERGENCE) == pytest.approx(4.5e-4)
    assert adapt_learning_rate(3e-4, TARGET_KL_DIVERGENCE) == 3e-4
    assert adapt_learning_rate(1e-5, 1.0) == 1e-5
    assert adapt_learning_rate(1e-3, 0.0) == 1e-3


def test_randomization_scale_grows_linearly() -> None:
    plan = replace(FULL_RANDOMIZATION_PLAN, nominal_hand_fraction=0.2, full_randomization_fraction=0.6)
    randomization_scales = [plan.compute_randomization_scale(progress) for progress in (0.0, 0.2, 0.3, 0.4, 0.6, 1.0)]
    assert randomization_scales == pytest.approx([0.0, 0.0, 0.25, 0.5, 1.0, 1.0])
    assert FULL_RANDOMIZATION_PLAN.compute_randomization_scale(0.0) == 1.0


def test_saved_policy_reproduces_network_actions(tmp_path: Path) -> None:
    networks = HandActorCritic(45, 63, 15, 0.2)
    observation_statistics = RunningAverage((45,))
    random_generator = numpy.random.default_rng(5)
    observation_statistics.add(random_generator.normal(2.0, 3.0, (200, 45)))
    observations = random_generator.normal(2.0, 3.0, (8, 45))
    save_policy(networks.export_policy(observation_statistics), tmp_path / "policy.npz")
    policy = load_policy(tmp_path / "policy.npz")
    visible_orientations = torch.as_tensor(observation_statistics.normalized(observations), dtype=torch.float32)
    both = torch.cat([visible_orientations, torch.zeros(8, 63)], dim=1)
    expected = networks.mean_of_the_actions(both).detach().numpy()
    numpy.testing.assert_allclose(policy.compute_actions(observations), expected, atol=1e-5)


def test_joint_speeds_exclude_cube() -> None:
    motion = numpy.zeros((5, 2, 3 + 7))
    motion[:, :, 0] = numpy.arange(5)[:, None] * -0.1
    motion[:, :, 3:] = numpy.arange(5)[:, None, None]
    speeds = compute_joint_speeds(motion)
    assert speeds.shape == (4, 2, 3)
    numpy.testing.assert_allclose(speeds[..., 0], 2.0)
    numpy.testing.assert_allclose(speeds[..., 1:], 0.0)
