"""손으로 정육면체를 돌리는 과제가 약속대로 만들어졌는지 확인한다. 손마다 그 모델을 받은 PC에서만 돈다."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

FOLDER_OF_THE_REPOSITORY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FOLDER_OF_THE_REPOSITORY / "reinforcement_learning"))

import check_the_hand_before_learning  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import hand_of_allex as hand_of_allex_module  # noqa: E402  위와 같은 이유다.
import mujoco  # noqa: E402  위와 같은 이유다.
from check_the_hand_before_learning import turns_the_same_with_finer_physics  # noqa: E402  위와 같은 이유다.
from cube_on_the_hand import (  # noqa: E402  위와 같은 이유다.
    LARGEST_CHANGE_OF_THE_POSE,
    LARGEST_TURN_THAT_COUNTS,
    NUMBER_OF_VALUES_OF_THE_BEAT,
    NUMBER_OF_VALUES_OF_THE_SEEN_CUBE,
    PENALTY_OF_A_DROP,
    SECONDS_OF_ONE_STEP,
    STEPS_OF_A_BEAT,
    STEPS_OF_AN_EPISODE,
    CubesOnTheHands,
    RewardOfTheTask,
    directions_a_camera_can_tell,
    random_turns,
    turned_seen_from_above,
)
from find_a_pose_to_hold_the_cube import (  # noqa: E402  위와 같은 이유다.
    LARGEST_SPREAD_OF_THE_FINGERS,
    SearchOfAPose,
    fingers_press_on_each_other,
)
from hand_of_allex import FINGERS, NAME_OF_THE_PALM, POSE, hand_of_allex  # noqa: E402  위와 같은 이유다.
from hand_of_leap import FILE_OF_LEAP, hand_of_leap  # noqa: E402  위와 같은 이유다.
from hand_of_the_task import (  # noqa: E402  위와 같은 이유다.
    FRICTION_OF_THE_CUBE,
    FRICTION_OF_THE_LINKS,
    FRICTION_OF_THE_TIPS,
    HandOfTheTask,
)
from hands_to_choose import FILE_OF_ALLEX  # noqa: E402  위와 같은 이유다.
from measure_the_speed_of_the_fingers import speeds_of_the_joints  # noqa: E402  위와 같은 이유다.
from policy_of_the_hand import NetworksOfTheHand, load_the_policy, save_the_policy  # noqa: E402  위와 같은 이유다.
from ppo import RunningAverage  # noqa: E402  위와 같은 이유다.
from train_a_hand_with_ppo import (  # noqa: E402  위와 같은 이유다.
    CHANGE_OF_THE_POLICY_TO_KEEP,
    SETTINGS,
    LearningOfTheHand,
    PlanOfTheTraining,
    TrialsWithoutNoise,
    next_learning_rate,
)
from try_the_hand_policies import (  # noqa: E402  위와 같은 이유다.
    CONDITION_AS_IT_IS,
    CONDITION_FINER_PHYSICS,
    CONDITION_RANDOMIZED,
    RowOfTheTable,
    policies_that_pass,
)

needs_allex = pytest.mark.skipif(not FILE_OF_ALLEX.is_file(), reason="ALLEX 모델을 받지 않은 PC")
needs_leap = pytest.mark.skipif(not FILE_OF_LEAP.is_file(), reason="LEAP 손의 모델을 받지 않은 PC")
THE_TWO_HANDS = [pytest.param("leap", marks=needs_leap), pytest.param("allex", marks=needs_allex)]

NUMBER_OF_TRIALS = 32
STEPS_OF_FIVE_SECONDS = 100
STEPS_OF_THE_NOISE = 400
LARGEST_TILT_OF_THE_PALM_IN_DEGREES = 35


# 처음부터 값을 전체 범위에서 바꾸는 계획.
PLAN = PlanOfTheTraining(
    settings=SETTINGS,
    number_of_updates=100,
    share_with_one_hand=0.0,
    share_at_the_full_width=0.0,
    sees_the_cube=False,
    hears_the_beat=True,
    seed=1,
    device="cpu",
)


@pytest.fixture(scope="module", params=THE_TWO_HANDS)
def hand(request: pytest.FixtureRequest) -> HandOfTheTask:
    if request.param == "leap":
        return hand_of_leap(FILE_OF_LEAP)
    return hand_of_allex(FILE_OF_ALLEX)


@pytest.fixture(scope="module")
def allex() -> HandOfTheTask:
    return hand_of_allex(FILE_OF_ALLEX)


def new_environments(hand: HandOfTheTask, width_of_the_values: float = 0.0) -> CubesOnTheHands:
    return CubesOnTheHands(hand, NUMBER_OF_TRIALS, seed=3, width_of_the_values=width_of_the_values, number_of_threads=2)


def nothing_for(hand: HandOfTheTask) -> numpy.ndarray:
    return numpy.zeros((NUMBER_OF_TRIALS, hand.number_of_motors))


def hand_at_home(hand: HandOfTheTask) -> mujoco.MjData:
    """처음 자세의 손. 끝마디는 앞마디를 따라 굽힌다. 정육면체는 멀리 둔다."""
    model = hand.model
    data = mujoco.MjData(model)
    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = hand.home
    for coupling in range(model.neq):
        follower = model.jnt_qposadr[model.eq_obj1id[coupling]]
        leader = model.jnt_qposadr[model.eq_obj2id[coupling]]
        data.qpos[follower] = numpy.polynomial.polynomial.polyval(data.qpos[leader], model.eq_data[coupling, :5])
    first_position_of_the_cube = hand.number_of_joints
    data.qpos[first_position_of_the_cube : first_position_of_the_cube + 3] = (0.0, 0.0, 5.0)
    mujoco.mj_forward(model, data)
    return data


@needs_allex
def test_only_the_right_hand_of_allex_is_left(allex: HandOfTheTask) -> None:
    assert allex.number_of_motors == 15
    assert allex.number_of_joints == 20
    assert allex.model.neq == len(FINGERS)
    names = {allex.model.body(body).name for body in range(1, allex.model.nbody)}
    assert NAME_OF_THE_PALM in names
    assert not any(name.startswith("L_") for name in names)


@needs_allex
def test_the_motors_are_a_tenth_as_stiff_as_in_the_public_model(allex: HandOfTheTask) -> None:
    whole_robot = mujoco.MjModel.from_xml_path(str(FILE_OF_ALLEX))
    for motor in range(allex.model.nu):
        name = allex.model.actuator(motor).name
        ours, published = allex.model.actuator(name), whole_robot.actuator(name)
        assert ours.gainprm[0] == pytest.approx(0.1 * published.gainprm[0])
        # 버티는 힘을 곱하는 두 자리는 함께 바뀌어야 목표에서 멈춘다.
        assert ours.biasprm[1] == pytest.approx(-ours.gainprm[0])
        assert ours.biasprm[2] == pytest.approx(numpy.sqrt(0.1) * published.biasprm[2])


@needs_allex
def test_the_palm_of_allex_looks_up(allex: HandOfTheTask) -> None:
    palm = hand_at_home(allex).body(NAME_OF_THE_PALM).xmat.reshape(3, 3)
    # 모델에서 손바닥은 앞(+x)을 본다.
    assert palm[2, 0] > numpy.cos(numpy.radians(LARGEST_TILT_OF_THE_PALM_IN_DEGREES))


def test_the_fingers_do_not_press_on_anything_at_home(hand: HandOfTheTask) -> None:
    assert hand_at_home(hand).ncon == 0


@needs_allex
def test_the_pose_of_allex_holds_the_cube_even_when_the_fingers_shake(allex: HandOfTheTask) -> None:
    search = SearchOfAPose(FILE_OF_ALLEX, seed=1, number_of_threads=2)
    # 세 번의 시험을 모두 지나야 3을 넘는다.
    assert search.score_of(allex) > 3.0


@needs_allex
def test_the_search_draws_poses_the_motors_can_take() -> None:
    search = SearchOfAPose(FILE_OF_ALLEX, seed=2, number_of_threads=2)
    fresh = search.within_the_ranges(search.drawn_anew())
    changed = search.within_the_ranges(search.changed_a_little(fresh))
    for pose in (fresh, changed):
        angles = numpy.array(pose.angles)
        assert len(angles) == 15
        assert (angles >= search.lowest).all()
        assert (angles <= search.highest).all()
        assert numpy.abs(angles[3::3]).max() <= LARGEST_SPREAD_OF_THE_FINGERS
    assert changed != fresh
    search.try_a_pose()
    assert search.number_tried == 1


@needs_allex
def test_fingers_that_press_on_each_other_are_noticed(allex: HandOfTheTask) -> None:
    assert not fingers_press_on_each_other(allex)
    crossed = list(POSE.angles)
    crossed[3], crossed[6] = 0.5, -0.5
    assert fingers_press_on_each_other(hand_of_allex(FILE_OF_ALLEX, pose=replace(POSE, angles=tuple(crossed))))


def test_the_frictions_are_the_published_ones(hand: HandOfTheTask) -> None:
    model = hand.model
    cube = model.geom("cube").id
    touching = [shape for shape in range(model.ngeom) if model.geom_contype[shape] > 0 and shape != cube]
    links = [shape for shape in touching if shape not in hand.tips]
    assert model.geom_friction[cube, 0] == pytest.approx(FRICTION_OF_THE_CUBE)
    assert set(model.geom_friction[links, 0]) == {FRICTION_OF_THE_LINKS}
    assert set(model.geom_friction[list(hand.tips), 0]) == {FRICTION_OF_THE_TIPS}


def test_a_still_hand_keeps_the_cube(hand: HandOfTheTask) -> None:
    environments = new_environments(hand)
    dropped = numpy.zeros(NUMBER_OF_TRIALS, dtype=bool)
    for _ in range(STEPS_OF_FIVE_SECONDS):
        dropped |= environments.step(nothing_for(hand)).was_dropped
    assert dropped.mean() <= 0.1


def test_a_still_hand_does_not_turn_the_cube_whatever_the_step_of_the_physics(hand: HandOfTheTask) -> None:
    """모터의 힘이 너무 세거나 물리를 셈하는 간격이 너무 길면, 가만히 있는 손이 떨면서 정육면체를 돌린다."""
    for times in (1.0, 0.5):
        finer = replace(hand, seconds_of_a_physics_step=times * hand.seconds_of_a_physics_step)
        environments = new_environments(finer)
        assert environments.model.opt.timestep * environments.physics_steps_of_one_step == pytest.approx(0.05)
        for _ in range(STEPS_OF_FIVE_SECONDS):
            before = environments.turns.copy()
            environments.step(nothing_for(hand))
        # 정육면체가 손에 내려앉은 뒤의 마지막 스텝에서 잰다.
        assert numpy.median(numpy.abs(environments.turns - before)) < 1e-3


@needs_allex
def test_a_cube_turned_by_the_trembling_of_the_simulation_is_noticed(
    allex: HandOfTheTask, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(check_the_hand_before_learning, "NUMBER_OF_SHAKEN_HANDS", 48)
    assert turns_the_same_with_finer_physics(allex, number_of_threads=2)
    # 모델에 적힌 힘 그대로, 물리는 LEAP 손의 과제처럼 10ms마다.
    monkeypatch.setattr(hand_of_allex_module, "TIMES_OF_THE_STIFFNESS", 1.0)
    monkeypatch.setattr(hand_of_allex_module, "SECONDS_OF_A_PHYSICS_STEP", 0.01)
    assert not turns_the_same_with_finer_physics(hand_of_allex(FILE_OF_ALLEX), number_of_threads=2)


def test_the_largest_action_moves_the_joints_by_the_same_angle(hand: HandOfTheTask) -> None:
    environments = new_environments(hand)
    environments.states[:, environments.first_column_of_the_cube + 2] += 50.0
    for _ in range(STEPS_OF_FIVE_SECONDS):
        environments.step(nothing_for(hand) + 0.1)
    moved = environments.states[:, environments.columns_of_the_motors] - environments.home
    # 버티는 힘이 약해 손가락의 무게만큼 처지고, 관절의 마찰만큼 덜 간다.
    numpy.testing.assert_allclose(numpy.median(moved, axis=0), 0.1 * LARGEST_CHANGE_OF_THE_POSE, atol=0.05)


def turned_by_mujoco(before: numpy.ndarray, after: numpy.ndarray) -> float:
    """같은 것을 MuJoCo의 함수로 하나씩 셈한다."""
    back, difference, rotation = numpy.zeros(4), numpy.zeros(4), numpy.zeros(3)
    mujoco.mju_negQuat(back, before)
    mujoco.mju_mulQuat(difference, after, back)
    mujoco.mju_quat2Vel(rotation, difference, 1.0)
    return float(rotation[2])


def test_the_turn_between_two_poses_is_the_one_mujoco_gives() -> None:
    random_numbers = numpy.random.default_rng(11)
    before, after = random_turns(random_numbers, 40), random_turns(random_numbers, 40)
    expected = [turned_by_mujoco(*poses) for poses in zip(before, after, strict=True)]
    numpy.testing.assert_allclose(turned_seen_from_above(before, after), expected, atol=1e-9)
    numpy.testing.assert_allclose(turned_seen_from_above(before, before), 0.0, atol=1e-9)
    # 흔들었다가 제자리로 돌아오면, 가운데에서 어떻게 움직였든 합이 0이다.
    there_and_back = turned_seen_from_above(before, after) + turned_seen_from_above(after, before)
    numpy.testing.assert_allclose(there_and_back, 0.0, atol=1e-9)


def test_the_reward_is_the_turning_and_a_drop_is_punished(hand: HandOfTheTask) -> None:
    environments = new_environments(hand)
    first = environments.first_column_of_the_cube
    environments.states[0, first + 2] = hand.height_of_a_dropped_cube - 0.1
    before = environments.states[:, first + 3 : first + 7].copy()
    happened = environments.step(nothing_for(hand))
    after = environments.states[:, first + 3 : first + 7]
    turned = [turned_by_mujoco(*poses) for poses in zip(before, after, strict=True)]
    counted = numpy.clip(turned, -LARGEST_TURN_THAT_COUNTS, LARGEST_TURN_THAT_COUNTS)
    assert happened.was_dropped[0]
    assert not happened.was_dropped[1:].any()
    numpy.testing.assert_allclose(happened.rewards[1:], counted[1:], atol=1e-9)
    assert happened.rewards[0] == pytest.approx(counted[0] - PENALTY_OF_A_DROP * SECONDS_OF_ONE_STEP)
    numpy.testing.assert_allclose(happened.turned, numpy.array(turned) / (2 * numpy.pi), atol=1e-9)


def test_the_reward_can_be_counted_in_another_way(hand: HandOfTheTask) -> None:
    ours, published = new_environments(hand), new_environments(hand)
    published.reward = RewardOfTheTask(counts_the_angle_really_turned=False, penalty_of_a_drop=0.0)
    first = published.first_column_of_the_cube
    for environments in (ours, published):
        environments.states[0, first + 2] = hand.height_of_a_dropped_cube - 0.1
    random_numbers = numpy.random.default_rng(4)
    # 정육면체가 손에 떨어져 구르기 시작할 때까지 똑같이 움직인다.
    for _ in range(6):
        actions = random_numbers.uniform(-1.0, 1.0, (NUMBER_OF_TRIALS, hand.number_of_motors))
        happened, ours_happened = published.step(actions), ours.step(actions)
    read = published.values_of("cube_angvel")[:, 2] * SECONDS_OF_ONE_STEP
    counted = numpy.clip(read, -LARGEST_TURN_THAT_COUNTS, LARGEST_TURN_THAT_COUNTS)
    assert happened.was_dropped[0]
    numpy.testing.assert_allclose(happened.rewards, counted, atol=1e-12)
    # 보상만 다르고, 일어난 일은 같다.
    numpy.testing.assert_array_equal(happened.turned, ours_happened.turned)
    assert not numpy.allclose(happened.rewards[1:], ours_happened.rewards[1:])


def test_only_the_last_values_tell_where_the_cube_is(hand: HandOfTheTask) -> None:
    environments, moved = new_environments(hand), new_environments(hand)
    first = moved.first_column_of_the_cube
    moved.states[:, first : first + 3] += 0.05
    difference = moved.what_the_policy_knows() - environments.what_the_policy_knows()
    numpy.testing.assert_array_equal(difference[:, :-NUMBER_OF_VALUES_OF_THE_SEEN_CUBE], 0.0)
    places = difference[:, -NUMBER_OF_VALUES_OF_THE_SEEN_CUBE:][:, :3]
    numpy.testing.assert_allclose(places, 0.05, atol=1e-9)


def test_a_quarter_turn_of_the_cube_cannot_be_seen() -> None:
    random_numbers = numpy.random.default_rng(8)
    quaternions = random_turns(random_numbers, 50)
    noise = numpy.zeros((50, 3))
    seen = directions_a_camera_can_tell(quaternions, noise)
    for axis in numpy.eye(3):
        turned = numpy.empty_like(quaternions)
        for index, quaternion in enumerate(quaternions):
            quarter = numpy.empty(4)
            mujoco.mju_axisAngle2Quat(quarter, axis, numpy.pi / 2)
            mujoco.mju_mulQuat(turned[index], quaternion, quarter)
        numpy.testing.assert_allclose(directions_a_camera_can_tell(turned, noise)[:, :2], seen[:, :2], atol=1e-9)
    # 바로 놓인 정육면체를 위에서 보며 돌리면, 90도마다 같은 값이 되고 45도에서는 반대가 된다.
    flat = numpy.zeros((3, 4))
    for index, angle in enumerate((0.0, numpy.pi / 4, numpy.pi / 2)):
        mujoco.mju_axisAngle2Quat(flat[index], numpy.array([0.0, 0.0, 1.0]), angle)
    needles = directions_a_camera_can_tell(flat, numpy.zeros((3, 3)))[:, 2:]
    numpy.testing.assert_allclose(needles[2], needles[0], atol=1e-9)
    numpy.testing.assert_allclose(needles[1], -needles[0], atol=1e-9)


def beat_in(environments: CubesOnTheHands) -> numpy.ndarray:
    return environments.what_the_policy_knows()[:, :-NUMBER_OF_VALUES_OF_THE_SEEN_CUBE][:, -2:]


def test_the_beat_comes_back_after_a_second(hand: HandOfTheTask) -> None:
    environments = new_environments(hand)
    beats = [beat_in(environments)]
    for _ in range(STEPS_OF_A_BEAT):
        environments.step(nothing_for(hand))
        beats.append(beat_in(environments))
    numpy.testing.assert_allclose(beats[-1], beats[0], atol=1e-12)
    assert not numpy.allclose(beats[STEPS_OF_A_BEAT // 2], beats[0], atol=0.1)
    # 벌마다 다른 때에 시작한다.
    assert len(numpy.unique(numpy.round(beats[0], 6), axis=0)) > STEPS_OF_A_BEAT // 2


def test_the_time_is_up_after_the_last_step(hand: HandOfTheTask) -> None:
    environments = new_environments(hand)
    environments.steps_done[:] = STEPS_OF_AN_EPISODE - 1
    assert environments.step(nothing_for(hand)).time_is_up.all()


def test_the_hands_have_different_values_within_the_ranges(hand: HandOfTheTask) -> None:
    environments = new_environments(hand, 1.0)
    cube = environments.model.body("cube").id
    masses = numpy.array([one.body_mass[cube] for one in environments.models]) / hand.cube.mass
    assert masses.min() >= 0.8
    assert masses.max() <= 1.2
    assert len(numpy.unique(masses)) == NUMBER_OF_TRIALS
    frictions = numpy.array([one.geom_friction[list(hand.tips), 0] for one in environments.models])
    assert frictions.min() >= 0.5
    assert frictions.max() <= 1.0
    stiffness = numpy.array([one.actuator_gainprm[:, 0] for one in environments.models])
    times = stiffness / environments.model.actuator_gainprm[:, 0]
    assert times.min() >= 0.8
    assert times.max() <= 1.2
    # 버티는 힘을 곱하는 두 자리(gain과 bias)는 함께 바뀌어야 목표에서 멈춘다.
    numpy.testing.assert_allclose([one.actuator_biasprm[:, 1] for one in environments.models], -stiffness, rtol=1e-12)


def test_a_still_hand_keeps_a_cube_of_another_weight(hand: HandOfTheTask) -> None:
    """무게에서 나오는 상수를 다시 셈하지 않으면 계산이 흩어져, 정육면체의 무게만 바꿔도 열에 일곱을 떨어뜨렸다."""
    environments = new_environments(hand, 1.0)
    cube = environments.model.body("cube").id
    for one in environments.models:
        times = one.body_mass[cube] / hand.cube.mass
        assert one.body_invweight0[cube, 0] == pytest.approx(hand.model.body_invweight0[cube, 0] / times)
    dropped = numpy.zeros(NUMBER_OF_TRIALS, dtype=bool)
    for _ in range(STEPS_OF_FIVE_SECONDS):
        dropped |= environments.step(nothing_for(hand)).was_dropped
    assert dropped.mean() <= 0.1


def test_the_values_go_further_from_the_model_as_the_width_grows(hand: HandOfTheTask) -> None:
    largest_changes = []
    for width in (0.0, 0.25, 1.0):
        models = new_environments(hand, width).models
        stiffness = numpy.array([one.actuator_gainprm[:, 0] for one in models])
        largest_changes.append(float(numpy.max(numpy.abs(stiffness / hand.model.actuator_gainprm[:, 0] - 1.0))))
    assert largest_changes[0] == 0.0
    assert 0.04 < largest_changes[1] <= 0.05
    assert 0.18 < largest_changes[2] <= 0.2


def test_the_actions_are_shaken_less_and_less() -> None:
    plan = replace(PLAN, share_with_one_hand=0.2, share_at_the_full_width=0.6)
    assert [plan.largest_deviation_at(share) for share in (0.0, 0.4, 0.7, 1.0)] == pytest.approx(
        [0.7, 0.7, 0.475, 0.25]
    )
    networks = NetworksOfTheHand(32, 63, 15, 0.7)
    networks.shake_the_actions_at_most(0.4)
    deviations = torch.exp(networks.logarithm_of_the_standard_deviation.detach())
    numpy.testing.assert_allclose(deviations.numpy(), 0.4, rtol=1e-6)
    networks.shake_the_actions_at_most(0.6)
    numpy.testing.assert_allclose(
        torch.exp(networks.logarithm_of_the_standard_deviation.detach()).numpy(), 0.4, rtol=1e-6
    )


@pytest.mark.parametrize(("sees_the_cube", "hears_the_beat"), [(False, True), (True, True), (False, False)])
def test_a_policy_learns_from_what_it_is_allowed_to_know(
    hand: HandOfTheTask, *, sees_the_cube: bool, hears_the_beat: bool
) -> None:
    plan = replace(PLAN, number_of_updates=1, sees_the_cube=sees_the_cube, hears_the_beat=hears_the_beat)
    learning = LearningOfTheHand(new_environments(hand), plan)
    before = learning.policy()
    learning.update()
    after = learning.policy()
    # 관절의 각도와 바로 앞의 행동이 모터마다 하나씩, 그 뒤에 박자, 끝에 카메라로 본 정육면체.
    known = 2 * hand.number_of_motors
    known += NUMBER_OF_VALUES_OF_THE_BEAT * int(hears_the_beat)
    known += NUMBER_OF_VALUES_OF_THE_SEEN_CUBE * int(sees_the_cube)
    assert after.number_of_seen_values == known
    assert not numpy.allclose(before.weights[0], after.weights[0])
    assert after.actions_for(learning.environments.what_the_policy_knows()).shape == (32, hand.number_of_motors)


def row_with(policy: str, condition: str, *, passes: bool) -> RowOfTheTable:
    return RowOfTheTable(policy, condition, 8, 0.0, 0.0, 0.0, 0.0, passes)


def test_a_policy_passes_only_if_it_also_passes_with_finer_physics() -> None:
    rows = [
        row_with("real", CONDITION_AS_IT_IS, passes=True),
        row_with("trembling", CONDITION_AS_IT_IS, passes=True),
        row_with("real", CONDITION_FINER_PHYSICS, passes=True),
        row_with("trembling", CONDITION_FINER_PHYSICS, passes=False),
        row_with("real", CONDITION_RANDOMIZED, passes=False),
        row_with("trembling", CONDITION_RANDOMIZED, passes=True),
    ]
    assert policies_that_pass(rows) == ["real"]


def test_the_policy_that_drops_little_and_turns_most_is_kept() -> None:
    careful, fast, careless = TrialsWithoutNoise(1.2, 0.0), TrialsWithoutNoise(2.3, 0.05), TrialsWithoutNoise(4.0, 0.3)
    assert max([careful, fast, careless], key=TrialsWithoutNoise.score) is fast


def test_the_learning_rate_follows_the_change_of_the_policy() -> None:
    assert next_learning_rate(3e-4, 3.0 * CHANGE_OF_THE_POLICY_TO_KEEP) == pytest.approx(2e-4)
    assert next_learning_rate(3e-4, 0.1 * CHANGE_OF_THE_POLICY_TO_KEEP) == pytest.approx(4.5e-4)
    assert next_learning_rate(3e-4, CHANGE_OF_THE_POLICY_TO_KEEP) == 3e-4
    assert next_learning_rate(1e-5, 1.0) == 1e-5
    assert next_learning_rate(1e-3, 0.0) == 1e-3


def test_the_width_grows_between_the_two_moments() -> None:
    plan = replace(PLAN, share_with_one_hand=0.2, share_at_the_full_width=0.6)
    widths = [plan.width_of_the_values_at(share) for share in (0.0, 0.2, 0.3, 0.4, 0.6, 1.0)]
    assert widths == pytest.approx([0.0, 0.0, 0.25, 0.5, 1.0, 1.0])
    assert PLAN.width_of_the_values_at(0.0) == 1.0


def test_the_file_of_the_policy_gives_the_actions_of_the_network(tmp_path: Path) -> None:
    networks = NetworksOfTheHand(45, 63, 15, 0.2)
    average = RunningAverage((45,))
    random_numbers = numpy.random.default_rng(5)
    average.add(random_numbers.normal(2.0, 3.0, (200, 45)))
    observations = random_numbers.normal(2.0, 3.0, (8, 45))
    save_the_policy(networks.policy_with(average), tmp_path / "policy.npz")
    policy = load_the_policy(tmp_path / "policy.npz")
    seen = torch.as_tensor(average.normalized(observations), dtype=torch.float32)
    both = torch.cat([seen, torch.zeros(8, 63)], dim=1)
    expected = networks.mean_of_the_actions(both).detach().numpy()
    numpy.testing.assert_allclose(policy.actions_for(observations), expected, atol=1e-5)


def test_the_speed_of_the_fingers_leaves_out_the_cube() -> None:
    movement = numpy.zeros((5, 2, 3 + 7))
    movement[:, :, 0] = numpy.arange(5)[:, None] * -0.1
    movement[:, :, 3:] = numpy.arange(5)[:, None, None]
    speeds = speeds_of_the_joints(movement)
    assert speeds.shape == (4, 2, 3)
    numpy.testing.assert_allclose(speeds[..., 0], 2.0)
    numpy.testing.assert_allclose(speeds[..., 1:], 0.0)
