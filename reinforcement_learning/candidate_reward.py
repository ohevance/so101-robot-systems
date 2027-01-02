"""에이전트가 쓴 보상 코드를 검사하고 실행한다.

에이전트가 쓴 코드는 신뢰할 수 없는 코드다. 그래서 파이썬 전체가 아니라, 계산에 필요한 일부 문법만 허용한다.
- 함수 하나(reward)만 있어야 한다. 함수 안에는 이름에 값을 넣는 줄과 return만 쓸 수 있다.
- 호출할 수 있는 것은 아래에 적은 numpy 함수뿐이다. import, 반복문, 파일 접근, 밑줄로 시작하는 이름은 거부한다.
- 읽을 수 있는 것은 RewardObservation의 값뿐이다. 팔과 블록의 관측에서 계산한 값이고, 실제 팔에서도 알 수 있는 값이다.
거부할 때는 이유를 글로 돌려준다. 에이전트는 그 글을 읽고 코드를 고친다.
"""

import ast
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import numpy
from so101_pick_environments import (
    ANGLE_OF_AN_OPEN_JAW,
    HEIGHT_OF_THE_BLOCK_ON_THE_DESK,
    INDEX_OF_THE_JAW,
    NUMBER_OF_JOINTS,
    NUMBER_OF_OBSERVED_VALUES,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_judgment import HEIGHT_OF_THE_RIM_OF_THE_BOX, InnerLimitsOfTheBox

REWARD_FUNCTION_NAME = "reward"
REWARD_ARGUMENT_NAME = "seen"
MAX_CODE_LENGTH = 6000
MAX_TERM_COUNT = 10
MAX_TERM_VALUE = 100.0

# 관측(값 38개, so101_pick_environments.py)에서 쓰는 열.
JOINT_POSITION_COLUMNS = slice(0, NUMBER_OF_JOINTS)
JOINT_VELOCITY_COLUMNS = slice(NUMBER_OF_JOINTS, 2 * NUMBER_OF_JOINTS)
BLOCK_POSITION_COLUMNS = slice(21, 24)
HAND_TO_BLOCK_COLUMNS = slice(30, 33)
BLOCK_TO_ABOVE_BOX_COLUMNS = slice(33, 36)
FIXED_JAW_CONTACT_COLUMN = 36
MOVING_JAW_CONTACT_COLUMN = 37

NUMPY_ALIASES = ("numpy", "np")
ALLOWED_NUMPY_FUNCTIONS = (
    "abs",
    "clip",
    "cos",
    "exp",
    "log1p",
    "logical_and",
    "logical_not",
    "logical_or",
    "maximum",
    "minimum",
    "ones_like",
    "sign",
    "sin",
    "sqrt",
    "square",
    "tanh",
    "where",
    "zeros_like",
)
# 계산식을 쓰는 데 필요한 문법만 허용한다.
ALLOWED_SYNTAX_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Assign,
    ast.Return,
    ast.Expr,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.Dict,
    ast.Call,
    ast.keyword,
    ast.Attribute,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.UnaryOp,
    ast.USub,
    ast.Invert,
    ast.Compare,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)
REJECTED_SYNTAX_MESSAGES = {
    ast.Import: "import는 쓸 수 없습니다. numpy는 이미 있습니다",
    ast.ImportFrom: "import는 쓸 수 없습니다. numpy는 이미 있습니다",
    ast.If: "if는 쓸 수 없습니다. 값이 환경마다 다른 배열이므로 numpy.where를 쓰세요",
    ast.IfExp: "'값 if 조건 else 값'은 쓸 수 없습니다. numpy.where를 쓰세요",
    ast.BoolOp: "and, or는 배열에 쓸 수 없습니다. numpy.logical_and, numpy.logical_or를 쓰세요",
    ast.Not: "not은 배열에 쓸 수 없습니다. numpy.logical_not을 쓰세요",
    ast.For: "for는 쓸 수 없습니다. 배열을 한꺼번에 셈하세요",
    ast.While: "while은 쓸 수 없습니다. 배열을 한꺼번에 셈하세요",
    ast.AugAssign: "+= 같은 줄은 쓸 수 없습니다. 이름에 새 값을 넣으세요",
    ast.Subscript: "대괄호로 칸을 고르는 것은 쓸 수 없습니다",
}


class RewardRejectedError(Exception):
    """에이전트의 코드를 거부하는 이유. 이 글은 에이전트에게 그대로 돌려준다."""


@dataclass(frozen=True)
class RewardObservation:
    """보상 코드가 읽을 수 있는 값. 모두 환경마다 값이 하나씩인 배열이다. 길이는 m, 각도는 rad, 시간은 초다.

    항목 이름은 에이전트가 쓰는 코드(seen.<이름>)에 나오는 이름이라, 실험을 실행했을 때의 이름 그대로 둔다.
    """

    distance_from_the_hand_to_the_block: numpy.ndarray
    height_of_the_block_above_the_desk: numpy.ndarray
    distance_from_the_block_to_above_the_box: numpy.ndarray
    how_open_the_jaws_are: numpy.ndarray
    fixed_jaw_touches_the_block: numpy.ndarray
    moving_jaw_touches_the_block: numpy.ndarray
    block_is_between_the_walls_of_the_box: numpy.ndarray
    block_rests_in_the_box: numpy.ndarray
    speed_of_the_joints: numpy.ndarray
    size_of_the_action: numpy.ndarray
    seconds_since_the_start: numpy.ndarray


REWARD_OBSERVATION_DESCRIPTIONS = {
    "distance_from_the_hand_to_the_block": "두 턱의 끝 사이에서 블록의 가운데까지. 처음에 0.1~0.35, 쥐면 0.015 안",
    "height_of_the_block_above_the_desk": "블록이 책상에서 뜬 높이. 책상에 놓여 있으면 0, 상자의 벽을 넘으려면 0.08쯤",
    "distance_from_the_block_to_above_the_box": "블록에서 상자 바로 위의 자리(높이 0.1쯤)까지의 거리",
    "how_open_the_jaws_are": "집게를 벌린 정도. 0은 다 오므림, 1은 다 벌림. 블록을 쥐면 0.3쯤",
    "fixed_jaw_touches_the_block": "고정된 턱이 블록에 닿았으면 1, 아니면 0",
    "moving_jaw_touches_the_block": "움직이는 턱이 블록에 닿았으면 1, 아니면 0. 두 턱이 모두 닿으면 쥔 것이다",
    "block_is_between_the_walls_of_the_box": "위에서 볼 때 블록이 상자의 네 벽 사이면 1(높이는 안 봄), 아니면 0",
    "block_rests_in_the_box": "블록이 상자 안에 있고 두 턱이 떨어져 있으면 1, 아니면 0. 1초 이어지면 성공이다",
    "speed_of_the_joints": "관절 여섯의 속도를 제곱해 더한 값. 보통 0~5",
    "size_of_the_action": "행동(여섯, -1~1)을 제곱해 더한 값. 0~6",
    "seconds_since_the_start": "에피소드를 시작한 뒤의 시간",
}


def compute_reward_observation(
    observations: numpy.ndarray, actions: numpy.ndarray, completed_steps: numpy.ndarray, box_limits: InnerLimitsOfTheBox
) -> RewardObservation:
    """관측과 명령(action)에서 보상 코드가 읽을 값을 계산한다. 첫 축이 환경이다."""
    if observations.shape[1] != NUMBER_OF_OBSERVED_VALUES:
        raise ValueError(f"관측의 값이 {NUMBER_OF_OBSERVED_VALUES}개가 아닙니다: {observations.shape}")
    forward_m, left_m, height_m = observations[:, BLOCK_POSITION_COLUMNS].T
    is_inside_along_x = (forward_m > box_limits.lowest_x) & (forward_m < box_limits.highest_x)
    is_inside_along_y = (left_m > box_limits.lowest_y) & (left_m < box_limits.highest_y)
    is_between_walls = is_inside_along_x & is_inside_along_y
    is_fixed_jaw_touching = observations[:, FIXED_JAW_CONTACT_COLUMN] > 0
    is_moving_jaw_touching = observations[:, MOVING_JAW_CONTACT_COLUMN] > 0
    is_below_rim = height_m < HEIGHT_OF_THE_RIM_OF_THE_BOX
    is_resting_in_box = is_between_walls & is_below_rim & ~is_fixed_jaw_touching & ~is_moving_jaw_touching
    jaw_angles_rad = observations[:, JOINT_POSITION_COLUMNS][:, INDEX_OF_THE_JAW]
    return RewardObservation(
        distance_from_the_hand_to_the_block=compute_vector_lengths(observations[:, HAND_TO_BLOCK_COLUMNS]),
        height_of_the_block_above_the_desk=numpy.maximum(height_m - HEIGHT_OF_THE_BLOCK_ON_THE_DESK, 0.0).astype(float),
        distance_from_the_block_to_above_the_box=compute_vector_lengths(observations[:, BLOCK_TO_ABOVE_BOX_COLUMNS]),
        how_open_the_jaws_are=numpy.clip(jaw_angles_rad / ANGLE_OF_AN_OPEN_JAW, 0.0, 1.0).astype(float),
        fixed_jaw_touches_the_block=is_fixed_jaw_touching.astype(float),
        moving_jaw_touches_the_block=is_moving_jaw_touching.astype(float),
        block_is_between_the_walls_of_the_box=is_between_walls.astype(float),
        block_rests_in_the_box=is_resting_in_box.astype(float),
        speed_of_the_joints=sum_squares(observations[:, JOINT_VELOCITY_COLUMNS]),
        size_of_the_action=sum_squares(numpy.clip(actions, -1.0, 1.0)),
        seconds_since_the_start=numpy.asarray(completed_steps, dtype=float) / CONTROL_STEPS_PER_SECOND,
    )


def compute_vector_lengths(vectors: numpy.ndarray) -> numpy.ndarray:
    return numpy.linalg.norm(vectors, axis=1).astype(float)


def sum_squares(values: numpy.ndarray) -> numpy.ndarray:
    return numpy.sum(numpy.square(values), axis=1).astype(float)


def is_numpy_import(node: ast.stmt) -> bool:
    """'import numpy as np'는 습관처럼 적는 경우가 많다. numpy는 이미 쓸 수 있으므로 이 줄만은 없는 것으로 본다."""
    if not isinstance(node, ast.Import):
        return False
    return all(name.name == "numpy" and name.asname in (None, *NUMPY_ALIASES) for name in node.names)


def find_only_function(tree: ast.Module) -> ast.FunctionDef:
    """코드에 함수가 하나만 있는지, 함수의 이름과 인자가 정해 둔 것과 같은지 확인한다."""
    tree.body = [node for node in tree.body if not is_numpy_import(node)]
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise RewardRejectedError(f"함수 {REWARD_FUNCTION_NAME}({REWARD_ARGUMENT_NAME}) 하나만 적으세요.")
    function = tree.body[0]
    arguments = function.args
    names = [argument.arg for argument in arguments.args]
    has_other_arguments = arguments.posonlyargs or arguments.kwonlyargs or arguments.vararg or arguments.kwarg
    if function.name != REWARD_FUNCTION_NAME or names != [REWARD_ARGUMENT_NAME] or has_other_arguments:
        raise RewardRejectedError(f"함수는 'def {REWARD_FUNCTION_NAME}({REWARD_ARGUMENT_NAME}):'이어야 합니다.")
    if function.decorator_list:
        raise RewardRejectedError("함수 위에 @로 시작하는 줄은 쓸 수 없습니다.")
    return function


def check_attribute(node: ast.Attribute) -> None:
    """점(.) 뒤의 이름은 seen의 값이거나, 허용한 numpy 함수여야 한다."""
    readable_field_names = [field.name for field in fields(RewardObservation)]
    owner = None
    if isinstance(node.value, ast.Name):
        owner = node.value.id
    if owner == REWARD_ARGUMENT_NAME and node.attr not in readable_field_names:
        raise RewardRejectedError(
            f"{node.lineno}번째 줄: seen.{node.attr}은 없습니다. 있는 것: {', '.join(readable_field_names)}"
        )
    if owner in NUMPY_ALIASES and node.attr not in ALLOWED_NUMPY_FUNCTIONS:
        raise RewardRejectedError(
            f"{node.lineno}번째 줄: numpy.{node.attr}은 쓸 수 없습니다. "
            f"쓸 수 있는 것: {', '.join(ALLOWED_NUMPY_FUNCTIONS)}"
        )
    if owner != REWARD_ARGUMENT_NAME and owner not in NUMPY_ALIASES:
        raise RewardRejectedError(f"{node.lineno}번째 줄: 점(.)은 seen과 numpy 뒤에만 쓸 수 있습니다.")


def check_call(node: ast.Call) -> None:
    is_numpy_function = isinstance(node.func, ast.Attribute)
    if not is_numpy_function:
        raise RewardRejectedError(f"{node.lineno}번째 줄: 부를 수 있는 것은 numpy의 함수뿐입니다(보기: numpy.exp).")


def check_every_node(function: ast.FunctionDef) -> None:
    """허용하지 않는 문법이 하나라도 있으면, 몇 번째 줄의 무엇인지 적어서 거부한다."""
    for node in ast.walk(function):
        if not isinstance(node, ALLOWED_SYNTAX_NODES):
            message = REJECTED_SYNTAX_MESSAGES.get(type(node), f"'{type(node).__name__}' 문법은 쓸 수 없습니다")
            raise RewardRejectedError(f"{getattr(node, 'lineno', '?')}번째 줄: {message}.")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise RewardRejectedError(f"{node.lineno}번째 줄: 밑줄로 시작하는 이름은 쓸 수 없습니다.")
        if isinstance(node, ast.Attribute):
            check_attribute(node)
        if isinstance(node, ast.Call):
            check_call(node)


def convert_integers_to_floats(tree: ast.Module) -> None:
    """정수를 실수로 바꾼다. 9**9**9처럼 끝나지 않는 큰 정수 계산이 되지 않게 하려는 것이다."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            node.value = float(node.value)


class CandidateReward:
    """검사를 통과한 보상. compute_terms는 항의 이름마다, 환경마다의 값을 돌려준다."""

    def __init__(self, code: str) -> None:
        if len(code) > MAX_CODE_LENGTH:
            raise RewardRejectedError(f"코드가 너무 깁니다({len(code)}자). {MAX_CODE_LENGTH}자 안으로 줄이세요.")
        self.code = code
        try:
            tree = ast.parse(code)
        except SyntaxError as error:
            raise RewardRejectedError(f"{error.lineno}번째 줄: 문법이 틀렸습니다({error.msg}).") from error
        check_every_node(find_only_function(tree))
        convert_integers_to_floats(tree)
        numpy_functions = SimpleNamespace(**{name: getattr(numpy, name) for name in ALLOWED_NUMPY_FUNCTIONS})
        namespace = {"__builtins__": {}, **dict.fromkeys(NUMPY_ALIASES, numpy_functions)}
        exec(compile(tree, "<reward>", "exec"), namespace)
        self.function = namespace[REWARD_FUNCTION_NAME]

    def compute_terms(self, reward_observation: RewardObservation) -> dict[str, numpy.ndarray]:
        environment_count = len(reward_observation.seconds_since_the_start)
        try:
            with numpy.errstate(all="ignore"):
                returned_terms = self.function(reward_observation)
        except Exception as error:
            raise RewardRejectedError(f"돌리다가 멈췄습니다: {type(error).__name__}: {error}") from error
        if not isinstance(returned_terms, dict) or not 1 <= len(returned_terms) <= MAX_TERM_COUNT:
            raise RewardRejectedError(f"항의 이름과 값을 짝지은 dict를 돌려줘야 합니다(1~{MAX_TERM_COUNT}개).")
        terms = {}
        for name, value in returned_terms.items():
            terms[str(name)] = validate_term_values(str(name), value, environment_count)
        return terms


def validate_term_values(name: str, value: object, environment_count: int) -> numpy.ndarray:
    """항 하나의 값을 환경마다 하나씩인 배열로 바꾼다. 모양이 다르거나 값이 너무 크면 거부한다."""
    try:
        values = numpy.broadcast_to(numpy.asarray(value, dtype=float), (environment_count,))
    except (TypeError, ValueError) as error:
        raise RewardRejectedError(f"항 '{name}'의 값이 환경마다 하나인 수가 아닙니다.") from error
    if not numpy.isfinite(values).all():
        raise RewardRejectedError(f"항 '{name}'에 무한대나 수가 아닌 값이 나왔습니다.")
    max_value = float(numpy.abs(values).max())
    if max_value > MAX_TERM_VALUE:
        raise RewardRejectedError(
            f"항 '{name}'의 값이 너무 큽니다({max_value:.0f}). {MAX_TERM_VALUE:.0f}을 넘지 않게 하세요."
        )
    return values


def load_reward(path: Path) -> CandidateReward:
    return CandidateReward(path.read_text(encoding="utf-8"))
