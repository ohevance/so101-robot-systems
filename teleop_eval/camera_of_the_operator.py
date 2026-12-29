"""조종하는 사람의 자리에서 책상을 내려다보는 카메라.

창(window_of_the_teleoperation.py)과 남긴 시도의 영상(look_at_the_recorded_attempts.py)이 같은 자리에서 보게 한다.
"""

import mujoco

# 방위각 0도가 팔의 바로 뒤에서 앞을 보는 방향이다. 위쪽 화살표를 누르면 손이 화면의 안쪽으로 간다.
# 바로 뒤에서 낮게 보면 블록이 팔에 가린다. 다섯 가지 자리에서 그려 견줘 보고,
# 오른쪽으로 30도 돌아가 선 자리에서 55도 내려다보는 것으로 정했다.
# 이 자리에서는 블록이 보이고, 화면의 방향이 키와 크게 어긋나지 않는다.
POINT_THE_OPERATOR_LOOKS_AT = (0.23, 0.04, 0.03)
DISTANCE_OF_THE_OPERATOR = 0.62
AZIMUTH_OF_THE_OPERATOR = 30.0
ELEVATION_OF_THE_OPERATOR = -55.0


def camera_of_the_operator(model: mujoco.MjModel) -> mujoco.MjvCamera:
    """조종하는 사람의 자리에서 보는 카메라를 만든다."""
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = POINT_THE_OPERATOR_LOOKS_AT
    camera.distance = DISTANCE_OF_THE_OPERATOR
    camera.azimuth = AZIMUTH_OF_THE_OPERATOR
    camera.elevation = ELEVATION_OF_THE_OPERATOR
    return camera
