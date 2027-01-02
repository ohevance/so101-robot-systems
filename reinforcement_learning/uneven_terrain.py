"""울퉁불퉁한 바닥을 만든다.

20cm 간격의 점마다 높이를 무작위로 정하고, 그 점들을 이어 만든 면(heightfield)으로 평평한 바닥을 대신한다.

정책은 이 바닥의 모양을 입력으로 받지 않는다. 발이 바닥에 닿은 뒤에 관절의 각도와 몸통의 기울기가 달라지는 것으로
알아낸다.
"""

import functools

import mujoco
import numpy

FLOOR_GEOM_NAME = "floor"
TERRAIN_ASSET_NAME = "uneven_terrain"
GRID_SPACING_M = 0.2
TERRAIN_HALF_SIZE_M = 30.0
# 로봇이 출발하는 위치는 바닥의 한가운데에서 이 거리(m) 안이다. 여기서 20초 동안 똑바로 걸어도 바닥 끝에 이르지 않는다.
MAX_SPAWN_OFFSET_M = 6.0
TERRAIN_BASE_THICKNESS_M = 0.5
TERRAIN_SEED = 2027
# 로봇을 출발 위치에 놓을 때 발이 놓이는 범위. 몸통 바로 아래에서 앞뒤와 좌우로 이 거리(m) 안이다.
FOOTPRINT_HALF_SIZE_M = 0.3
FOOTPRINT_SAMPLES_PER_SIDE = 7
# 바닥을 그릴 때의 색. 낮은 곳은 어둡고 높은 곳은 밝다.
LOWEST_POINT_COLOR, HIGHEST_POINT_COLOR = (36, 52, 78), (176, 200, 226)


@functools.cache
def make_normalized_height_grid() -> numpy.ndarray:
    """점마다의 높이를 0~1로 나타낸 격자. 0이 가장 낮고 1이 가장 높다. 시드가 정해져 있어 언제나 같은 바닥이 나온다."""
    grid_size = round(2.0 * TERRAIN_HALF_SIZE_M / GRID_SPACING_M) + 1
    return numpy.random.default_rng(TERRAIN_SEED).random((grid_size, grid_size))


def find_max_terrain_height(positions_xy: numpy.ndarray, terrain_heights_m: numpy.ndarray) -> numpy.ndarray:
    """positions_xy(한 줄이 x, y)의 위치마다, 거기에 놓은 로봇의 발이 닿을 범위 안에서 가장 높은 바닥의 높이(m).

    로봇을 이 높이에 맞춰 놓는다. 이보다 낮게 놓으면 발이 바닥에 박힌 채로 출발하고, 높게 놓으면 떨어지면서 출발한다.
    """
    offsets = numpy.linspace(-FOOTPRINT_HALF_SIZE_M, FOOTPRINT_HALF_SIZE_M, FOOTPRINT_SAMPLES_PER_SIDE)
    footprint_offsets = numpy.stack(numpy.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    grid_coordinates = (positions_xy[:, None, :] + footprint_offsets + TERRAIN_HALF_SIZE_M) / GRID_SPACING_M
    cell_indices = numpy.floor(grid_coordinates).astype(numpy.int64)
    fraction_x, fraction_y = numpy.moveaxis(grid_coordinates - cell_indices, -1, 0)
    column, row = numpy.moveaxis(cell_indices, -1, 0)
    height_grid = make_normalized_height_grid()
    near_edge = height_grid[row, column] * (1.0 - fraction_x) + height_grid[row, column + 1] * fraction_x
    far_edge = height_grid[row + 1, column] * (1.0 - fraction_x) + height_grid[row + 1, column + 1] * fraction_x
    interpolated = near_edge * (1.0 - fraction_y) + far_edge * fraction_y
    return (interpolated.max(axis=1) - 0.5) * terrain_heights_m


def make_height_texture(height_grid: numpy.ndarray) -> numpy.ndarray:
    """바닥에 입힐 그림(텍스처). 점 하나가 한 픽셀이고, 높을수록 밝다.

    그림의 첫 줄은 y가 큰 쪽에 놓이므로 위아래를 뒤집는다.
    """
    lowest_color, highest_color = numpy.array(LOWEST_POINT_COLOR), numpy.array(HIGHEST_POINT_COLOR)
    return (lowest_color + height_grid[::-1, :, None] * (highest_color - lowest_color)).astype(numpy.uint8)


def add_uneven_terrain(spec: mujoco.MjSpec, terrain_height_m: float) -> None:
    """평평한 바닥을 울퉁불퉁한 바닥으로 바꾼다.

    가장 낮은 곳과 가장 높은 곳의 높이 차이가 terrain_height_m(m)이 되고, 중간 높이가 0이 된다.
    """
    height_grid = make_normalized_height_grid()
    spec.add_hfield(
        name=TERRAIN_ASSET_NAME,
        size=[TERRAIN_HALF_SIZE_M, TERRAIN_HALF_SIZE_M, terrain_height_m, TERRAIN_BASE_THICKNESS_M],
        nrow=height_grid.shape[0],
        ncol=height_grid.shape[1],
        userdata=height_grid.flatten().tolist(),
    )
    spec.add_texture(
        name=TERRAIN_ASSET_NAME,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=height_grid.shape[1],
        height=height_grid.shape[0],
        nchannel=3,
        data=make_height_texture(height_grid).flatten().tolist(),
    )
    material = spec.add_material(name=TERRAIN_ASSET_NAME)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = TERRAIN_ASSET_NAME
    floor_geom = spec.geom(FLOOR_GEOM_NAME)
    floor_geom.material = TERRAIN_ASSET_NAME
    floor_geom.type = mujoco.mjtGeom.mjGEOM_HFIELD
    floor_geom.hfieldname = TERRAIN_ASSET_NAME
    floor_geom.pos = [0.0, 0.0, -0.5 * terrain_height_m]
