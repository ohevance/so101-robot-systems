"""충돌 계산에 쓰는 메시(mesh)에서 볼록 껍질(convex hull)의 꼭짓점만 남겨 모델의 크기를 줄인다.

볼록 껍질은 메시의 점들을 모두 감싸는 가장 작은 볼록한 모양이다. MuJoCo는 메시끼리 부딪혔는지를 이 볼록 껍질로만
계산한다. 그래서 안쪽의 점과 면은 메모리만 차지한다.
추가 학습에서는 몸통의 무게와 바닥 종류마다 모델을 하나씩 만들기 때문에, 메모리의 대부분을 모델이 쓴다.
이렇게 줄이면 G1의 모델 하나가 55MB에서 4MB가 된다.
"""

import mujoco
import numpy

# 메시 하나의 볼록 껍질에 남기는 꼭짓점 수의 최댓값.
# 이렇게 줄여도 G1에서 원래 볼록 껍질과 가장 많이 달라지는 곳이 3mm다.
MAX_HULL_VERTICES = 200


def find_hull_vertices(model: mujoco.MjModel, mesh_id: int) -> numpy.ndarray:
    """그 번호의 메시에서 볼록 껍질에 속하는 꼭짓점들. 좌표는 메시 파일에 적힌 좌표계 그대로다(m)."""
    # mesh_graph에는 꼭짓점 수, 면 수, 꼭짓점마다의 첫 이웃 위치, 꼭짓점마다의 번호가 이 순서로 들어 있다.
    graph_start = model.mesh_graphadr[mesh_id]
    vertex_count = model.mesh_graph[graph_start]
    vertex_map_start = graph_start + 2 + vertex_count
    vertex_ids = model.mesh_vertadr[mesh_id] + model.mesh_graph[vertex_map_start : vertex_map_start + vertex_count]
    rotation = numpy.empty(9)
    mujoco.mju_quat2Mat(rotation, model.mesh_quat[mesh_id])
    return model.mesh_vert[vertex_ids] @ rotation.reshape(3, 3).T + model.mesh_pos[mesh_id]


def replace_meshes_with_convex_hulls(spec: mujoco.MjSpec) -> None:
    """모든 메시를 볼록 껍질의 꼭짓점만 가진 메시로 바꾼다. 모델을 컴파일하기 전에 부른다.

    메시의 이름과, 그 메시를 쓰는 모양(geom)의 위치는 바뀌지 않는다.
    """
    for mesh_spec in spec.meshes:
        mesh_spec.maxhullvert = MAX_HULL_VERTICES
    model = spec.compile()
    for mesh_id in range(model.nmesh):
        mesh_spec = spec.mesh(model.mesh(mesh_id).name)
        mesh_spec.uservert = find_hull_vertices(model, mesh_id).flatten().tolist()
        mesh_spec.file = ""
        # 크기 조절과 위치 이동은 꼭짓점 좌표에 이미 반영되어 있다. 그래서 여기서는 기본값으로 되돌린다.
        mesh_spec.scale, mesh_spec.refpos, mesh_spec.refquat = [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
