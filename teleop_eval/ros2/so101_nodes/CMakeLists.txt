cmake_minimum_required(VERSION 3.25)
project(so101_nodes LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(so101_motor_bus REQUIRED)

install(
  PROGRAMS nodes/break_something_now_and_then.py
           nodes/check_the_recording.py
           nodes/find_the_delays_of_the_cameras.py
           nodes/go_through_every_state.py
           nodes/inference_of_the_policy.py
           nodes/keep_the_node_alive.py
           nodes/mover_of_the_arm.py
           nodes/replay_the_decisions.py
           nodes/run_the_trials.py
           nodes/simulation_of_the_arm.py
           nodes/take_a_part_out.py
           nodes/take_the_motion_out.py
           nodes/take_the_task_out.py
           nodes/time_the_publishing.py
           nodes/time_the_stops.py
           nodes/try_the_faults.py
  DESTINATION lib/${PROJECT_NAME})
# 노드들이 함께 쓰는 모듈.
install(FILES nodes/node_that_asks_others.py nodes/ways_to_break_the_arm.py DESTINATION lib/${PROJECT_NAME})

# install/setup.bash를 적용하면 노드가 쓰는 모듈과 라이브러리의 자리도 함께 정해진다.
cmake_path(SET repository NORMALIZE "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
find_library(library_of_the_stand_in motor_bus_stand_in_c REQUIRED PATHS "${so101_motor_bus_DIR}/../.."
             NO_DEFAULT_PATH)
cmake_path(GET library_of_the_stand_in PARENT_PATH folder_of_the_stand_in)
cmake_path(NORMAL_PATH folder_of_the_stand_in)
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/environment/modules_of_the_repository.sh.in"
                        "${CMAKE_CURRENT_SOURCE_DIR}/environment/modules_of_the_repository.dsv.in")

ament_package()
