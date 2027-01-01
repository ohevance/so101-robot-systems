cmake_minimum_required(VERSION 3.25)
project(so101_supervisor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# 경고는 모두 오류로 본다(규칙 8-7). googletest까지 걸리지 않게 이 꾸러미의 코드에만 준다.
add_library(so101_warnings INTERFACE)
target_compile_options(
  so101_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast
                           -Wnon-virtual-dtor -Woverloaded-virtual -Wdouble-promotion -Wformat=2 -Werror)

find_package(ament_cmake REQUIRED)
find_package(control_msgs REQUIRED)
find_package(controller_manager_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(so101_interfaces REQUIRED)
find_package(std_srvs REQUIRED)

# 판단만 하는 부분. ROS 없이 시험한다(규칙 2-1).
add_library(judgment_of_the_supervisor STATIC source/health_of_the_parts.cpp source/plan_of_the_recovery.cpp
                                              source/state_machine.cpp)
target_include_directories(judgment_of_the_supervisor PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(judgment_of_the_supervisor PRIVATE $<BUILD_INTERFACE:so101_warnings>)

add_executable(supervisor_of_the_arm source/eyes_on_the_parts.cpp source/hands_on_the_parts.cpp
                                     source/supervisor_of_the_arm.cpp)
target_link_libraries(
  supervisor_of_the_arm
  PRIVATE judgment_of_the_supervisor
          so101_warnings
          rclcpp::rclcpp
          ${control_msgs_TARGETS}
          ${controller_manager_msgs_TARGETS}
          ${diagnostic_msgs_TARGETS}
          ${lifecycle_msgs_TARGETS}
          ${sensor_msgs_TARGETS}
          ${so101_interfaces_TARGETS}
          ${std_srvs_TARGETS})
install(TARGETS supervisor_of_the_arm DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gmock REQUIRED)
  ament_add_gmock(judgment_of_the_supervisor_test tests/health_of_the_parts_test.cpp tests/plan_of_the_recovery_test.cpp
                  tests/state_machine_test.cpp)
  target_link_libraries(judgment_of_the_supervisor_test judgment_of_the_supervisor so101_warnings)
endif()

ament_package()
