cmake_minimum_required(VERSION 3.25)
project(so101_controllers LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# 경고는 모두 오류로 본다(규칙 8-7). googletest까지 걸리지 않게 이 꾸러미의 코드에만 준다.
add_library(so101_warnings INTERFACE)
target_compile_options(
  so101_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast
                           -Wnon-virtual-dtor -Woverloaded-virtual -Wdouble-promotion -Wformat=2 -Werror)

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(realtime_tools REQUIRED)
find_package(so101_interfaces REQUIRED)

# 판단만 하는 부분. ROS 없이 시험한다(규칙 2-1).
add_library(joint_target_gate STATIC source/joint_target_gate.cpp)
target_include_directories(joint_target_gate PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(joint_target_gate PRIVATE $<BUILD_INTERFACE:so101_warnings>)
set_target_properties(joint_target_gate PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(so101_controllers SHARED source/joint_target_controller.cpp)
target_link_libraries(
  so101_controllers
  PRIVATE joint_target_gate
          so101_warnings
          controller_interface::controller_interface
          hardware_interface::hardware_interface
          pluginlib::pluginlib
          rclcpp::rclcpp
          rclcpp_lifecycle::rclcpp_lifecycle
          realtime_tools::realtime_tools
          ${so101_interfaces_TARGETS})
pluginlib_export_plugin_description_file(controller_interface plugins.xml)
install(TARGETS so101_controllers LIBRARY DESTINATION lib)

if(BUILD_TESTING)
  find_package(ament_cmake_gmock REQUIRED)
  ament_add_gmock(joint_target_gate_test tests/joint_target_gate_test.cpp)
  target_link_libraries(joint_target_gate_test joint_target_gate so101_warnings)
endif()

ament_package()
