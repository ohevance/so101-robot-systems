cmake_minimum_required(VERSION 3.25)
project(so101_hardware LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# 경고는 모두 오류로 본다(규칙 8-7). googletest까지 걸리지 않게 이 꾸러미의 코드에만 준다.
add_library(so101_warnings INTERFACE)
target_compile_options(
  so101_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast
                           -Wnon-virtual-dtor -Woverloaded-virtual -Wdouble-promotion -Wformat=2 -Werror)

find_package(ament_cmake REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(so101_motor_bus REQUIRED)

add_library(so101_hardware SHARED source/plan_of_the_arm.cpp source/so101_arm.cpp)
target_include_directories(so101_hardware PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(
  so101_hardware
  PUBLIC hardware_interface::hardware_interface rclcpp::rclcpp rclcpp_lifecycle::rclcpp_lifecycle
         so101_motor_bus::motor_bus
  PRIVATE so101_warnings pluginlib::pluginlib)
pluginlib_export_plugin_description_file(hardware_interface plugins.xml)
install(TARGETS so101_hardware LIBRARY DESTINATION lib)

if(BUILD_TESTING)
  find_package(ament_cmake_gmock REQUIRED)
  ament_add_gmock(so101_hardware_test tests/description_for_the_tests.cpp tests/plan_of_the_arm_test.cpp
                  tests/so101_arm_test.cpp)
  target_link_libraries(so101_hardware_test so101_hardware so101_motor_bus::motor_bus_stand_in so101_warnings)
endif()

ament_package()
