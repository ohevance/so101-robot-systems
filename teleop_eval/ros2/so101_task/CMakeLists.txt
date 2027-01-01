cmake_minimum_required(VERSION 3.25)
project(so101_task LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# 경고는 모두 오류로 본다(규칙 8-7). googletest까지 걸리지 않게 이 꾸러미의 코드에만 준다.
add_library(so101_warnings INTERFACE)
target_compile_options(
  so101_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast
                           -Wnon-virtual-dtor -Woverloaded-virtual -Wdouble-promotion -Wformat=2 -Werror)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(so101_interfaces REQUIRED)
find_package(std_srvs REQUIRED)

# 트리의 잎들. ROS를 모른다. 바깥에 부탁하는 것은 HelpersOfTheTask로 받는다.
add_library(leaves_of_the_tree STATIC source/leaves_of_the_tree.cpp)
target_include_directories(leaves_of_the_tree PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(
  leaves_of_the_tree
  PUBLIC behaviortree_cpp::behaviortree_cpp
  PRIVATE $<BUILD_INTERFACE:so101_warnings>)

add_executable(put_the_blocks_into_the_box source/helpers_through_ros.cpp source/put_the_blocks_into_the_box.cpp)
target_link_libraries(
  put_the_blocks_into_the_box
  PRIVATE leaves_of_the_tree
          so101_warnings
          ament_index_cpp::ament_index_cpp
          rclcpp::rclcpp
          rclcpp_action::rclcpp_action
          ${so101_interfaces_TARGETS}
          ${std_srvs_TARGETS})
install(TARGETS put_the_blocks_into_the_box DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY trees DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gmock REQUIRED)
  ament_add_gmock(tree_test tests/tree_test.cpp)
  target_link_libraries(tree_test leaves_of_the_tree so101_warnings)
  target_compile_definitions(
    tree_test PRIVATE PATH_OF_THE_TREE="${CMAKE_CURRENT_SOURCE_DIR}/trees/put_a_block_into_the_box.xml")
endif()

ament_package()
