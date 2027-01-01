cmake_minimum_required(VERSION 3.25)
project(so101_description NONE)

find_package(ament_cmake REQUIRED)
install(DIRECTORY config urdf DESTINATION share/${PROJECT_NAME})
ament_package()
