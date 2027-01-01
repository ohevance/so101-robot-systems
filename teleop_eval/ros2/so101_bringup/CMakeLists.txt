cmake_minimum_required(VERSION 3.25)
project(so101_bringup NONE)

find_package(ament_cmake REQUIRED)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(launch_testing_ament_cmake REQUIRED)
  # 모두 켜고 블록을 집어 보고 고장을 내 본다. 시간을 재는 시험이라 다른 시험과 함께 돌리지 않는다.
  add_launch_test(tests/arm_in_simulation_test.py TIMEOUT 900)
  set_tests_properties(tests_arm_in_simulation_test.py PROPERTIES RUN_SERIAL TRUE)
endif()

ament_package()
