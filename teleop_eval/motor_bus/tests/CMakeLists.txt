include(FetchContent)
include(GoogleTest)

# 판과 내용의 해시를 고정한다. 내용이 다르면 받지 않는다.
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
  URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
  DOWNLOAD_EXTRACT_TIMESTAMP FALSE
  SYSTEM)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(
  motor_bus_tests
  calibration_of_a_motor_test.cpp
  motor_bus_test.cpp
  packet_reader_test.cpp
  packet_test.cpp
  recorded_on_the_real_motors.cpp
  stand_in_motor_test.cpp)
target_link_libraries(motor_bus_tests PRIVATE motor_bus motor_bus_stand_in motor_bus_warnings GTest::gmock_main)
# 테스트의 목록은 빌드할 때가 아니라 ctest를 부를 때 읽는다. TSan으로 빌드한 것은 setarch -R 아래에서만 돌 수 있다.
gtest_discover_tests(motor_bus_tests DISCOVERY_MODE PRE_TEST)
