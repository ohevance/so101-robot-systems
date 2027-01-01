cmake_minimum_required(VERSION 3.25)
project(so101_motor_bus VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# 검사기를 넣은 빌드. address-and-undefined(ASan과 UBSan) 또는 thread(TSan)를 준다.
set(MOTOR_BUS_SANITIZER "" CACHE STRING "address-and-undefined, thread, 또는 빈 값")
option(MOTOR_BUS_WITH_TESTS "테스트를 함께 빌드한다(googletest를 받는다)" OFF)

# 경고는 모두 오류로 본다(규칙 8-7).
add_library(motor_bus_warnings INTERFACE)
target_compile_options(
  motor_bus_warnings
  INTERFACE -Wall
            -Wextra
            -Wpedantic
            -Wshadow
            -Wconversion
            -Wsign-conversion
            -Wold-style-cast
            -Wnon-virtual-dtor
            -Woverloaded-virtual
            -Wnull-dereference
            -Wdouble-promotion
            -Wformat=2
            -Werror)

if(MOTOR_BUS_SANITIZER STREQUAL "address-and-undefined")
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
elseif(MOTOR_BUS_SANITIZER STREQUAL "thread")
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
elseif(NOT MOTOR_BUS_SANITIZER STREQUAL "")
  message(FATAL_ERROR "모르는 검사기: ${MOTOR_BUS_SANITIZER}")
endif()

find_package(Threads REQUIRED)

# 드라이버: 실제 팔과 시뮬레이션이 함께 쓴다.
add_library(
  motor_bus STATIC
  source/calibration_of_a_motor.cpp
  source/motor_bus.cpp
  source/packet.cpp
  source/packet_reader.cpp
  source/present_state.cpp
  source/serial_port.cpp)
target_include_directories(
  motor_bus PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(motor_bus PRIVATE $<BUILD_INTERFACE:motor_bus_warnings>)
set_target_properties(motor_bus PROPERTIES POSITION_INDEPENDENT_CODE ON)

# 가짜 모터: 시험과 시뮬레이션만 쓴다.
add_library(motor_bus_stand_in STATIC stand_in/source/pseudo_terminal.cpp stand_in/source/stand_in_bus.cpp
                                      stand_in/source/stand_in_motor.cpp)
target_include_directories(
  motor_bus_stand_in PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/stand_in/include>
                            $<INSTALL_INTERFACE:include>)
target_link_libraries(
  motor_bus_stand_in
  PUBLIC motor_bus Threads::Threads
  PRIVATE $<BUILD_INTERFACE:motor_bus_warnings>)
set_target_properties(motor_bus_stand_in PROPERTIES POSITION_INDEPENDENT_CODE ON)

# 다른 언어에서 부르는 공유 라이브러리(libmotor_bus_stand_in_c.so). C의 함수만 밖에 보인다.
add_library(motor_bus_stand_in_c SHARED stand_in/source/c_interface.cpp)
target_link_libraries(motor_bus_stand_in_c PRIVATE motor_bus_stand_in motor_bus_warnings)
target_link_options(motor_bus_stand_in_c PRIVATE -Wl,--exclude-libs,ALL)

# 한 번 읽는 데 걸리는 시간을 재는 프로그램. 실제 팔에서도 그대로 쓴다.
add_executable(time_the_reads measurements/time_the_reads.cpp)
target_link_libraries(time_the_reads PRIVATE motor_bus motor_bus_stand_in motor_bus_warnings)

if(MOTOR_BUS_WITH_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# 설치. ROS 2의 꾸러미가 find_package(so101_motor_bus)로 쓴다.
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
install(DIRECTORY include/ stand_in/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS motor_bus motor_bus_stand_in EXPORT so101_motor_bus_targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS motor_bus_stand_in_c LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS time_the_reads RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
set(folder_of_the_config ${CMAKE_INSTALL_LIBDIR}/cmake/so101_motor_bus)
install(EXPORT so101_motor_bus_targets NAMESPACE so101_motor_bus:: DESTINATION ${folder_of_the_config})
configure_package_config_file(so101_motor_bus-config.cmake.in so101_motor_bus-config.cmake
                              INSTALL_DESTINATION ${folder_of_the_config})
write_basic_package_version_file(so101_motor_bus-config-version.cmake COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/so101_motor_bus-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/so101_motor_bus-config-version.cmake DESTINATION ${folder_of_the_config})
install(FILES package.xml DESTINATION ${CMAKE_INSTALL_DATADIR}/so101_motor_bus)
