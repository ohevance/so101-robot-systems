cmake_minimum_required(VERSION 3.25)
project(picture_ring LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# 검사기를 넣은 빌드. address-and-undefined(ASan과 UBSan) 또는 thread(TSan)를 준다.
set(PICTURE_RING_SANITIZER "" CACHE STRING "address-and-undefined, thread, 또는 빈 값")
option(PICTURE_RING_WITH_TESTS "테스트를 함께 빌드한다(googletest를 받는다)" ON)

# 경고는 모두 오류로 본다(규칙 8-7).
add_library(picture_ring_warnings INTERFACE)
target_compile_options(
  picture_ring_warnings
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

if(PICTURE_RING_SANITIZER STREQUAL "address-and-undefined")
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
elseif(PICTURE_RING_SANITIZER STREQUAL "thread")
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
elseif(NOT PICTURE_RING_SANITIZER STREQUAL "")
  message(FATAL_ERROR "모르는 검사기: ${PICTURE_RING_SANITIZER}")
endif()

find_package(Threads REQUIRED)

add_library(
  picture_ring STATIC
  source/borrowing_a_slot.cpp
  source/layout_of_the_ring.cpp
  source/opening_a_ring.cpp
  source/picture_reader.cpp
  source/picture_shape.cpp
  source/picture_writer.cpp
  source/ring_of_a_reader.cpp
  source/ring_of_the_writer.cpp
  source/shared_memory.cpp
  source/side_of_a_reader.cpp
  source/side_of_the_writer.cpp
  source/waiting_for_a_change.cpp)
target_include_directories(picture_ring PUBLIC include PRIVATE source)
target_link_libraries(picture_ring PRIVATE picture_ring_warnings)
set_target_properties(picture_ring PROPERTIES POSITION_INDEPENDENT_CODE ON)

# 다른 언어에서 부르는 공유 라이브러리(libpicture_ring_c.so). C의 함수만 밖에 보인다.
add_library(picture_ring_c SHARED source/c_interface.cpp)
target_include_directories(picture_ring_c PUBLIC include)
target_link_libraries(picture_ring_c PRIVATE picture_ring picture_ring_warnings)
target_link_options(picture_ring_c PRIVATE -Wl,--exclude-libs,ALL)

add_subdirectory(measurements)

if(PICTURE_RING_WITH_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
