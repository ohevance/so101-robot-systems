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
  picture_ring_tests
  borrowing_a_slot_test.cpp
  choosing_a_picture_test.cpp
  layout_of_the_ring_test.cpp
  many_threads_on_one_ring_test.cpp
  name_of_a_ring_for_a_test.cpp
  opening_a_ring_test.cpp
  picture_shape_test.cpp
  processes_that_die_test.cpp
  ring_in_ordinary_memory.cpp
  side_of_a_reader_test.cpp
  side_of_the_writer_test.cpp
  waiting_for_a_picture_test.cpp
  writer_and_reader_test.cpp)
# 테스트는 안쪽의 헤더도 본다. 판단 함수를 공유 메모리 없이 시험하기 위해서다(규칙 2-1).
target_include_directories(picture_ring_tests PRIVATE ${PROJECT_SOURCE_DIR}/source)
target_link_libraries(picture_ring_tests PRIVATE picture_ring picture_ring_warnings GTest::gmock_main)
# 테스트의 목록은 빌드할 때가 아니라 ctest를 부를 때 읽는다. TSan으로 빌드한 것은 setarch -R 아래에서만 돌 수 있다.
gtest_discover_tests(picture_ring_tests DISCOVERY_MODE PRE_TEST)
