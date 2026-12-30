add_executable(
  pass_pictures
  assignment_of_a_process.cpp
  clocks_of_this_computer.cpp
  pass_pictures.cpp
  passing_through_a_socket.cpp
  passing_through_the_ring.cpp
  ways_of_passing.cpp)
target_link_libraries(pass_pictures PRIVATE picture_ring picture_ring_warnings)
