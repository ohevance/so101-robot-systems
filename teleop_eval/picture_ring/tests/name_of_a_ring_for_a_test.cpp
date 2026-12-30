#include "name_of_a_ring_for_a_test.hpp"

#include <unistd.h>

#include <atomic>

namespace picture_ring {

std::string name_of_a_ring_for_a_test() {
  static std::atomic<int> how_many_were_given = 0;
  how_many_were_given += 1;
  return "/picture_ring_test_" + std::to_string(getpid()) + "_" + std::to_string(how_many_were_given.load());
}

}  // namespace picture_ring
