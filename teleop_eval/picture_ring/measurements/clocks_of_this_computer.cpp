#include "clocks_of_this_computer.hpp"

#include <cerrno>
#include <ctime>
#include <system_error>

namespace picture_ring {

namespace {

std::chrono::nanoseconds read_the_clock(clockid_t clock);

}  // namespace

std::chrono::nanoseconds time_now() {
  return read_the_clock(CLOCK_MONOTONIC_RAW);
}

std::chrono::nanoseconds time_now_by_the_ordinary_clock() {
  return read_the_clock(CLOCK_MONOTONIC);
}

std::chrono::nanoseconds processor_time_used_by_this_process() {
  return read_the_clock(CLOCK_PROCESS_CPUTIME_ID);
}

void sleep_for_a_while(std::chrono::nanoseconds length) {
  if (length <= std::chrono::nanoseconds::zero()) {
    return;
  }
  const std::chrono::seconds whole_seconds = std::chrono::duration_cast<std::chrono::seconds>(length);
  timespec time_left = {};
  time_left.tv_sec = static_cast<time_t>(whole_seconds.count());
  time_left.tv_nsec = static_cast<long>((length - whole_seconds).count());
  while (nanosleep(&time_left, &time_left) != 0) {
    if (errno != EINTR) {
      throw std::system_error(errno, std::generic_category(), "잠들지 못했다");
    }
  }
}

namespace {

std::chrono::nanoseconds read_the_clock(clockid_t clock) {
  timespec time = {};
  if (clock_gettime(clock, &time) != 0) {
    throw std::system_error(errno, std::generic_category(), "시계를 읽지 못했다");
  }
  return std::chrono::seconds(time.tv_sec) + std::chrono::nanoseconds(time.tv_nsec);
}

}  // namespace

}  // namespace picture_ring
