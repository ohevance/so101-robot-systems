#include "waiting_for_a_change.hpp"

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <ctime>
#include <system_error>

namespace picture_ring {

namespace {

// futex는 4바이트 정수의 주소를 받는다. 원자 변수가 그 정수와 크기가 같고 숨은 잠금이 없어야 프로세스 사이에서 쓸 수
// 있다.
static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t));
static_assert(std::atomic<std::uint32_t>::is_always_lock_free);

long call_the_futex(std::atomic<std::uint32_t>& counter,
                    int operation,
                    std::uint32_t value,
                    const timespec* time_limit);
timespec in_seconds_and_nanoseconds(std::chrono::nanoseconds duration);
bool is_an_ordinary_end_of_a_sleep(int error);

}  // namespace

void wake_everyone_who_waits_on(std::atomic<std::uint32_t>& counter) {
  call_the_futex(counter, FUTEX_WAKE, INT_MAX, nullptr);
}

void sleep_while_it_stays(std::atomic<std::uint32_t>& counter,
                          std::uint32_t value_seen,
                          std::chrono::nanoseconds longest_sleep) {
  const timespec time_limit = in_seconds_and_nanoseconds(longest_sleep);
  const long outcome = call_the_futex(counter, FUTEX_WAIT, value_seen, &time_limit);
  if (outcome != 0 && !is_an_ordinary_end_of_a_sleep(errno)) {
    throw std::system_error(errno, std::generic_category(), "새 장면을 기다리지 못했다");
  }
}

namespace {

long call_the_futex(std::atomic<std::uint32_t>& counter,
                    int operation,
                    std::uint32_t value,
                    const timespec* time_limit) {
  // glibc에는 futex의 함수가 없어 시스템 콜의 번호로 부른다. syscall은 가변 인자를 받는 C 함수다.
  // FUTEX_PRIVATE_FLAG를 넣지 않는다. 그것은 한 프로세스 안에서만 쓰는 때의 것이다.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
  return syscall(SYS_futex, static_cast<void*>(&counter), operation, value, time_limit);
}

timespec in_seconds_and_nanoseconds(std::chrono::nanoseconds duration) {
  const std::chrono::seconds whole_seconds = std::chrono::duration_cast<std::chrono::seconds>(duration);
  const std::chrono::nanoseconds remainder = duration - whole_seconds;
  timespec time = {};
  time.tv_sec = static_cast<time_t>(whole_seconds.count());
  time.tv_nsec = static_cast<long>(remainder.count());
  return time;
}

bool is_an_ordinary_end_of_a_sleep(int error) {
  const bool had_changed_already = error == EAGAIN;
  const bool time_was_up = error == ETIMEDOUT;
  const bool got_a_signal = error == EINTR;
  return had_changed_already || time_was_up || got_a_signal;
}

}  // namespace

}  // namespace picture_ring
