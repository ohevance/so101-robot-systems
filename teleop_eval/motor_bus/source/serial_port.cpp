#include "motor_bus/serial_port.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <iterator>
#include <system_error>

namespace motor_bus {

namespace {

using std::chrono::nanoseconds;
using std::chrono::seconds;
using std::chrono::steady_clock;

constexpr int kNoDescriptor = -1;
constexpr speed_t kOneMegabitPerSecond = B1000000;

int opened(const std::string& path);
void close_after_a_failure(int descriptor, const std::string& what_failed);
void use_alone(int descriptor, const std::string& path);
void let_others_use_it(int descriptor);
void send_and_receive_bytes_as_they_are(int descriptor, const std::string& path);
struct timespec time_left_until(steady_clock::time_point deadline);

}  // namespace

SerialPort::SerialPort(const std::string& path) : descriptor_(opened(path)) {
  use_alone(descriptor_, path);
  send_and_receive_bytes_as_they_are(descriptor_, path);
}

SerialPort::~SerialPort() {
  let_others_use_it(descriptor_);
  close(descriptor_);
}

void SerialPort::throw_away_what_came_before() const {
  // 포트가 없어졌으면 실패한다. 그것은 바로 뒤에 보내거나 기다릴 때 드러나므로 여기서는 보지 않는다.
  static_cast<void>(tcflush(descriptor_, TCIFLUSH));
}

bool SerialPort::send(const Packet& packet) const {
  std::size_t number_sent = 0;
  while (number_sent < packet.size()) {
    const std::uint8_t* next = std::next(packet.data(), static_cast<std::ptrdiff_t>(number_sent));
    const ssize_t outcome = write(descriptor_, next, packet.size() - number_sent);
    if (outcome > 0) {
      number_sent += static_cast<std::size_t>(outcome);
      continue;
    }
    if (errno != EINTR) {
      return false;
    }
  }
  return true;
}

OutcomeOfListening SerialPort::listen_until(steady_clock::time_point deadline, BytesFromThePort& received) const {
  received.number_of_bytes = 0;
  while (true) {
    struct pollfd waited_for = {};
    waited_for.fd = descriptor_;
    waited_for.events = POLLIN;
    // poll은 1ms까지만 나눠 기다린다. 답 하나가 0.3ms라 나노초까지 되는 ppoll을 쓴다.
    const struct timespec longest_wait = time_left_until(deadline);
    const int number_ready = ppoll(&waited_for, 1, &longest_wait, nullptr);
    if (number_ready == 0) {
      return OutcomeOfListening::kTimeIsUp;
    }
    if (number_ready < 0 && errno == EINTR) {
      continue;
    }
    const ssize_t number_of_bytes = read(descriptor_, received.bytes.data(), received.bytes.size());
    if (number_of_bytes > 0) {
      received.number_of_bytes = static_cast<std::size_t>(number_of_bytes);
      return OutcomeOfListening::kBytesCame;
    }
    if (number_of_bytes < 0 && errno == EINTR) {
      continue;
    }
    return OutcomeOfListening::kPortIsGone;
  }
}

namespace {

int opened(const std::string& path) {
  constexpr int kHowToOpen = O_RDWR | O_NOCTTY | O_CLOEXEC;
  // open은 인자의 수가 달라지는 C 함수라 가변 인자로 부를 수밖에 없다.
  const int descriptor = open(path.c_str(), kHowToOpen);  // NOLINT(cppcoreguidelines-pro-type-vararg)
  if (descriptor == kNoDescriptor) {
    throw std::system_error(errno, std::generic_category(), "포트를 열지 못했다: " + path);
  }
  return descriptor;
}

void close_after_a_failure(int descriptor, const std::string& what_failed) {
  const int error = errno;
  let_others_use_it(descriptor);
  close(descriptor);
  throw std::system_error(error, std::generic_category(), what_failed);
}

void use_alone(int descriptor, const std::string& path) {
  // 위와 같은 까닭으로 가변 인자로 부른다.
  const int outcome = ioctl(descriptor, TIOCEXCL);  // NOLINT(cppcoreguidelines-pro-type-vararg)
  if (outcome != 0) {
    close_after_a_failure(descriptor, "포트를 혼자 쓰게 하지 못했다: " + path);
  }
}

void let_others_use_it(int descriptor) {
  // 혼자 쓰겠다는 표시는 닫아도 저절로 지워지지 않는다. 다른 프로그램이 같은 포트를 열어 두고 있으면 표시가 남아,
  // 다음에 열 때 막힌다(EBUSY). 케이블이 빠져 포트가 없어졌으면 지울 것도 없으므로 실패해도 그냥 둔다.
  static_cast<void>(ioctl(descriptor, TIOCNXCL));  // NOLINT(cppcoreguidelines-pro-type-vararg)
}

void send_and_receive_bytes_as_they_are(int descriptor, const std::string& path) {
  struct termios settings = {};
  if (tcgetattr(descriptor, &settings) != 0) {
    close_after_a_failure(descriptor, "직렬 포트가 아니다: " + path);
  }
  cfmakeraw(&settings);
  settings.c_cflag |= CLOCAL | CREAD;
  cfsetspeed(&settings, kOneMegabitPerSecond);
  if (tcsetattr(descriptor, TCSANOW, &settings) != 0) {
    close_after_a_failure(descriptor, "포트의 속도와 꼴을 정하지 못했다: " + path);
  }
}

struct timespec time_left_until(steady_clock::time_point deadline) {
  const nanoseconds time_left = std::max(nanoseconds(0), nanoseconds(deadline - steady_clock::now()));
  const seconds whole_seconds = std::chrono::duration_cast<seconds>(time_left);
  struct timespec result = {};
  result.tv_sec = whole_seconds.count();
  result.tv_nsec = (time_left - whole_seconds).count();
  return result;
}

}  // namespace

}  // namespace motor_bus
