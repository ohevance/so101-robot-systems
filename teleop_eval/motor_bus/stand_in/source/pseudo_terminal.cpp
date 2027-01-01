#include "motor_bus_stand_in/pseudo_terminal.hpp"

#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdlib>
#include <system_error>

namespace motor_bus {

namespace {

constexpr int kNoDescriptor = -1;
constexpr std::size_t kLongestPath = 256;

[[noreturn]] void throw_the_error(int error, const std::string& what_failed);
int end_of_the_motors();
int end_of_the_driver(int descriptor_of_the_motors, const std::string& path_of_the_link);

}  // namespace

PseudoTerminal::PseudoTerminal(const std::string& path_of_the_link)
    : path_of_the_link_(path_of_the_link),
      descriptor_of_the_motors_(end_of_the_motors()),
      descriptor_of_the_driver_(end_of_the_driver(descriptor_of_the_motors_, path_of_the_link)) {
}

PseudoTerminal::~PseudoTerminal() {
  unlink(path_of_the_link_.c_str());
  close(descriptor_of_the_driver_);
  close(descriptor_of_the_motors_);
}

int PseudoTerminal::descriptor_of_the_motors() const {
  return descriptor_of_the_motors_;
}

namespace {

void throw_the_error(int error, const std::string& what_failed) {
  throw std::system_error(error, std::generic_category(), what_failed);
}

int end_of_the_motors() {
  const int descriptor = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
  if (descriptor == kNoDescriptor) {
    throw_the_error(errno, "가짜 포트를 만들지 못했다");
  }
  if (grantpt(descriptor) != 0 || unlockpt(descriptor) != 0) {
    const int error = errno;
    close(descriptor);
    throw_the_error(error, "가짜 포트를 쓸 수 있게 하지 못했다");
  }
  return descriptor;
}

int end_of_the_driver(int descriptor_of_the_motors, const std::string& path_of_the_link) {
  std::array<char, kLongestPath> path = {};
  int error = ptsname_r(descriptor_of_the_motors, path.data(), path.size());
  int descriptor = kNoDescriptor;
  if (error == 0) {
    // open은 인자의 수가 달라지는 C 함수라 가변 인자로 부를 수밖에 없다.
    descriptor = open(path.data(), O_RDWR | O_NOCTTY | O_CLOEXEC);  // NOLINT(cppcoreguidelines-pro-type-vararg)
  }
  struct termios settings = {};
  if (descriptor != kNoDescriptor && tcgetattr(descriptor, &settings) == 0) {
    // 보낸 바이트가 되돌아오거나(echo) 줄바꿈으로 바뀌지 않게 한다. 드라이버가 열기 전에도 그래야 한다.
    cfmakeraw(&settings);
    tcsetattr(descriptor, TCSANOW, &settings);
    unlink(path_of_the_link.c_str());
    if (symlink(path.data(), path_of_the_link.c_str()) == 0) {
      return descriptor;
    }
  }
  error = errno;
  close(descriptor);
  close(descriptor_of_the_motors);
  throw_the_error(error, "가짜 포트의 링크를 만들지 못했다: " + path_of_the_link);
}

}  // namespace

}  // namespace motor_bus
