#include "passing_through_a_socket.hpp"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <iterator>
#include <string>
#include <system_error>

#include "clocks_of_this_computer.hpp"

namespace picture_ring {

namespace {

constexpr int kNoDescriptor = -1;
constexpr int kTriesToConnect = 500;
constexpr std::chrono::milliseconds kPauseBetweenTries = std::chrono::milliseconds(10);

// 장면 하나의 앞에 붙여 보내는 것.
struct HeadOfAMessage {
  std::uint64_t sequence;
  std::int64_t nanoseconds_of_the_handover;
};

[[noreturn]] void throw_the_error_of_the_system(const std::string& what_failed);
OpenSocket wait_for_the_receiver_to_connect(const std::string& name);
OpenSocket connect_to_the_sender(const std::string& name);
OpenSocket new_socket();
sockaddr_un address_with_the_name(const std::string& name);
const sockaddr* as_the_system_takes_it(const sockaddr_un& address);

}  // namespace

OpenSocket::OpenSocket(int descriptor) : descriptor_(descriptor) {
}

OpenSocket::~OpenSocket() {
  if (descriptor_ != kNoDescriptor) {
    close(descriptor_);
  }
}

OpenSocket::OpenSocket(OpenSocket&& other) noexcept : descriptor_(other.descriptor_) {
  other.descriptor_ = kNoDescriptor;
}

int OpenSocket::descriptor() const {
  return descriptor_;
}

void OpenSocket::send_all(const void* bytes, std::size_t how_many) const {
  const auto* next_byte = static_cast<const std::uint8_t*>(bytes);
  std::size_t bytes_left = how_many;
  while (bytes_left > 0) {
    const ssize_t bytes_sent = send(descriptor_, next_byte, bytes_left, MSG_NOSIGNAL);
    if (bytes_sent < 0) {
      throw_the_error_of_the_system("소켓으로 보내지 못했다");
    }
    std::advance(next_byte, bytes_sent);
    bytes_left -= static_cast<std::size_t>(bytes_sent);
  }
}

bool OpenSocket::receive_all(void* bytes, std::size_t how_many) const {
  auto* next_byte = static_cast<std::uint8_t*>(bytes);
  std::size_t bytes_left = how_many;
  while (bytes_left > 0) {
    const ssize_t bytes_received = recv(descriptor_, next_byte, bytes_left, 0);
    if (bytes_received < 0) {
      throw_the_error_of_the_system("소켓에서 받지 못했다");
    }
    if (bytes_received == 0) {
      return false;
    }
    std::advance(next_byte, bytes_received);
    bytes_left -= static_cast<std::size_t>(bytes_received);
  }
  return true;
}

SenderThroughASocket::SenderThroughASocket(const Passage& passage)
    : socket_(wait_for_the_receiver_to_connect(passage.name)), own_pixels_(bytes_of_a_picture_in(passage)) {
}

std::uint8_t* SenderThroughASocket::place_for_the_next_picture() {
  return own_pixels_.data();
}

bool SenderThroughASocket::hand_over(std::chrono::nanoseconds time_of_the_handover) {
  sequence_ += 1;
  HeadOfAMessage head = {};
  head.sequence = sequence_;
  head.nanoseconds_of_the_handover = time_of_the_handover.count();
  socket_.send_all(&head, sizeof(head));
  socket_.send_all(own_pixels_.data(), own_pixels_.size());
  return true;
}

ReceiverThroughASocket::ReceiverThroughASocket(const Passage& passage)
    : socket_(connect_to_the_sender(passage.name)), own_pixels_(bytes_of_a_picture_in(passage)) {
}

std::optional<ReceivedPicture> ReceiverThroughASocket::wait_for_the_next_picture() {
  HeadOfAMessage head = {};
  const bool has_a_picture =
      socket_.receive_all(&head, sizeof(head)) && socket_.receive_all(own_pixels_.data(), own_pixels_.size());
  if (!has_a_picture) {
    return std::nullopt;
  }
  ReceivedPicture received = {};
  received.pixels = own_pixels_.data();
  received.sequence = head.sequence;
  received.time_of_the_handover = std::chrono::nanoseconds(head.nanoseconds_of_the_handover);
  return received;
}

void ReceiverThroughASocket::is_done_with_the_picture() {
}

namespace {

void throw_the_error_of_the_system(const std::string& what_failed) {
  throw std::system_error(errno, std::generic_category(), what_failed);
}

OpenSocket wait_for_the_receiver_to_connect(const std::string& name) {
  const OpenSocket listening = new_socket();
  const sockaddr_un address = address_with_the_name(name);
  if (bind(listening.descriptor(), as_the_system_takes_it(address), sizeof(address)) != 0) {
    throw_the_error_of_the_system("소켓에 이름을 붙이지 못했다");
  }
  if (listen(listening.descriptor(), 1) != 0) {
    throw_the_error_of_the_system("소켓에서 기다리지 못했다");
  }
  const int descriptor = accept4(listening.descriptor(), nullptr, nullptr, SOCK_CLOEXEC);
  if (descriptor == kNoDescriptor) {
    throw_the_error_of_the_system("받는 쪽과 이어지지 못했다");
  }
  return OpenSocket(descriptor);
}

OpenSocket connect_to_the_sender(const std::string& name) {
  OpenSocket connecting = new_socket();
  const sockaddr_un address = address_with_the_name(name);
  for (int i = 0; i < kTriesToConnect; ++i) {
    if (connect(connecting.descriptor(), as_the_system_takes_it(address), sizeof(address)) == 0) {
      return connecting;
    }
    sleep_for_a_while(kPauseBetweenTries);
  }
  throw_the_error_of_the_system("보내는 쪽과 이어지지 못했다");
}

OpenSocket new_socket() {
  const int descriptor = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (descriptor == kNoDescriptor) {
    throw_the_error_of_the_system("소켓을 만들지 못했다");
  }
  return OpenSocket(descriptor);
}

sockaddr_un address_with_the_name(const std::string& name) {
  // 첫 글자가 0인 이름은 파일을 만들지 않는다(리눅스의 abstract 소켓). 프로그램이 끝나면 저절로 없어진다.
  sockaddr_un address = {};
  address.sun_family = AF_UNIX;
  if (name.size() >= sizeof(address.sun_path)) {
    throw std::invalid_argument("소켓의 이름이 너무 길다: " + name);
  }
  std::copy(name.begin(), name.end(), std::next(std::begin(address.sun_path)));
  return address;
}

const sockaddr* as_the_system_takes_it(const sockaddr_un& address) {
  // 소켓의 함수들은 주소의 종류와 상관없이 sockaddr*로 받는다. 형을 바꾸는 곳은 여기뿐이다.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  return reinterpret_cast<const sockaddr*>(&address);
}

}  // namespace

}  // namespace picture_ring
