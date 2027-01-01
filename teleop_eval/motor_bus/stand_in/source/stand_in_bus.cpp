#include "motor_bus_stand_in/stand_in_bus.hpp"

#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/eventfd.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <stdexcept>
#include <string>
#include <system_error>

namespace motor_bus {

namespace {

using std::chrono::microseconds;
using std::chrono::steady_clock;

constexpr int kNoDescriptor = -1;
constexpr int kWaitWithoutAnEnd = -1;
constexpr std::size_t kBytesReadAtOnce = 512;
constexpr std::uint8_t kBitThatIsFlipped = 0x10;
constexpr unsigned long kSlackOfTheTimerInNanoseconds = 1000;
// 제어하는 스레드(50)보다 앞선다. 모터는 제어기가 바쁘다고 늦게 답하지 않는다.
constexpr int kPriorityOfTheMotors = 60;

// 1Mbps에서 한 바이트는 시작 비트와 정지 비트를 더해 10비트다.
constexpr microseconds kTimeOfAByte = microseconds(10);
// 잰 시간에서 바이트가 지나가는 시간을 뺀 나머지. USB와 모터가 답을 준비하는 시간이다.
constexpr microseconds kTimeBeforeTheFirstAnswer = microseconds(165);
constexpr microseconds kTimeBetweenTwoAnswers = microseconds(32);

int descriptor_for_the_news();
void answer_before_the_rest_of_the_work();
Packet with_one_bit_flipped(const Packet& packet);
void send_all(const Packet& packet, int descriptor);

}  // namespace

StandInBus::StandInBus(const std::string& path_of_the_link, const std::vector<std::uint8_t>& ids)
    : path_of_the_link_(path_of_the_link),
      descriptor_of_the_news_(descriptor_for_the_news()),
      motors_(ids.begin(), ids.end()),
      terminal_(std::make_unique<PseudoTerminal>(path_of_the_link)),
      reader_(kMostValuesOfAPacket) {
  thread_ = std::thread([this]() {
    listen_and_answer();
  });
}

StandInBus::~StandInBus() {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    should_stop_ = true;
  }
  tell_the_thread_the_news();
  thread_.join();
  close(descriptor_of_the_news_);
}

void StandInBus::show(const std::vector<PresentStateOfAMotor>& states) {
  const std::lock_guard<std::mutex> lock(mutex_);
  for (std::size_t i = 0; i < motors_.size(); i += 1) {
    motors_.at(i).show(states.at(i));
  }
}

std::vector<OrderToAMotor> StandInBus::orders() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  std::vector<OrderToAMotor> orders;
  orders.reserve(motors_.size());
  for (const StandInMotor& motor : motors_) {
    OrderToAMotor order = {};
    order.goal_in_ticks = integer_from_a_sign_bit(motor.value_of(kGoalPosition), SignBit::kOfAPositionOrASpeed);
    order.holds_its_place = motor.value_of(kTorqueEnable) != 0;
    orders.push_back(order);
  }
  return orders;
}

void StandInBus::silence(std::uint8_t id) {
  const std::lock_guard<std::mutex> lock(mutex_);
  refuse_a_motor_that_is_not_here(id);
  silent_ids_.insert(id);
}

void StandInBus::let_it_answer_again(std::uint8_t id) {
  const std::lock_guard<std::mutex> lock(mutex_);
  refuse_a_motor_that_is_not_here(id);
  silent_ids_.erase(id);
}

void StandInBus::spoil_one_answer_in(std::uint32_t number_of_answers) {
  const std::lock_guard<std::mutex> lock(mutex_);
  answers_between_spoiled_ones_ = number_of_answers;
  answers_since_a_spoiled_one_ = 0;
}

void StandInBus::unplug() {
  set_the_plug(false);
}

void StandInBus::plug_in() {
  set_the_plug(true);
}

std::uint64_t StandInBus::number_of_requests() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return number_of_requests_;
}

void StandInBus::listen_and_answer() {
  answer_before_the_rest_of_the_work();
  while (true) {
    wait_for_bytes_or_news();
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (should_stop_) {
        return;
      }
    }
    follow_the_state_of_the_plug();
    answer_what_came();
  }
}

void StandInBus::wait_for_bytes_or_news() {
  constexpr std::size_t kNewsAndBytes = 2;
  std::array<struct pollfd, kNewsAndBytes> waited_for = {};
  waited_for.at(0).fd = descriptor_of_the_news_;
  waited_for.at(0).events = POLLIN;
  // 뺀 동안에는 듣지 않는다. poll은 음수인 자리를 건너뛴다.
  waited_for.at(1).fd = kNoDescriptor;
  if (terminal_ != nullptr) {
    waited_for.at(1).fd = terminal_->descriptor_of_the_motors();
  }
  waited_for.at(1).events = POLLIN;
  poll(waited_for.data(), waited_for.size(), kWaitWithoutAnEnd);
  if (waited_for.at(0).revents != 0) {
    eventfd_t number_of_news = 0;
    eventfd_read(descriptor_of_the_news_, &number_of_news);
  }
}

void StandInBus::follow_the_state_of_the_plug() {
  bool should_be_plugged_in = false;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    should_be_plugged_in = should_be_plugged_in_;
    if (should_be_plugged_in == is_plugged_in_) {
      return;
    }
  }
  if (should_be_plugged_in) {
    terminal_ = std::make_unique<PseudoTerminal>(path_of_the_link_);
    reader_ = PacketReader(kMostValuesOfAPacket);
  } else {
    terminal_.reset();
  }
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    is_plugged_in_ = should_be_plugged_in;
  }
  plug_has_changed_.notify_all();
}

void StandInBus::answer_what_came() {
  if (terminal_ == nullptr) {
    return;
  }
  struct pollfd looked_at = {};
  looked_at.fd = terminal_->descriptor_of_the_motors();
  looked_at.events = POLLIN;
  if (poll(&looked_at, 1, 0) <= 0) {
    return;
  }
  std::array<std::uint8_t, kBytesReadAtOnce> bytes = {};
  const ssize_t number_of_bytes = read(terminal_->descriptor_of_the_motors(), bytes.data(), bytes.size());
  if (number_of_bytes <= 0) {
    return;
  }
  reader_.take(bytes.data(), static_cast<std::size_t>(number_of_bytes));
  std::optional<ReceivedPacket> request = reader_.next_packet();
  while (request.has_value()) {
    answer_the_request(request.value());
    request = reader_.next_packet();
  }
}

void StandInBus::answer_the_request(const ReceivedPacket& request) {
  constexpr std::size_t kBytesBesideTheValues = 6;
  const std::size_t bytes_of_the_request = request.number_of_values + kBytesBesideTheValues;
  steady_clock::time_point time_of_the_answer =
      steady_clock::now() + (bytes_of_the_request * kTimeOfAByte) + kTimeBeforeTheFirstAnswer;
  for (const Packet& answer : answers_to_send(request)) {
    time_of_the_answer += answer.size() * kTimeOfAByte;
    std::this_thread::sleep_until(time_of_the_answer);
    send_all(answer, terminal_->descriptor_of_the_motors());
    time_of_the_answer += kTimeBetweenTwoAnswers;
  }
}

std::vector<Packet> StandInBus::answers_to_send(const ReceivedPacket& request) {
  const std::lock_guard<std::mutex> lock(mutex_);
  number_of_requests_ += 1;
  std::vector<Packet> answers_sent;
  for (const Packet& answer : answers_of(motors_, request)) {
    constexpr std::size_t kPlaceOfTheId = 2;
    if (silent_ids_.count(answer.as_a_vector().at(kPlaceOfTheId)) != 0) {
      continue;
    }
    answers_since_a_spoiled_one_ += 1;
    const bool is_the_one_to_spoil =
        answers_between_spoiled_ones_ != 0 && answers_since_a_spoiled_one_ >= answers_between_spoiled_ones_;
    if (is_the_one_to_spoil) {
      answers_since_a_spoiled_one_ = 0;
      answers_sent.push_back(with_one_bit_flipped(answer));
    } else {
      answers_sent.push_back(answer);
    }
  }
  return answers_sent;
}

void StandInBus::refuse_a_motor_that_is_not_here(std::uint8_t id) const {
  const bool is_here = std::any_of(motors_.begin(), motors_.end(), [id](const StandInMotor& motor) {
    return motor.id() == id;
  });
  if (!is_here) {
    throw std::invalid_argument("이 버스에 없는 모터의 번호다: " + std::to_string(id));
  }
}

void StandInBus::set_the_plug(bool is_plugged_in) {
  std::unique_lock<std::mutex> lock(mutex_);
  should_be_plugged_in_ = is_plugged_in;
  tell_the_thread_the_news();
  plug_has_changed_.wait(lock, [this, is_plugged_in]() {
    return is_plugged_in_ == is_plugged_in;
  });
}

void StandInBus::tell_the_thread_the_news() const {
  eventfd_write(descriptor_of_the_news_, 1);
}

namespace {

int descriptor_for_the_news() {
  const int descriptor = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (descriptor == kNoDescriptor) {
    throw std::system_error(errno, std::generic_category(), "스레드에 알릴 길을 만들지 못했다");
  }
  return descriptor;
}

// 실제 모터는 PC가 바빠도 제때 답한다. 그것을 흉내 내려고 답하는 스레드를 다른 일보다 먼저 돌게 한다.
void answer_before_the_rest_of_the_work() {
  // 리눅스는 잠든 스레드를 50µs까지 늦게 깨운다. 답 하나가 80µs라 그 여유를 줄인다.
  // prctl은 인자의 형이 명령에 따라 달라지는 C 함수라 가변 인자로 부를 수밖에 없다.
  prctl(PR_SET_TIMERSLACK, kSlackOfTheTimerInNanoseconds);  // NOLINT(cppcoreguidelines-pro-type-vararg)
  struct sched_param priority = {};
  priority.sched_priority = kPriorityOfTheMotors;
  // 권한이 없으면 실패한다. 그때는 보통 순위로 돌고, 바쁜 PC에서는 답이 몇 ms 늦을 수 있다.
  static_cast<void>(pthread_setschedparam(pthread_self(), SCHED_FIFO, &priority));
}

Packet with_one_bit_flipped(const Packet& packet) {
  const std::vector<std::uint8_t> bytes = packet.as_a_vector();
  // 끝에서 둘째 바이트다. 값이 있으면 값이 깨지고, 값이 없으면 경보가 깨진다. 검사합이 맞지 않게 된다.
  const std::size_t place_of_the_spoiled_byte = bytes.size() - 2;
  Packet spoiled;
  for (std::size_t i = 0; i < bytes.size(); i += 1) {
    std::uint8_t byte = bytes.at(i);
    if (i == place_of_the_spoiled_byte) {
      byte ^= kBitThatIsFlipped;
    }
    spoiled.append(byte);
  }
  return spoiled;
}

void send_all(const Packet& packet, int descriptor) {
  // 가짜 포트의 버퍼(4KB)는 답 하나보다 훨씬 크다. 드라이버가 읽지 않아 가득 차면 실제 선처럼 그냥 잃는다.
  const ssize_t number_sent = write(descriptor, packet.data(), packet.size());
  static_cast<void>(number_sent);
}

}  // namespace

}  // namespace motor_bus
