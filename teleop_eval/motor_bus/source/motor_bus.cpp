#include "motor_bus/motor_bus.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace motor_bus {

namespace {

using std::chrono::steady_clock;

constexpr int kTriesForOneAnswer = 3;
// 살아 있는지 묻거나 값을 쓴 데 대한 답에는 값이 없다.
constexpr Register kNothing = {0, 0};

const PlanOfTheBus& checked(const PlanOfTheBus& plan);
std::optional<ReceivedPacket> first_answer_of(std::uint8_t id, PacketReader& reader);
bool every_motor_answered(const PresentStates& states);

}  // namespace

MotorBus::MotorBus(const PlanOfTheBus& plan)
    : plan_(checked(plan)),
      port_(plan.path_of_the_port),
      question_about_the_present_states_(request_to_read_together(plan.ids_of_the_motors, kEveryPresentValue)) {
}

bool MotorBus::has_a_sign_of_life_from(std::uint8_t id) {
  return answer_of_one_motor(id, request_for_a_sign_of_life(id), kNothing).has_value();
}

std::optional<int> MotorBus::read_a_register(std::uint8_t id, const Register& which) {
  const std::optional<ReceivedPacket> answer = answer_of_one_motor(id, request_to_read(id, which), which);
  if (!answer.has_value()) {
    return std::nullopt;
  }
  return value_of_a_register(answer.value(), which);
}

bool MotorBus::write_a_register(const ValueForAMotor& written, const Register& which) {
  return answer_of_one_motor(written.id, request_to_write(written, which), kNothing).has_value();
}

OutcomeOfATransfer MotorBus::read_the_present_states(PresentStates& states) {
  std::fill(states.begin(), states.end(), std::nullopt);
  PacketReader reader(kEveryPresentValue.number_of_bytes);
  port_.throw_away_what_came_before();
  if (!port_.send(question_about_the_present_states_)) {
    count_a_request(OutcomeOfATransfer::kPortIsGone, reader);
    return OutcomeOfATransfer::kPortIsGone;
  }
  const steady_clock::time_point deadline = steady_clock::now() + plan_.longest_wait_for_the_answers;
  OutcomeOfATransfer outcome = OutcomeOfATransfer::kSomeMotorsDidNotAnswer;
  while (outcome == OutcomeOfATransfer::kSomeMotorsDidNotAnswer) {
    BytesFromThePort received = {};
    const OutcomeOfListening heard = port_.listen_until(deadline, received);
    if (heard == OutcomeOfListening::kTimeIsUp) {
      break;
    }
    if (heard == OutcomeOfListening::kPortIsGone) {
      outcome = OutcomeOfATransfer::kPortIsGone;
      break;
    }
    reader.take(received.bytes.data(), received.number_of_bytes);
    take_the_answers_that_came(reader, states);
    if (every_motor_answered(states)) {
      outcome = OutcomeOfATransfer::kDone;
    }
  }
  count_a_request(outcome, reader);
  return outcome;
}

OutcomeOfATransfer MotorBus::write_the_goal_positions(const std::vector<ValueForAMotor>& goals_in_ticks) {
  counts_.requests += 1;
  if (!port_.send(request_to_write_together(goals_in_ticks, kGoalPosition))) {
    counts_.requests_without_every_answer += 1;
    return OutcomeOfATransfer::kPortIsGone;
  }
  return OutcomeOfATransfer::kDone;
}

const CountsOfTheBus& MotorBus::counts() const {
  return counts_;
}

std::optional<ReceivedPacket> MotorBus::answer_of_one_motor(std::uint8_t id,
                                                            const Packet& request,
                                                            const Register& asked) {
  for (int i = 0; i < kTriesForOneAnswer; i += 1) {
    port_.throw_away_what_came_before();
    if (!port_.send(request)) {
      return std::nullopt;
    }
    const std::optional<ReceivedPacket> answer = listen_for_one_motor(id, asked);
    if (answer.has_value()) {
      return answer;
    }
  }
  return std::nullopt;
}

std::optional<ReceivedPacket> MotorBus::listen_for_one_motor(std::uint8_t id, const Register& asked) {
  PacketReader reader(asked.number_of_bytes);
  const steady_clock::time_point deadline = steady_clock::now() + plan_.longest_wait_for_the_answers;
  std::optional<ReceivedPacket> answer;
  BytesFromThePort received = {};
  while (!answer.has_value() && port_.listen_until(deadline, received) == OutcomeOfListening::kBytesCame) {
    reader.take(received.bytes.data(), received.number_of_bytes);
    answer = first_answer_of(id, reader);
  }
  OutcomeOfATransfer outcome = OutcomeOfATransfer::kDone;
  if (!answer.has_value()) {
    outcome = OutcomeOfATransfer::kSomeMotorsDidNotAnswer;
  }
  count_a_request(outcome, reader);
  return answer;
}

void MotorBus::take_the_answers_that_came(PacketReader& reader, PresentStates& states) {
  std::optional<ReceivedPacket> answer = reader.next_packet();
  while (answer.has_value()) {
    const auto place = std::find(plan_.ids_of_the_motors.begin(), plan_.ids_of_the_motors.end(), answer->id);
    if (place != plan_.ids_of_the_motors.end()) {
      const std::ptrdiff_t number_of_the_motor = std::distance(plan_.ids_of_the_motors.begin(), place);
      states.at(static_cast<std::size_t>(number_of_the_motor)) = present_state_from(answer.value());
    }
    answer = reader.next_packet();
  }
}

void MotorBus::count_a_request(OutcomeOfATransfer outcome, const PacketReader& reader) {
  counts_.requests += 1;
  counts_.bytes_thrown_away += reader.bytes_thrown_away();
  if (outcome != OutcomeOfATransfer::kDone) {
    counts_.requests_without_every_answer += 1;
  }
}

namespace {

const PlanOfTheBus& checked(const PlanOfTheBus& plan) {
  if (plan.ids_of_the_motors.empty()) {
    throw std::invalid_argument("모터의 번호가 하나도 없다");
  }
  std::vector<std::uint8_t> ids = plan.ids_of_the_motors;
  std::sort(ids.begin(), ids.end());
  const bool has_the_same_id_twice = std::adjacent_find(ids.begin(), ids.end()) != ids.end();
  if (has_the_same_id_twice || ids.back() > kHighestIdOfAMotor) {
    throw std::invalid_argument("모터의 번호가 겹치거나 쓸 수 없는 번호가 있다");
  }
  return plan;
}

std::optional<ReceivedPacket> first_answer_of(std::uint8_t id, PacketReader& reader) {
  std::optional<ReceivedPacket> answer = reader.next_packet();
  while (answer.has_value() && answer->id != id) {
    answer = reader.next_packet();
  }
  return answer;
}

bool every_motor_answered(const PresentStates& states) {
  return std::all_of(states.begin(), states.end(), [](const std::optional<PresentStateOfAMotor>& state) {
    return state.has_value();
  });
}

}  // namespace

}  // namespace motor_bus
