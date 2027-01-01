#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "motor_bus/packet.hpp"
#include "motor_bus/present_state.hpp"
#include "motor_bus/serial_port.hpp"

namespace motor_bus {

struct PlanOfTheBus {
  std::string path_of_the_port;
  std::vector<std::uint8_t> ids_of_the_motors;
  // 요청 하나에 대한 답을 이보다 오래 기다리지 않는다. 답 여섯 개가 모두 오는 데 2ms쯤 걸린다.
  std::chrono::microseconds longest_wait_for_the_answers;
};

enum class OutcomeOfATransfer : std::uint8_t {
  kDone,
  kSomeMotorsDidNotAnswer,
  kPortIsGone,
};

// 처음부터 센 수.
struct CountsOfTheBus {
  std::uint64_t requests;
  std::uint64_t requests_without_every_answer;
  // 답에 들지 못하고 버린 바이트. 선에서 깨진 것이 있으면 는다.
  std::uint64_t bytes_thrown_away;
};

// 모터의 순서는 PlanOfTheBus에 적은 번호의 순서와 같다. 답하지 않은 모터의 자리에는 값이 없다.
using PresentStates = std::vector<std::optional<PresentStateOfAMotor>>;

// 직렬 포트 하나에 이어진 모터들. 물어보고 답을 기다리는 쪽은 언제나 이쪽이다. 한 스레드에서만 쓴다.
class MotorBus {
 public:
  // 포트를 연다. 열지 못하면 std::system_error, 모터의 번호가 맞지 않으면 std::invalid_argument를 던진다.
  explicit MotorBus(const PlanOfTheBus& plan);

  // 준비할 때 쓰는 함수들. 답이 없으면 세 번까지 다시 묻는다.
  [[nodiscard]] bool has_a_sign_of_life_from(std::uint8_t id);
  [[nodiscard]] std::optional<int> read_a_register(std::uint8_t id, const Register& which);
  [[nodiscard]] bool write_a_register(const ValueForAMotor& written, const Register& which);

  // 제어 주기마다 부르는 두 함수. 메모리를 새로 잡지 않고, 정한 시간보다 오래 기다리지 않고, 다시 묻지 않는다.
  // states의 칸은 모터의 수만큼 있어야 한다.
  OutcomeOfATransfer read_the_present_states(PresentStates& states);
  OutcomeOfATransfer write_the_goal_positions(const std::vector<ValueForAMotor>& goals_in_ticks);

  [[nodiscard]] const CountsOfTheBus& counts() const;

 private:
  std::optional<ReceivedPacket> answer_of_one_motor(std::uint8_t id, const Packet& request, const Register& asked);
  std::optional<ReceivedPacket> listen_for_one_motor(std::uint8_t id, const Register& asked);
  void take_the_answers_that_came(PacketReader& reader, PresentStates& states);
  void count_a_request(OutcomeOfATransfer outcome, const PacketReader& reader);

  PlanOfTheBus plan_;
  SerialPort port_;
  // 주기마다 같은 것을 물으므로 한 번 만들어 둔다.
  Packet question_about_the_present_states_;
  CountsOfTheBus counts_ = {};
};

}  // namespace motor_bus
