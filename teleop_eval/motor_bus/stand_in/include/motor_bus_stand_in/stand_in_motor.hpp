#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "motor_bus/packet.hpp"
#include "motor_bus/packet_reader.hpp"
#include "motor_bus/present_state.hpp"
#include "motor_bus/register_table.hpp"

namespace motor_bus {

// 실제 모터 대신 쓰는 가짜 STS3215 한 대. 87바이트의 표를 갖고, 요청에 실제 모터와 같은 바이트로 답한다.
//
// 표의 처음 값은 실제 팔(팔로워)의 1번 모터에서 읽은 것이다. 표의 밖을 물었을 때의 답도 그 모터에서 본 대로다
// (results/2026-12-12/01_state_and_bus_reads.txt).
class StandInMotor {
 public:
  explicit StandInMotor(std::uint8_t id);

  [[nodiscard]] std::uint8_t id() const;
  [[nodiscard]] int value_of(const Register& which) const;
  void set_the_value_of(const Register& which, int value);
  void show(const PresentStateOfAMotor& state);

  // 표의 밖만 물으면 답하지 않는다. 표의 안팎에 걸치면 안쪽만 답한다. 0바이트를 물으면 값이 없는 답을 한다.
  [[nodiscard]] std::optional<Packet> answer_to_a_read(const Register& asked) const;
  [[nodiscard]] Packet answer_without_values() const;

  // 표의 밖에 쓰는 바이트는 버린다.
  void write(std::uint8_t address, const std::vector<std::uint8_t>& values);

 private:
  [[nodiscard]] SignatureOfAnAnswer signature() const;

  std::array<std::uint8_t, kBytesOfTheTable> table_;
};

// 선에 이어진 모터들이 요청 하나를 듣고 하는 일. 표를 고치고, 답을 차례대로 돌려준다.
std::vector<Packet> answers_of(std::vector<StandInMotor>& motors, const ReceivedPacket& request);

}  // namespace motor_bus
