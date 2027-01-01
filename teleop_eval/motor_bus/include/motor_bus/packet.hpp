#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "motor_bus/register_table.hpp"

// 모터 버스 위를 오가는 바이트의 묶음(패킷)을 만든다.
//
//   보내는 것(요청)   FF FF  번호  길이  명령  인자들  검사합
//   받는 것(답)       FF FF  번호  길이  경보  값들    검사합
//
// 길이는 그 뒤에 오는 바이트의 수다. 검사합은 번호부터 끝까지 더한 값의 낮은 바이트를 뒤집은 것이다.
namespace motor_bus {

inline constexpr std::uint8_t kByteOfTheHeader = 0xFF;
// 이 번호로 보낸 요청은 모든 모터가 듣는다.
inline constexpr std::uint8_t kEveryMotor = 0xFE;
inline constexpr std::uint8_t kHighestIdOfAMotor = 0xFD;
// 머리 2, 번호, 길이에 '길이'가 셀 수 있는 가장 많은 바이트를 더한 것이다.
inline constexpr std::size_t kMostBytesOfAPacket = 4 + 255;
// '길이'가 세는 바이트에서 명령(또는 경보)과 검사합을 뺀 것이다.
inline constexpr std::size_t kMostValuesOfAPacket = 255 - 2;

enum class Instruction : std::uint8_t {
  kPing = 0x01,
  kRead = 0x02,
  kWrite = 0x03,
  kReadTogether = 0x82,
  kWriteTogether = 0x83,
};

// 크기가 정해진 자리에 담은 패킷 하나. 제어 주기마다 만들므로 메모리를 새로 잡지 않는다(규칙 5-4).
class Packet {
 public:
  void append(std::uint8_t byte);

  [[nodiscard]] const std::uint8_t* data() const;
  [[nodiscard]] std::size_t size() const;
  [[nodiscard]] std::vector<std::uint8_t> as_a_vector() const;

 private:
  std::array<std::uint8_t, kMostBytesOfAPacket> bytes_ = {};
  std::size_t size_ = 0;
};

// 모터 하나와, 그 모터의 한 자리에 쓸 값.
struct ValueForAMotor {
  std::uint8_t id;
  int value;
};

Packet request_for_a_sign_of_life(std::uint8_t id);
Packet request_to_read(std::uint8_t id, const Register& which);
Packet request_to_write(const ValueForAMotor& written, const Register& which);

// 요청 하나로 모터 여럿의 같은 자리를 읽는다. 모터는 적힌 차례대로 저마다 답을 보낸다.
Packet request_to_read_together(const std::vector<std::uint8_t>& ids, const Register& which);

// 요청 하나로 모터 여럿의 같은 자리에 저마다 다른 값을 쓴다. 모터는 답하지 않는다.
Packet request_to_write_together(const std::vector<ValueForAMotor>& written, const Register& which);

// 답하는 모터와, 그 모터의 켜진 경보.
struct SignatureOfAnAnswer {
  std::uint8_t id;
  std::uint8_t alarms;
};

// 모터가 보내는 답. 시험과 시뮬레이션의 가짜 모터가 쓴다.
Packet status_packet(const SignatureOfAnAnswer& signature, const std::vector<std::uint8_t>& values);

// 검사합을 뺀 부분(번호부터 마지막 인자까지)의 검사합.
std::uint8_t checksum_of(const std::uint8_t* first, const std::uint8_t* end);

// 부호가 비트 하나인 값을 정수로 읽고, 정수를 그 꼴로 쓴다.
int integer_from_a_sign_bit(int raw, SignBit sign);
int with_a_sign_bit(int value, SignBit sign);

}  // namespace motor_bus
