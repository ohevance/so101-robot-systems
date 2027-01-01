#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

#include "motor_bus/packet.hpp"

namespace motor_bus {

enum class OutcomeOfListening : std::uint8_t {
  kBytesCame,
  kTimeIsUp,
  // 케이블이 빠졌거나 장치가 없어졌다. 다시 쓰려면 새로 열어야 한다.
  kPortIsGone,
};

// 한 번에 받은 바이트. 앞에서 number_of_bytes개만 뜻이 있다.
struct BytesFromThePort {
  std::array<std::uint8_t, kMostBytesOfAPacket> bytes;
  std::size_t number_of_bytes;
};

// 모터 버스에 이어진 직렬 포트 하나. 1Mbps, 데이터 8비트, 패리티 없음, 정지 1비트로 연다. 여는 동안 다른 프로세스는 이
// 포트를 열지 못한다. 두 프로세스가 한 선에 함께 말하면 서로의 답을 깨뜨리기 때문이다.
class SerialPort {
 public:
  // 열지 못하면 std::system_error를 던진다.
  explicit SerialPort(const std::string& path);
  ~SerialPort();

  SerialPort(const SerialPort&) = delete;
  SerialPort& operator=(const SerialPort&) = delete;
  SerialPort(SerialPort&&) = delete;
  SerialPort& operator=(SerialPort&&) = delete;

  // 이미 도착했지만 읽지 않은 바이트를 버린다. 늦게 온 앞의 답을 이번 답으로 잘못 읽지 않으려는 것이다.
  void throw_away_what_came_before() const;

  // 보낸다. 포트가 없어졌으면 거짓이다.
  [[nodiscard]] bool send(const Packet& packet) const;

  // 바이트가 오거나 정한 시각이 될 때까지 잠들어 기다린다.
  [[nodiscard]] OutcomeOfListening listen_until(std::chrono::steady_clock::time_point deadline,
                                                BytesFromThePort& received) const;

 private:
  int descriptor_;
};

}  // namespace motor_bus
