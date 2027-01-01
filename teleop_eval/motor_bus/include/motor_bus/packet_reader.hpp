#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "motor_bus/packet.hpp"

namespace motor_bus {

// 선에서 받은 온전한 패킷 하나. values는 앞에서 number_of_values개만 뜻이 있다.
struct ReceivedPacket {
  std::uint8_t id;
  // 모터가 보낸 답이면 켜진 경보, 모터에게 보낸 요청이면 명령이다.
  std::uint8_t alarms_or_instruction;
  std::array<std::uint8_t, kMostValuesOfAPacket> values;
  std::size_t number_of_values;
};

// 바이트가 도착하는 대로 받아, 온전한 패킷을 차례로 꺼낸다.
//
// 선에서 바이트가 깨지거나 앞의 패킷이 잘렸을 수 있다. 머리(FF FF)를 찾아 읽고, 길이나 검사합이 맞지 않으면 한 바이트만
// 버리고 다시 찾는다. 길이까지 깨졌을 수 있어, 그 길이만큼 통째로 버리면 뒤의 온전한 패킷도 잃는다.
class PacketReader {
 public:
  // 값이 이보다 많은 패킷은 깨진 것으로 본다. 답을 읽을 때는 물어본 바이트의 수를 준다.
  explicit PacketReader(std::size_t most_values_of_a_packet);

  // 담을 자리보다 많이 오면 넘친 바이트는 버린다.
  void take(const std::uint8_t* bytes, std::size_t number_of_bytes);

  std::optional<ReceivedPacket> next_packet();

  // 패킷에 들지 못하고 버린 바이트의 수.
  [[nodiscard]] std::size_t bytes_thrown_away() const;

 private:
  [[nodiscard]] std::size_t bytes_not_read_yet() const;
  [[nodiscard]] std::uint8_t byte_at(std::size_t steps_ahead) const;
  [[nodiscard]] bool starts_with_a_header() const;
  [[nodiscard]] bool has_a_possible_length() const;
  [[nodiscard]] bool has_the_right_checksum(std::size_t bytes_of_the_packet) const;
  [[nodiscard]] ReceivedPacket packet_here(std::size_t bytes_of_the_packet) const;
  void throw_one_byte_away();
  void move_the_rest_to_the_front();

  // 모터 열두 대가 15바이트씩 답해도 252바이트다. 넉넉히 둔다.
  static constexpr std::size_t kRoomForBytes = 1024;

  std::size_t most_values_of_a_packet_;
  std::array<std::uint8_t, kRoomForBytes> bytes_ = {};
  std::size_t end_of_the_bytes_ = 0;
  std::size_t place_ = 0;
  std::size_t bytes_thrown_away_ = 0;
};

}  // namespace motor_bus
