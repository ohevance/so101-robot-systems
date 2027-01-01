#include "motor_bus/packet.hpp"

#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>

namespace motor_bus {

namespace {

constexpr int kBitsOfAByte = 8;
constexpr int kLowestByte = 0xFF;
// 길이에는 명령(또는 경보)과 검사합의 두 바이트도 들어간다.
constexpr std::size_t kCountedBytesBesideTheParameters = 2;
constexpr std::size_t kPlaceOfTheId = 2;
constexpr std::uint8_t kTwoBytes = 2;
// 읽거나 쓸 자리를 말하는 두 바이트: 번지와 바이트의 수.
constexpr std::size_t kBytesThatNameThePlace = 2;

struct FrontOfAPacket {
  std::uint8_t id;
  std::uint8_t alarms_or_instruction;
};

int weight_of(SignBit sign);
Packet start_of_a_packet(const FrontOfAPacket& front, std::size_t number_of_parameters);
Packet start_of_a_request(std::uint8_t id, Instruction instruction, std::size_t number_of_parameters);
void append_the_value(int value, const Register& which, Packet& packet);
void finish_with_the_checksum(Packet& packet);

}  // namespace

void Packet::append(std::uint8_t byte) {
  bytes_.at(size_) = byte;
  size_ += 1;
}

const std::uint8_t* Packet::data() const {
  return bytes_.data();
}

std::size_t Packet::size() const {
  return size_;
}

std::vector<std::uint8_t> Packet::as_a_vector() const {
  const std::uint8_t* end = std::next(bytes_.data(), static_cast<std::ptrdiff_t>(size_));
  return std::vector<std::uint8_t>(bytes_.data(), end);
}

Packet request_for_a_sign_of_life(std::uint8_t id) {
  Packet packet = start_of_a_request(id, Instruction::kPing, 0);
  finish_with_the_checksum(packet);
  return packet;
}

Packet request_to_read(std::uint8_t id, const Register& which) {
  Packet packet = start_of_a_request(id, Instruction::kRead, kBytesThatNameThePlace);
  packet.append(which.address);
  packet.append(which.number_of_bytes);
  finish_with_the_checksum(packet);
  return packet;
}

Packet request_to_write(const ValueForAMotor& written, const Register& which) {
  Packet packet = start_of_a_request(written.id, Instruction::kWrite, 1U + which.number_of_bytes);
  packet.append(which.address);
  append_the_value(written.value, which, packet);
  finish_with_the_checksum(packet);
  return packet;
}

Packet request_to_read_together(const std::vector<std::uint8_t>& ids, const Register& which) {
  Packet packet = start_of_a_request(kEveryMotor, Instruction::kReadTogether, kBytesThatNameThePlace + ids.size());
  packet.append(which.address);
  packet.append(which.number_of_bytes);
  for (const std::uint8_t id : ids) {
    packet.append(id);
  }
  finish_with_the_checksum(packet);
  return packet;
}

Packet request_to_write_together(const std::vector<ValueForAMotor>& written, const Register& which) {
  const std::size_t bytes_for_a_motor = 1U + which.number_of_bytes;
  const std::size_t number_of_parameters = kBytesThatNameThePlace + (written.size() * bytes_for_a_motor);
  Packet packet = start_of_a_request(kEveryMotor, Instruction::kWriteTogether, number_of_parameters);
  packet.append(which.address);
  packet.append(which.number_of_bytes);
  for (const ValueForAMotor& one_motor : written) {
    packet.append(one_motor.id);
    append_the_value(one_motor.value, which, packet);
  }
  finish_with_the_checksum(packet);
  return packet;
}

Packet status_packet(const SignatureOfAnAnswer& signature, const std::vector<std::uint8_t>& values) {
  FrontOfAPacket front = {};
  front.id = signature.id;
  front.alarms_or_instruction = signature.alarms;
  Packet packet = start_of_a_packet(front, values.size());
  for (const std::uint8_t value : values) {
    packet.append(value);
  }
  finish_with_the_checksum(packet);
  return packet;
}

std::uint8_t checksum_of(const std::uint8_t* first, const std::uint8_t* end) {
  const int sum = std::accumulate(first, end, 0);
  return static_cast<std::uint8_t>(kLowestByte - (sum & kLowestByte));
}

int integer_from_a_sign_bit(int raw, SignBit sign) {
  const int magnitude = raw & (weight_of(sign) - 1);
  const bool is_negative = (raw & weight_of(sign)) != 0;
  if (is_negative) {
    return -magnitude;
  }
  return magnitude;
}

int with_a_sign_bit(int value, SignBit sign) {
  if (value < 0) {
    return -value | weight_of(sign);
  }
  return value;
}

namespace {

int weight_of(SignBit sign) {
  return 1 << static_cast<int>(sign);
}

Packet start_of_a_packet(const FrontOfAPacket& front, std::size_t number_of_parameters) {
  const std::size_t length = number_of_parameters + kCountedBytesBesideTheParameters;
  if (length > static_cast<std::size_t>(kLowestByte)) {
    throw std::length_error("패킷 하나에 담기지 않는다: 인자 " + std::to_string(number_of_parameters) + "바이트");
  }
  Packet packet;
  packet.append(kByteOfTheHeader);
  packet.append(kByteOfTheHeader);
  packet.append(front.id);
  packet.append(static_cast<std::uint8_t>(length));
  packet.append(front.alarms_or_instruction);
  return packet;
}

Packet start_of_a_request(std::uint8_t id, Instruction instruction, std::size_t number_of_parameters) {
  FrontOfAPacket front = {};
  front.id = id;
  front.alarms_or_instruction = static_cast<std::uint8_t>(instruction);
  return start_of_a_packet(front, number_of_parameters);
}

void append_the_value(int value, const Register& which, Packet& packet) {
  const int first_value_that_does_not_fit = 1 << (kBitsOfAByte * which.number_of_bytes);
  const bool fits = value >= 0 && value < first_value_that_does_not_fit;
  if (!fits) {
    throw std::out_of_range("번지 " + std::to_string(which.address) + "에 담기지 않는 값: " + std::to_string(value));
  }
  packet.append(static_cast<std::uint8_t>(value & kLowestByte));
  if (which.number_of_bytes == kTwoBytes) {
    packet.append(static_cast<std::uint8_t>((value >> kBitsOfAByte) & kLowestByte));
  }
}

void finish_with_the_checksum(Packet& packet) {
  const std::uint8_t* first = std::next(packet.data(), static_cast<std::ptrdiff_t>(kPlaceOfTheId));
  const std::uint8_t* end = std::next(packet.data(), static_cast<std::ptrdiff_t>(packet.size()));
  packet.append(checksum_of(first, end));
}

}  // namespace

}  // namespace motor_bus
