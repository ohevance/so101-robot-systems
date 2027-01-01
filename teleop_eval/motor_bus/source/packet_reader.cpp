#include "motor_bus/packet_reader.hpp"

#include <algorithm>
#include <iterator>

namespace motor_bus {

namespace {

constexpr std::size_t kPlaceOfTheId = 2;
constexpr std::size_t kPlaceOfTheLength = 3;
constexpr std::size_t kPlaceOfTheAlarmsOrInstruction = 4;
constexpr std::size_t kPlaceOfTheValues = 5;
constexpr std::size_t kBytesBeforeTheCountedOnes = 4;
// 경보(또는 명령)와 검사합. 값이 하나도 없는 패킷의 길이다.
constexpr std::size_t kSmallestLength = 2;

}  // namespace

PacketReader::PacketReader(std::size_t most_values_of_a_packet)
    : most_values_of_a_packet_(std::min(most_values_of_a_packet, kMostValuesOfAPacket)) {
}

void PacketReader::take(const std::uint8_t* bytes, std::size_t number_of_bytes) {
  move_the_rest_to_the_front();
  const std::size_t room = bytes_.size() - end_of_the_bytes_;
  const std::size_t number_taken = std::min(room, number_of_bytes);
  std::copy_n(bytes, number_taken, std::next(bytes_.begin(), static_cast<std::ptrdiff_t>(end_of_the_bytes_)));
  end_of_the_bytes_ += number_taken;
  bytes_thrown_away_ += number_of_bytes - number_taken;
}

std::optional<ReceivedPacket> PacketReader::next_packet() {
  while (bytes_not_read_yet() > kPlaceOfTheLength) {
    if (!starts_with_a_header() || !has_a_possible_length()) {
      throw_one_byte_away();
      continue;
    }
    const std::size_t bytes_of_the_packet = kBytesBeforeTheCountedOnes + byte_at(kPlaceOfTheLength);
    if (bytes_not_read_yet() < bytes_of_the_packet) {
      return std::nullopt;
    }
    if (!has_the_right_checksum(bytes_of_the_packet)) {
      throw_one_byte_away();
      continue;
    }
    const ReceivedPacket packet = packet_here(bytes_of_the_packet);
    place_ += bytes_of_the_packet;
    return packet;
  }
  return std::nullopt;
}

std::size_t PacketReader::bytes_thrown_away() const {
  return bytes_thrown_away_;
}

std::size_t PacketReader::bytes_not_read_yet() const {
  return end_of_the_bytes_ - place_;
}

std::uint8_t PacketReader::byte_at(std::size_t steps_ahead) const {
  return bytes_.at(place_ + steps_ahead);
}

bool PacketReader::starts_with_a_header() const {
  const bool both_bytes_are_right = byte_at(0) == kByteOfTheHeader && byte_at(1) == kByteOfTheHeader;
  // FF FF FF 01 …처럼 앞에 FF가 하나 더 붙어 있으면 다음 바이트부터가 진짜 머리다. FF는 번호가 될 수 없다.
  const bool is_followed_by_an_id = byte_at(kPlaceOfTheId) != kByteOfTheHeader;
  return both_bytes_are_right && is_followed_by_an_id;
}

bool PacketReader::has_a_possible_length() const {
  const std::size_t length = byte_at(kPlaceOfTheLength);
  return length >= kSmallestLength && length <= kSmallestLength + most_values_of_a_packet_;
}

bool PacketReader::has_the_right_checksum(std::size_t bytes_of_the_packet) const {
  const std::uint8_t* start = std::next(bytes_.data(), static_cast<std::ptrdiff_t>(place_));
  const std::uint8_t* first_counted = std::next(start, kPlaceOfTheId);
  const std::uint8_t* checksum = std::next(start, static_cast<std::ptrdiff_t>(bytes_of_the_packet) - 1);
  return checksum_of(first_counted, checksum) == *checksum;
}

ReceivedPacket PacketReader::packet_here(std::size_t bytes_of_the_packet) const {
  ReceivedPacket packet = {};
  packet.id = byte_at(kPlaceOfTheId);
  packet.alarms_or_instruction = byte_at(kPlaceOfTheAlarmsOrInstruction);
  packet.number_of_values = bytes_of_the_packet - kPlaceOfTheValues - 1;
  for (std::size_t i = 0; i < packet.number_of_values; i += 1) {
    packet.values.at(i) = byte_at(kPlaceOfTheValues + i);
  }
  return packet;
}

void PacketReader::throw_one_byte_away() {
  place_ += 1;
  bytes_thrown_away_ += 1;
}

void PacketReader::move_the_rest_to_the_front() {
  const std::uint8_t* first = std::next(bytes_.data(), static_cast<std::ptrdiff_t>(place_));
  std::copy_n(first, bytes_not_read_yet(), bytes_.data());
  end_of_the_bytes_ -= place_;
  place_ = 0;
}

}  // namespace motor_bus
