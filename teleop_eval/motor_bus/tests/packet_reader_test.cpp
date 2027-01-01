#include "motor_bus/packet_reader.hpp"

#include <gtest/gtest.h>

#include <iterator>
#include <vector>

#include "motor_bus/present_state.hpp"
#include "recorded_on_the_real_motors.hpp"

namespace motor_bus {
namespace {

using recorded::bytes_from;

std::vector<ReceivedPacket> every_packet_in(PacketReader& reader) {
  std::vector<ReceivedPacket> packets;
  std::optional<ReceivedPacket> packet = reader.next_packet();
  while (packet.has_value()) {
    packets.push_back(packet.value());
    packet = reader.next_packet();
  }
  return packets;
}

std::vector<int> positions_in(const std::vector<ReceivedPacket>& packets) {
  std::vector<int> positions;
  positions.reserve(packets.size());
  for (const ReceivedPacket& packet : packets) {
    positions.push_back(value_of_a_register(packet, kPresentPosition).value());
  }
  return positions;
}

TEST(PacketReaderTest, ReadsTheAnswersOfTheSixRealMotors) {
  const std::vector<std::uint8_t> received = recorded::question_about_every_position().received;
  PacketReader reader(2);
  reader.take(received.data(), received.size());

  const std::vector<ReceivedPacket> packets = every_packet_in(reader);

  EXPECT_EQ(positions_in(packets), recorded::positions_of_the_six_motors());
  EXPECT_EQ(packets.back().id, 6);
  EXPECT_EQ(reader.bytes_thrown_away(), 0U);
}

// 직렬 포트는 답을 아무 데서나 잘라 준다. 자르는 자리를 모두 해 본다.
TEST(PacketReaderTest, ReadsTheSameWhereverTheBytesAreCut) {
  const std::vector<std::uint8_t> received = recorded::question_about_every_position().received;
  for (std::size_t cut = 0; cut <= received.size(); cut += 1) {
    PacketReader reader(2);
    const std::uint8_t* second_part = std::next(received.data(), static_cast<std::ptrdiff_t>(cut));
    reader.take(received.data(), cut);
    std::vector<ReceivedPacket> packets = every_packet_in(reader);
    reader.take(second_part, received.size() - cut);
    for (const ReceivedPacket& packet : every_packet_in(reader)) {
      packets.push_back(packet);
    }
    EXPECT_EQ(positions_in(packets), recorded::positions_of_the_six_motors()) << "자른 자리: " << cut;
  }
}

// 바이트 하나가 깨져도 그 모터의 답만 잃고 나머지 다섯은 읽어야 한다. 깨지는 자리를 모두 해 본다.
TEST(PacketReaderTest, LosesOnlyTheAnswerWithTheSpoiledByte) {
  const std::vector<std::uint8_t> received = recorded::question_about_every_position().received;
  constexpr std::size_t kBytesOfOneAnswer = 8;
  for (std::size_t spoiled = 0; spoiled < received.size(); spoiled += 1) {
    std::vector<std::uint8_t> bytes = received;
    bytes.at(spoiled) ^= 0x04;
    PacketReader reader(2);
    reader.take(bytes.data(), bytes.size());

    std::vector<int> ids;
    for (const ReceivedPacket& packet : every_packet_in(reader)) {
      ids.push_back(packet.id);
    }

    std::vector<int> expected = {1, 2, 3, 4, 5, 6};
    expected.erase(std::next(expected.begin(), static_cast<std::ptrdiff_t>(spoiled / kBytesOfOneAnswer)));
    EXPECT_EQ(ids, expected) << "깨진 바이트: " << spoiled;
  }
}

TEST(PacketReaderTest, SkipsBytesThatBelongToNoPacket) {
  const std::vector<std::uint8_t> bytes = bytes_from("00 ff 12 ff ff ff 01 02 00 fc");
  PacketReader reader(0);
  reader.take(bytes.data(), bytes.size());

  const std::optional<ReceivedPacket> packet = reader.next_packet();

  ASSERT_TRUE(packet.has_value());
  EXPECT_EQ(packet->id, 1);
  EXPECT_EQ(reader.bytes_thrown_away(), 4U);
}

TEST(PacketReaderTest, WaitsForTheRestOfAPacket) {
  const std::vector<std::uint8_t> bytes = bytes_from("ff ff 01 04 00 bf 07");
  const std::uint8_t checksum = 0x34;
  PacketReader reader(2);
  reader.take(bytes.data(), bytes.size());
  EXPECT_FALSE(reader.next_packet().has_value());
  reader.take(&checksum, 1);
  EXPECT_TRUE(reader.next_packet().has_value());
}

// 길이가 깨져 큰 값이 되면, 오지 않을 바이트를 기다리느라 뒤의 답을 잃을 수 있다. 물어본 것보다 긴 답은 믿지 않는다.
TEST(PacketReaderTest, DoesNotWaitForAnAnswerLongerThanWhatWasAsked) {
  const std::vector<std::uint8_t> bytes = bytes_from("ff ff 01 c4 00 bf 07 34 ff ff 02 04 00 50 02 a7");
  PacketReader reader(2);
  reader.take(bytes.data(), bytes.size());
  const std::optional<ReceivedPacket> packet = reader.next_packet();
  ASSERT_TRUE(packet.has_value());
  EXPECT_EQ(packet->id, 2);
}

TEST(PacketReaderTest, KeepsReadingForAsLongAsItIsUsed) {
  const std::vector<std::uint8_t> received = recorded::question_about_every_position().received;
  PacketReader reader(2);
  constexpr int kManyTimes = 1000;
  std::size_t number_of_packets = 0;
  for (int i = 0; i < kManyTimes; i += 1) {
    reader.take(received.data(), received.size());
    number_of_packets += every_packet_in(reader).size();
  }
  EXPECT_EQ(number_of_packets, 6000U);
}

TEST(PresentStateTest, ReadsEveryValueOfTheRealMotor) {
  // 표 전체를 읽은 답에서 번지 56부터 70까지를 꺼낸 것이다.
  const std::vector<std::uint8_t> values = bytes_from("bf 07 00 00 00 00 7c 1e 00 00 00 bf 07 00 00");
  const std::vector<std::uint8_t> answer = status_packet({1, 0}, values).as_a_vector();
  PacketReader reader(kEveryPresentValue.number_of_bytes);
  reader.take(answer.data(), answer.size());

  const std::optional<PresentStateOfAMotor> state = present_state_from(reader.next_packet().value());

  ASSERT_TRUE(state.has_value());
  EXPECT_EQ(state->position_in_ticks, 1983);
  EXPECT_EQ(state->speed_in_ticks_per_second, 0);
  EXPECT_EQ(state->load_in_thousandths, 0);
  EXPECT_DOUBLE_EQ(state->voltage_in_volts, 12.4);
  EXPECT_EQ(state->temperature_in_celsius, 30);
  EXPECT_EQ(state->current_in_milliamperes, 0);
  EXPECT_EQ(state->alarms, 0);
}

TEST(PresentStateTest, HasNoValueWhenTheAnswerIsTooShort) {
  const std::vector<std::uint8_t> answer = status_packet({1, 0}, bytes_from("bf 07")).as_a_vector();
  PacketReader reader(kEveryPresentValue.number_of_bytes);
  reader.take(answer.data(), answer.size());
  EXPECT_FALSE(present_state_from(reader.next_packet().value()).has_value());
}

}  // namespace
}  // namespace motor_bus
