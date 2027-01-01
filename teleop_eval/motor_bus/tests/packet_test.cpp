#include "motor_bus/packet.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "recorded_on_the_real_motors.hpp"

namespace motor_bus {
namespace {

using recorded::bytes_from;

constexpr Register kTwoBytesAt30 = {30, 2};
constexpr Register kOneByteAt24 = {24, 1};

TEST(RequestToReadTest, IsTheSameAsWhatWasSentToTheRealMotor) {
  for (const recorded::Exchange& exchange : recorded::questions_to_one_motor()) {
    const std::uint8_t address = exchange.sent.at(5);
    const std::uint8_t number_of_bytes = exchange.sent.at(6);
    const Packet request = request_to_read(1, Register{address, number_of_bytes});
    EXPECT_EQ(request.as_a_vector(), exchange.sent) << exchange.what_was_asked;
  }
}

TEST(RequestToReadTogetherTest, IsTheSameAsWhatWasSentToTheRealMotors) {
  const Packet request = request_to_read_together({1, 2, 3, 4, 5, 6}, kPresentPosition);
  EXPECT_EQ(request.as_a_vector(), recorded::question_about_every_position().sent);
}

// 쓰는 요청은 그날 실제 팔에 보내지 않았다. rustypot의 테스트(src/dynamixel_protocol/v1.rs)에 있는 바이트와 견준다.
TEST(RequestToWriteTest, IsTheSameAsTheExampleOfRustypot) {
  const Packet request = request_to_write({10, 1}, kOneByteAt24);
  EXPECT_EQ(request.as_a_vector(), bytes_from("ff ff 0a 04 03 18 01 d5"));
}

TEST(RequestToWriteTogetherTest, IsTheSameAsTheExampleOfRustypot) {
  constexpr int kValueWhoseBytesAre0a14 = 0x140A;
  const Packet request = request_to_write_together({{11, 0}, {12, kValueWhoseBytesAre0a14}}, kTwoBytesAt30);
  EXPECT_EQ(request.as_a_vector(), bytes_from("ff ff fe 0a 83 1e 02 0b 00 00 0c 0a 14 1f"));
}

TEST(RequestToWriteTest, RefusesAValueThatDoesNotFit) {
  EXPECT_NO_THROW(static_cast<void>(request_to_write({1, 255}, kOneByteAt24)));
  EXPECT_THROW(static_cast<void>(request_to_write({1, 256}, kOneByteAt24)), std::out_of_range);
  EXPECT_NO_THROW(static_cast<void>(request_to_write({1, 65535}, kTwoBytesAt30)));
  EXPECT_THROW(static_cast<void>(request_to_write({1, 65536}, kTwoBytesAt30)), std::out_of_range);
  EXPECT_THROW(static_cast<void>(request_to_write({1, -1}, kTwoBytesAt30)), std::out_of_range);
}

TEST(RequestForASignOfLifeTest, HasNoParameters) {
  // 답(FF FF 01 02 00 FC)과 꼴이 같고, 경보의 자리에 명령 1이 있다.
  EXPECT_EQ(request_for_a_sign_of_life(1).as_a_vector(), bytes_from("ff ff 01 02 01 fb"));
}

TEST(StatusPacketTest, IsTheSameAsTheAnswerOfTheRealMotor) {
  EXPECT_EQ(status_packet({1, 0}, {}).as_a_vector(), bytes_from("ff ff 01 02 00 fc"));
  EXPECT_EQ(status_packet({1, 0}, {0x01}).as_a_vector(), bytes_from("ff ff 01 03 00 01 fa"));
}

TEST(PacketTest, TellsWhenThereIsTooMuchForOnePacket) {
  const std::vector<std::uint8_t> as_many_as_fit(kMostValuesOfAPacket, 0);
  const std::vector<std::uint8_t> one_too_many(kMostValuesOfAPacket + 1, 0);
  EXPECT_EQ(status_packet({1, 0}, as_many_as_fit).size(), kMostBytesOfAPacket);
  EXPECT_THROW(static_cast<void>(status_packet({1, 0}, one_too_many)), std::length_error);
}

TEST(SignBitTest, ReadsAndWritesBothSigns) {
  EXPECT_EQ(integer_from_a_sign_bit(0x7FFF, SignBit::kOfAPositionOrASpeed), 32767);
  EXPECT_EQ(integer_from_a_sign_bit(0x8001, SignBit::kOfAPositionOrASpeed), -1);
  // 크기가 0인 음수는 그냥 0이다.
  EXPECT_EQ(integer_from_a_sign_bit(0x8000, SignBit::kOfAPositionOrASpeed), 0);
  EXPECT_EQ(with_a_sign_bit(-1, SignBit::kOfAPositionOrASpeed), 0x8001);
  EXPECT_EQ(with_a_sign_bit(5, SignBit::kOfAPositionOrASpeed), 5);
  EXPECT_EQ(integer_from_a_sign_bit(0x0404, SignBit::kOfALoad), -4);
}

}  // namespace
}  // namespace motor_bus
