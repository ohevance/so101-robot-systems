#include "motor_bus_stand_in/stand_in_motor.hpp"

#include <gtest/gtest.h>

#include <vector>

#include "motor_bus/packet_reader.hpp"
#include "recorded_on_the_real_motors.hpp"

namespace motor_bus {
namespace {

using recorded::Exchange;

std::vector<StandInMotor> six_motors() {
  std::vector<StandInMotor> motors;
  const std::vector<int> positions = recorded::positions_of_the_six_motors();
  for (std::uint8_t id = 1; id <= 6; id += 1) {
    StandInMotor motor(id);
    motor.set_the_value_of(kPresentPosition, positions.at(id - 1U));
    motors.push_back(motor);
  }
  return motors;
}

std::vector<std::uint8_t> bytes_answered_to(const std::vector<std::uint8_t>& sent, std::vector<StandInMotor>& motors) {
  PacketReader reader(kMostValuesOfAPacket);
  reader.take(sent.data(), sent.size());
  std::vector<std::uint8_t> bytes;
  for (const Packet& answer : answers_of(motors, reader.next_packet().value())) {
    for (const std::uint8_t byte : answer.as_a_vector()) {
      bytes.push_back(byte);
    }
  }
  return bytes;
}

// 가짜 모터가 실제 모터와 바이트까지 같은 답을 하는가. 표의 밖을 물은 것과 답하지 않은 것까지 견준다.
TEST(StandInMotorTest, AnswersWithTheSameBytesAsTheRealMotor) {
  for (const Exchange& exchange : recorded::questions_to_one_motor()) {
    std::vector<StandInMotor> motors = six_motors();
    EXPECT_EQ(bytes_answered_to(exchange.sent, motors), exchange.received) << exchange.what_was_asked;
  }
}

TEST(StandInMotorTest, SixMotorsAnswerWithTheSameBytesAsTheRealOnes) {
  std::vector<StandInMotor> motors = six_motors();
  const Exchange exchange = recorded::question_about_every_position();
  EXPECT_EQ(bytes_answered_to(exchange.sent, motors), exchange.received);
}

// 그날 없는 번호(253)를 사이에 끼워 물었을 때, 나머지 여섯 대는 그 자리를 건너뛰고 차례대로 답했다.
TEST(StandInMotorTest, TheOthersAnswerWhenOneIdHasNoMotor) {
  std::vector<StandInMotor> motors = six_motors();
  const Packet request = request_to_read_together({1, 2, 3, 253, 4, 5, 6}, kPresentPosition);
  EXPECT_EQ(bytes_answered_to(request.as_a_vector(), motors), recorded::question_about_every_position().received);
}

TEST(StandInMotorTest, KeepsWhatIsWrittenAndConfirmsIt) {
  std::vector<StandInMotor> motors = six_motors();
  const Packet request = request_to_write({3, 1}, kTorqueEnable);
  EXPECT_EQ(bytes_answered_to(request.as_a_vector(), motors), recorded::bytes_from("ff ff 03 02 00 fa"));
  EXPECT_EQ(motors.at(2).value_of(kTorqueEnable), 1);
  EXPECT_EQ(motors.at(1).value_of(kTorqueEnable), 0);
}

TEST(StandInMotorTest, SeveralGoalsAreWrittenWithoutAnAnswer) {
  std::vector<StandInMotor> motors = six_motors();
  const Packet request = request_to_write_together({{2, 592}, {6, 3000}}, kGoalPosition);
  EXPECT_TRUE(bytes_answered_to(request.as_a_vector(), motors).empty());
  EXPECT_EQ(motors.at(1).value_of(kGoalPosition), 592);
  EXPECT_EQ(motors.at(5).value_of(kGoalPosition), 3000);
  EXPECT_EQ(motors.at(0).value_of(kGoalPosition), 0);
}

TEST(StandInMotorTest, ShowsTheStateItIsGiven) {
  PresentStateOfAMotor state = {};
  state.position_in_ticks = 2100;
  state.speed_in_ticks_per_second = -350;
  state.load_in_thousandths = -120;
  state.voltage_in_volts = 12.1;
  state.temperature_in_celsius = 41;
  state.current_in_milliamperes = 260;
  state.alarms = 0x04;
  StandInMotor motor(1);
  motor.show(state);

  const std::vector<std::uint8_t> answer = motor.answer_to_a_read(kEveryPresentValue).value().as_a_vector();
  PacketReader reader(kEveryPresentValue.number_of_bytes);
  reader.take(answer.data(), answer.size());
  const PresentStateOfAMotor seen = present_state_from(reader.next_packet().value()).value();

  EXPECT_EQ(seen.position_in_ticks, state.position_in_ticks);
  EXPECT_EQ(seen.speed_in_ticks_per_second, state.speed_in_ticks_per_second);
  EXPECT_EQ(seen.load_in_thousandths, state.load_in_thousandths);
  EXPECT_NEAR(seen.voltage_in_volts, state.voltage_in_volts, 1e-9);
  EXPECT_EQ(seen.temperature_in_celsius, state.temperature_in_celsius);
  EXPECT_EQ(seen.current_in_milliamperes, state.current_in_milliamperes);
  EXPECT_EQ(seen.alarms, state.alarms);
}

}  // namespace
}  // namespace motor_bus
