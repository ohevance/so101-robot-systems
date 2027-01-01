#include "motor_bus_stand_in/stand_in_motor.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace motor_bus {

namespace {

constexpr int kBitsOfAByte = 8;
constexpr int kLowestByte = 0xFF;
constexpr std::uint8_t kTwoBytes = 2;
constexpr double kUnitsOfVoltageInAVolt = 10.0;
constexpr double kMilliamperesInOneUnit = 6.5;
// 읽거나 쓸 자리를 말하는 두 바이트: 번지와 바이트의 수. 여럿에게 보내는 요청에서는 그 뒤에 모터의 번호가 온다.
constexpr std::size_t kValuesThatNameThePlace = 2;

// 2026-12-12에 팔로워 1번 모터의 번지 0부터 86까지를 한 번에 읽은 답이다.
constexpr std::array<std::uint8_t, kBytesOfTheTable> kTableOfARealMotor = {
    0x03, 0x0a, 0x00, 0x09, 0x03, 0x01, 0x00, 0x00, 0x01, 0xfd, 0x02, 0xf4, 0x0c, 0x46, 0x8c, 0x28, 0xe8, 0x03,
    0x0c, 0x2c, 0x2f, 0x10, 0x20, 0x00, 0x10, 0x00, 0x01, 0x01, 0x36, 0x01, 0x01, 0xd7, 0x09, 0x00, 0x14, 0xc8,
    0x50, 0x0a, 0xc8, 0xc8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xe8, 0x03, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0xbf, 0x07, 0x00, 0x00, 0x00, 0x00, 0x7c, 0x1e, 0x00, 0x00, 0x00, 0xbf, 0x07, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0x01, 0x14, 0x32, 0x01, 0x41, 0xfe, 0x01,
};

std::vector<Packet> answers_to_a_request_for_many(std::vector<StandInMotor>& motors, const ReceivedPacket& request);
std::vector<Packet> answers_to_a_read_together(const std::vector<StandInMotor>& motors, const ReceivedPacket& request);
void do_a_write_together(std::vector<StandInMotor>& motors, const ReceivedPacket& request);
std::optional<Packet> answer_of(StandInMotor& motor, const ReceivedPacket& request);
std::vector<StandInMotor>::const_iterator motor_with(std::uint8_t id, const std::vector<StandInMotor>& motors);
std::vector<std::uint8_t> values_between(const ReceivedPacket& request, std::size_t first, std::size_t number);

}  // namespace

StandInMotor::StandInMotor(std::uint8_t id) : table_(kTableOfARealMotor) {
  set_the_value_of(kIdOfTheMotor, id);
}

std::uint8_t StandInMotor::id() const {
  return table_.at(kIdOfTheMotor.address);
}

int StandInMotor::value_of(const Register& which) const {
  int value = table_.at(which.address);
  if (which.number_of_bytes == kTwoBytes) {
    value |= table_.at(which.address + 1U) << kBitsOfAByte;
  }
  return value;
}

void StandInMotor::set_the_value_of(const Register& which, int value) {
  table_.at(which.address) = static_cast<std::uint8_t>(value & kLowestByte);
  if (which.number_of_bytes == kTwoBytes) {
    table_.at(which.address + 1U) = static_cast<std::uint8_t>((value >> kBitsOfAByte) & kLowestByte);
  }
}

void StandInMotor::show(const PresentStateOfAMotor& state) {
  set_the_value_of(kPresentPosition, with_a_sign_bit(state.position_in_ticks, SignBit::kOfAPositionOrASpeed));
  set_the_value_of(kPresentSpeed, with_a_sign_bit(state.speed_in_ticks_per_second, SignBit::kOfAPositionOrASpeed));
  set_the_value_of(kPresentLoad, with_a_sign_bit(state.load_in_thousandths, SignBit::kOfALoad));
  set_the_value_of(kPresentVoltage, static_cast<int>(std::lround(state.voltage_in_volts * kUnitsOfVoltageInAVolt)));
  set_the_value_of(kPresentTemperature, state.temperature_in_celsius);
  set_the_value_of(kPresentCurrent,
                   static_cast<int>(std::lround(state.current_in_milliamperes / kMilliamperesInOneUnit)));
  set_the_value_of(kAlarms, state.alarms);
}

std::optional<Packet> StandInMotor::answer_to_a_read(const Register& asked) const {
  if (asked.address >= kBytesOfTheTable) {
    return std::nullopt;
  }
  const int bytes_to_the_end = kBytesOfTheTable - asked.address;
  const int number_answered = std::min(bytes_to_the_end, static_cast<int>(asked.number_of_bytes));
  const std::uint8_t* first = std::next(table_.data(), asked.address);
  const std::vector<std::uint8_t> values(first, std::next(first, number_answered));
  return status_packet(signature(), values);
}

Packet StandInMotor::answer_without_values() const {
  return status_packet(signature(), {});
}

SignatureOfAnAnswer StandInMotor::signature() const {
  SignatureOfAnAnswer signature = {};
  signature.id = id();
  signature.alarms = table_.at(kAlarms.address);
  return signature;
}

void StandInMotor::write(std::uint8_t address, const std::vector<std::uint8_t>& values) {
  std::size_t place = address;
  for (const std::uint8_t value : values) {
    if (place < table_.size()) {
      table_.at(place) = value;
    }
    place += 1;
  }
}

std::vector<Packet> answers_of(std::vector<StandInMotor>& motors, const ReceivedPacket& request) {
  if (request.id == kEveryMotor) {
    return answers_to_a_request_for_many(motors, request);
  }
  std::vector<Packet> answers;
  for (StandInMotor& motor : motors) {
    if (motor.id() != request.id) {
      continue;
    }
    const std::optional<Packet> answer = answer_of(motor, request);
    if (answer.has_value()) {
      answers.push_back(answer.value());
    }
  }
  return answers;
}

namespace {

std::vector<Packet> answers_to_a_request_for_many(std::vector<StandInMotor>& motors, const ReceivedPacket& request) {
  if (request.number_of_values < kValuesThatNameThePlace) {
    return {};
  }
  const auto instruction = static_cast<Instruction>(request.alarms_or_instruction);
  if (instruction == Instruction::kReadTogether) {
    return answers_to_a_read_together(motors, request);
  }
  if (instruction == Instruction::kWriteTogether) {
    do_a_write_together(motors, request);
  }
  return {};
}

std::vector<Packet> answers_to_a_read_together(const std::vector<StandInMotor>& motors, const ReceivedPacket& request) {
  const Register asked = {request.values.at(0), request.values.at(1)};
  std::vector<Packet> answers;
  for (std::size_t i = kValuesThatNameThePlace; i < request.number_of_values; i += 1) {
    const auto motor = motor_with(request.values.at(i), motors);
    if (motor == motors.end()) {
      continue;
    }
    const std::optional<Packet> answer = motor->answer_to_a_read(asked);
    if (answer.has_value()) {
      answers.push_back(answer.value());
    }
  }
  return answers;
}

void do_a_write_together(std::vector<StandInMotor>& motors, const ReceivedPacket& request) {
  const std::uint8_t address = request.values.at(0);
  const std::size_t bytes_for_a_motor = request.values.at(1);
  const std::size_t step = 1 + bytes_for_a_motor;
  for (std::size_t i = kValuesThatNameThePlace; i + step <= request.number_of_values; i += step) {
    const std::uint8_t id = request.values.at(i);
    for (StandInMotor& motor : motors) {
      if (motor.id() == id) {
        motor.write(address, values_between(request, i + 1, bytes_for_a_motor));
      }
    }
  }
}

std::optional<Packet> answer_of(StandInMotor& motor, const ReceivedPacket& request) {
  const auto instruction = static_cast<Instruction>(request.alarms_or_instruction);
  if (instruction == Instruction::kPing) {
    return motor.answer_without_values();
  }
  if (instruction == Instruction::kRead && request.number_of_values == kValuesThatNameThePlace) {
    const Register asked = {request.values.at(0), request.values.at(1)};
    return motor.answer_to_a_read(asked);
  }
  if (instruction == Instruction::kWrite && request.number_of_values >= 1) {
    motor.write(request.values.at(0), values_between(request, 1, request.number_of_values - 1));
    return motor.answer_without_values();
  }
  return std::nullopt;
}

std::vector<StandInMotor>::const_iterator motor_with(std::uint8_t id, const std::vector<StandInMotor>& motors) {
  return std::find_if(motors.begin(), motors.end(), [id](const StandInMotor& motor) {
    return motor.id() == id;
  });
}

std::vector<std::uint8_t> values_between(const ReceivedPacket& request, std::size_t first, std::size_t number) {
  const std::uint8_t* start = std::next(request.values.data(), static_cast<std::ptrdiff_t>(first));
  return std::vector<std::uint8_t>(start, std::next(start, static_cast<std::ptrdiff_t>(number)));
}

}  // namespace

}  // namespace motor_bus
