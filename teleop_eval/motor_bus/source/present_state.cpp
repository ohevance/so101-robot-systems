#include "motor_bus/present_state.hpp"

#include <cmath>

namespace motor_bus {

namespace {

constexpr int kBitsOfAByte = 8;
constexpr std::uint8_t kTwoBytes = 2;
constexpr double kVoltsInOneUnit = 0.1;
// 제작사의 표에 적힌 단위다(한 눈금이 6.5mA).
constexpr double kMilliamperesInOneUnit = 6.5;

int two_bytes_at(const ReceivedPacket& answer, std::size_t place);
std::size_t place_of(const Register& which);

}  // namespace

std::optional<int> value_of_a_register(const ReceivedPacket& answer, const Register& which) {
  if (answer.number_of_values != which.number_of_bytes) {
    return std::nullopt;
  }
  if (which.number_of_bytes == kTwoBytes) {
    return two_bytes_at(answer, 0);
  }
  return answer.values.at(0);
}

std::optional<PresentStateOfAMotor> present_state_from(const ReceivedPacket& answer) {
  if (answer.number_of_values != kEveryPresentValue.number_of_bytes) {
    return std::nullopt;
  }
  PresentStateOfAMotor state = {};
  state.position_in_ticks =
      integer_from_a_sign_bit(two_bytes_at(answer, place_of(kPresentPosition)), SignBit::kOfAPositionOrASpeed);
  state.speed_in_ticks_per_second =
      integer_from_a_sign_bit(two_bytes_at(answer, place_of(kPresentSpeed)), SignBit::kOfAPositionOrASpeed);
  state.load_in_thousandths = integer_from_a_sign_bit(two_bytes_at(answer, place_of(kPresentLoad)), SignBit::kOfALoad);
  state.voltage_in_volts = answer.values.at(place_of(kPresentVoltage)) * kVoltsInOneUnit;
  state.temperature_in_celsius = answer.values.at(place_of(kPresentTemperature));
  state.alarms = answer.values.at(place_of(kAlarms));
  state.current_in_milliamperes =
      static_cast<int>(std::lround(two_bytes_at(answer, place_of(kPresentCurrent)) * kMilliamperesInOneUnit));
  return state;
}

namespace {

int two_bytes_at(const ReceivedPacket& answer, std::size_t place) {
  const int low = answer.values.at(place);
  const int high = answer.values.at(place + 1);
  return low | (high << kBitsOfAByte);
}

// 그 레지스터가 kEveryPresentValue의 몇 번째 바이트에서 시작하는가.
std::size_t place_of(const Register& which) {
  return static_cast<std::size_t>(which.address - kEveryPresentValue.address);
}

}  // namespace

}  // namespace motor_bus
