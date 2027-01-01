#include "so101_supervisor/health_of_the_parts.hpp"

#include <algorithm>
#include <cmath>

namespace so101 {

using std::chrono::nanoseconds;

Heartbeat::Heartbeat(nanoseconds longest_silence) : longest_silence_(longest_silence) {
}

void Heartbeat::beat(nanoseconds now) {
  last_beat_ = now;
}

bool Heartbeat::is_alive(nanoseconds now) const {
  return last_beat_.has_value() && now - last_beat_.value() <= longest_silence_;
}

SteadyTruth::SteadyTruth(nanoseconds time_to_hold) : time_to_hold_(time_to_hold) {
}

void SteadyTruth::observe(bool is_true, nanoseconds now) {
  if (!is_true) {
    true_since_.reset();
  } else if (!true_since_.has_value()) {
    true_since_ = now;
  }
}

bool SteadyTruth::has_held(nanoseconds now) const {
  return true_since_.has_value() && now - true_since_.value() >= time_to_hold_;
}

SafetyOfTheMotors::SafetyOfTheMotors(const LimitsOfTheMotors& limits) : limits_(limits) {
}

void SafetyOfTheMotors::observe(const std::vector<ConditionOfAMotor>& motors) {
  why_not_.reset();
  for (const ConditionOfAMotor& motor : motors) {
    why_not_ = trouble_of(motor);
    if (why_not_.has_value()) {
      break;
    }
  }
  is_cooling_ = std::any_of(motors.begin(), motors.end(), [this](const ConditionOfAMotor& motor) {
    const bool is_hot = motor.temperature_in_celsius > limits_.hottest_celsius;
    const bool is_still_warm = is_cooling_ && motor.temperature_in_celsius > limits_.cool_enough_celsius;
    return is_hot || is_still_warm;
  });
}

const std::optional<std::string>& SafetyOfTheMotors::why_not() const {
  return why_not_;
}

std::optional<std::string> SafetyOfTheMotors::trouble_of(const ConditionOfAMotor& motor) const {
  const bool every_value_is_a_number = std::isfinite(motor.temperature_in_celsius) &&
                                       std::isfinite(motor.voltage_in_volts) && std::isfinite(motor.alarms);
  if (!every_value_is_a_number) {
    // 드라이버가 아직 읽지 않은 값이다. 멀쩡한지 모르므로 움직이지 않는다.
    return motor.joint + "의 모터 상태를 아직 모른다";
  }
  const std::string temperature = std::to_string(std::lround(motor.temperature_in_celsius)) + "도";
  if (motor.temperature_in_celsius > limits_.hottest_celsius) {
    return motor.joint + "의 모터가 뜨겁다(" + temperature + ")";
  }
  if (is_cooling_ && motor.temperature_in_celsius > limits_.cool_enough_celsius) {
    return motor.joint + "의 모터가 아직 식지 않았다(" + temperature + ")";
  }
  if (motor.voltage_in_volts < limits_.lowest_volts) {
    return motor.joint + "의 모터에 오는 전압이 낮다";
  }
  if (motor.alarms != 0.0) {
    return motor.joint + "의 모터가 경보를 알렸다(" + std::to_string(std::lround(motor.alarms)) + ")";
  }
  return std::nullopt;
}

}  // namespace so101
