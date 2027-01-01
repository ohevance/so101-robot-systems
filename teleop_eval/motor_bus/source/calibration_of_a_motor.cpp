#include "motor_bus/calibration_of_a_motor.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace motor_bus {

CalibrationOfAMotor::CalibrationOfAMotor(const ValuesOfACalibration& values) : values_(values) {
  const bool ends_are_in_order = values.lowest_ticks < values.highest_ticks;
  const bool ends_are_on_the_scale = values.lowest_ticks >= 0 && values.highest_ticks <= kHighestTick;
  if (!ends_are_in_order || !ends_are_on_the_scale) {
    throw std::invalid_argument("눈금의 끝이 맞지 않는다: " + std::to_string(values.lowest_ticks) + "에서 " +
                                std::to_string(values.highest_ticks));
  }
  const bool ratio_is_usable = std::isfinite(values.radians_per_tick) && values.radians_per_tick != 0.0;
  if (!ratio_is_usable || !std::isfinite(values.ticks_at_zero)) {
    throw std::invalid_argument("눈금을 각도로 바꾸는 값이 맞지 않는다: 눈금마다 " +
                                std::to_string(values.radians_per_tick) + "rad, 0도의 눈금 " +
                                std::to_string(values.ticks_at_zero));
  }
}

double CalibrationOfAMotor::angle_in_radians(int ticks) const {
  return (ticks - values_.ticks_at_zero) * values_.radians_per_tick;
}

double CalibrationOfAMotor::speed_in_radians_per_second(int ticks_per_second) const {
  return ticks_per_second * values_.radians_per_tick;
}

std::optional<int> CalibrationOfAMotor::goal_in_ticks(double angle_in_radians) const {
  if (!std::isfinite(angle_in_radians)) {
    return std::nullopt;
  }
  const double exact_ticks = values_.ticks_at_zero + (angle_in_radians / values_.radians_per_tick);
  const double ticks_inside_the_ends =
      std::clamp(exact_ticks, static_cast<double>(values_.lowest_ticks), static_cast<double>(values_.highest_ticks));
  return static_cast<int>(std::lround(ticks_inside_the_ends));
}

const ValuesOfACalibration& CalibrationOfAMotor::values() const {
  return values_;
}

}  // namespace motor_bus
