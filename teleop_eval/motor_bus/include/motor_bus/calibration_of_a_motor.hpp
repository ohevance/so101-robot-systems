#pragma once

#include <optional>

namespace motor_bus {

// 한 바퀴의 눈금은 0에서 4095까지다. LeRobot은 도로 바꿀 때 4095로 나눈다. 같은 데이터와 정책을 쓰므로 그대로 따른다.
inline constexpr int kHighestTick = 4095;

struct ValuesOfACalibration {
  // 이 관절이 다닐 수 있는 끝. 팔을 손으로 끝까지 움직여 정한 값이다(LeRobot의 range_min, range_max).
  int lowest_ticks;
  int highest_ticks;
  // 각도가 0일 때의 눈금. 두 끝의 가운데라 정수가 아닐 수 있다.
  double ticks_at_zero;
  double radians_per_tick;
};

// 모터의 눈금과 관절의 각도(rad)를 서로 바꾼다. 다닐 수 있는 끝도 함께 갖고 있다.
class CalibrationOfAMotor {
 public:
  // 값이 맞지 않으면(끝이 뒤바뀜, 표의 밖, 0이거나 유한하지 않은 비율) std::invalid_argument를 던진다.
  explicit CalibrationOfAMotor(const ValuesOfACalibration& values);

  [[nodiscard]] double angle_in_radians(int ticks) const;
  [[nodiscard]] double speed_in_radians_per_second(int ticks_per_second) const;

  // 그 각도로 가라는 명령의 눈금. 끝을 넘으면 끝의 눈금이다. 각도가 유한하지 않으면(NaN, 무한대) 값이 없다.
  [[nodiscard]] std::optional<int> goal_in_ticks(double angle_in_radians) const;

  [[nodiscard]] const ValuesOfACalibration& values() const;

 private:
  ValuesOfACalibration values_;
};

}  // namespace motor_bus
