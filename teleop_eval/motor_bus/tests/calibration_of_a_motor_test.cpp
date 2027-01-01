#include "motor_bus/calibration_of_a_motor.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace motor_bus {
namespace {

constexpr double kRadiansOfOneTick = 2.0 * M_PI / 4095.0;

// 팔로워 1번 모터(shoulder_pan)의 값이다.
ValuesOfACalibration values_of_the_shoulder() {
  ValuesOfACalibration values = {};
  values.lowest_ticks = 765;
  values.highest_ticks = 3316;
  values.ticks_at_zero = 2040.5;
  values.radians_per_tick = kRadiansOfOneTick;
  return values;
}

TEST(CalibrationTest, TurnsTicksIntoAnAngle) {
  const CalibrationOfAMotor shoulder(values_of_the_shoulder());
  // 1983 눈금은 가운데에서 57.5 눈금 아래다. LeRobot의 식으로 -57.5 × 360 / 4095 = -5.0549도.
  EXPECT_NEAR(shoulder.angle_in_radians(1983) * 180.0 / M_PI, -5.0549, 0.0001);
}

TEST(CalibrationTest, TurnsAnAngleIntoTheNearestTick) {
  const CalibrationOfAMotor shoulder(values_of_the_shoulder());
  for (const int ticks : {765, 766, 1983, 2040, 2041, 3315, 3316}) {
    EXPECT_EQ(shoulder.goal_in_ticks(shoulder.angle_in_radians(ticks)), ticks);
  }
}

TEST(CalibrationTest, NeverAsksToGoBeyondTheEnds) {
  const CalibrationOfAMotor shoulder(values_of_the_shoulder());
  EXPECT_EQ(shoulder.goal_in_ticks(shoulder.angle_in_radians(764)), 765);
  EXPECT_EQ(shoulder.goal_in_ticks(shoulder.angle_in_radians(3317)), 3316);
  EXPECT_EQ(shoulder.goal_in_ticks(-100.0), 765);
  EXPECT_EQ(shoulder.goal_in_ticks(100.0), 3316);
}

TEST(CalibrationTest, HasNoGoalForAnAngleThatIsNotFinite) {
  const CalibrationOfAMotor shoulder(values_of_the_shoulder());
  EXPECT_FALSE(shoulder.goal_in_ticks(std::numeric_limits<double>::quiet_NaN()).has_value());
  EXPECT_FALSE(shoulder.goal_in_ticks(std::numeric_limits<double>::infinity()).has_value());
}

TEST(CalibrationTest, AMotorMayTurnTheOtherWay) {
  ValuesOfACalibration values = values_of_the_shoulder();
  values.radians_per_tick = -kRadiansOfOneTick;
  const CalibrationOfAMotor turned(values);
  EXPECT_GT(turned.angle_in_radians(1983), 0.0);
  EXPECT_EQ(turned.goal_in_ticks(turned.angle_in_radians(1983)), 1983);
}

TEST(CalibrationTest, RefusesValuesThatCannotBeRight) {
  ValuesOfACalibration ends_in_the_wrong_order = values_of_the_shoulder();
  ends_in_the_wrong_order.highest_ticks = ends_in_the_wrong_order.lowest_ticks;
  EXPECT_THROW(CalibrationOfAMotor{ends_in_the_wrong_order}, std::invalid_argument);

  ValuesOfACalibration beyond_the_scale = values_of_the_shoulder();
  beyond_the_scale.highest_ticks = kHighestTick;
  EXPECT_NO_THROW(CalibrationOfAMotor{beyond_the_scale});
  beyond_the_scale.highest_ticks = kHighestTick + 1;
  EXPECT_THROW(CalibrationOfAMotor{beyond_the_scale}, std::invalid_argument);

  ValuesOfACalibration without_a_ratio = values_of_the_shoulder();
  without_a_ratio.radians_per_tick = 0.0;
  EXPECT_THROW(CalibrationOfAMotor{without_a_ratio}, std::invalid_argument);
}

}  // namespace
}  // namespace motor_bus
