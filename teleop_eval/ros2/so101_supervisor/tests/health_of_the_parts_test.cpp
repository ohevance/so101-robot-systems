#include "so101_supervisor/health_of_the_parts.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <limits>

namespace so101 {
namespace {

using std::chrono::milliseconds;

constexpr LimitsOfTheMotors kLimits = {60.0, 55.0, 10.5};

constexpr double kUsualTemperature = 31.0;
constexpr double kUsualVoltage = 12.4;
constexpr double kNoAlarm = 0.0;

ConditionOfAMotor motor_at(double temperature) {
  return {"shoulder_lift", temperature, kUsualVoltage, kNoAlarm};
}

ConditionOfAMotor motor_fed_with(double voltage) {
  return {"shoulder_lift", kUsualTemperature, voltage, kNoAlarm};
}

ConditionOfAMotor motor_with_the_alarms(double alarms) {
  return {"shoulder_lift", kUsualTemperature, kUsualVoltage, alarms};
}

TEST(Heartbeat, ASilenceJustAsLongAsTheLimitIsStillAlive) {
  Heartbeat heartbeat(milliseconds(200));
  heartbeat.beat(milliseconds(1000));
  EXPECT_TRUE(heartbeat.is_alive(milliseconds(1200)));
  EXPECT_FALSE(heartbeat.is_alive(milliseconds(1201)));
}

TEST(Heartbeat, SomethingThatNeverCameIsNotAlive) {
  EXPECT_FALSE(Heartbeat(milliseconds(200)).is_alive(milliseconds(0)));
}

TEST(SteadyTruth, HoldsOnlyAfterTheWholeTime) {
  SteadyTruth steady(milliseconds(500));
  steady.observe(true, milliseconds(100));
  steady.observe(true, milliseconds(300));
  EXPECT_FALSE(steady.has_held(milliseconds(599)));
  EXPECT_TRUE(steady.has_held(milliseconds(600)));
}

TEST(SteadyTruth, OneFalseStartsTheTimeAgain) {
  SteadyTruth steady(milliseconds(500));
  steady.observe(true, milliseconds(100));
  steady.observe(false, milliseconds(550));
  steady.observe(true, milliseconds(560));
  EXPECT_FALSE(steady.has_held(milliseconds(1059)));
  EXPECT_TRUE(steady.has_held(milliseconds(1060)));
}

TEST(SafetyOfTheMotors, AMotorAtTheLimitMayMove) {
  SafetyOfTheMotors safety(kLimits);
  safety.observe({motor_at(60.0)});
  EXPECT_FALSE(safety.why_not().has_value());
  safety.observe({motor_at(60.1)});
  ASSERT_TRUE(safety.why_not().has_value());
  EXPECT_THAT(safety.why_not().value(), testing::HasSubstr("shoulder_lift"));
}

TEST(SafetyOfTheMotors, AHotMotorMustCoolWellBelowTheLimit) {
  SafetyOfTheMotors safety(kLimits);
  safety.observe({motor_at(61.0)});
  safety.observe({motor_at(58.0)});
  EXPECT_TRUE(safety.why_not().has_value());
  safety.observe({motor_at(55.1)});
  EXPECT_TRUE(safety.why_not().has_value());
  safety.observe({motor_at(55.0)});
  EXPECT_FALSE(safety.why_not().has_value());
  // 식은 뒤에는 앞의 일을 잊는다. 뜨거워진 적이 없는 모터에는 58도도 괜찮다.
  safety.observe({motor_at(58.0)});
  EXPECT_FALSE(safety.why_not().has_value());
}

TEST(SafetyOfTheMotors, EveryMotorIsLookedAt) {
  SafetyOfTheMotors safety(kLimits);
  safety.observe({motor_at(31.0), motor_at(31.0), motor_at(70.0)});
  EXPECT_TRUE(safety.why_not().has_value());
}

TEST(SafetyOfTheMotors, ALowVoltageAndAnAlarmStopTheArm) {
  SafetyOfTheMotors safety(kLimits);
  safety.observe({motor_fed_with(10.5)});
  EXPECT_FALSE(safety.why_not().has_value());
  safety.observe({motor_fed_with(10.4)});
  EXPECT_TRUE(safety.why_not().has_value());
  safety.observe({motor_with_the_alarms(32.0)});
  EXPECT_THAT(safety.why_not().value_or(""), testing::HasSubstr("32"));
}

TEST(SafetyOfTheMotors, AValueThatIsNotKnownIsNotTakenAsFine) {
  SafetyOfTheMotors safety(kLimits);
  safety.observe({motor_at(std::numeric_limits<double>::quiet_NaN())});
  EXPECT_TRUE(safety.why_not().has_value());
}

}  // namespace
}  // namespace so101
