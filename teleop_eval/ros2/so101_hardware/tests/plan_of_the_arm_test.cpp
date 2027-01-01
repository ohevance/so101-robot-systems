#include "so101_hardware/plan_of_the_arm.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <stdexcept>

#include "description_for_the_tests.hpp"

namespace so101 {
namespace {

using hardware_interface::HardwareInfo;
using testing::HasSubstr;

HardwareInfo hardware_of_the_follower() {
  WhatToDescribe wanted = {};
  wanted.port = "/dev/so101_follower";
  wanted.most_cycles_without_an_answer = 10;
  return hardware_in(description_of_the_arm(wanted));
}

std::string failure_of(const HardwareInfo& hardware) {
  try {
    plan_from(hardware);
  } catch (const std::invalid_argument& failure) {
    return failure.what();
  }
  return "실패하지 않았다";
}

TEST(PlanOfTheArmTest, ReadsEveryValueOfTheDescription) {
  const PlanOfTheArm plan = plan_from(hardware_of_the_follower());
  EXPECT_EQ(plan.port, "/dev/so101_follower");
  EXPECT_EQ(plan.longest_wait_for_the_port, std::chrono::milliseconds(500));
  EXPECT_EQ(plan.longest_wait_for_the_answers, std::chrono::microseconds(20000));
  EXPECT_EQ(plan.most_cycles_without_an_answer, 10);
  EXPECT_FALSE(plan.goes_limp_when_deactivated);
  ASSERT_EQ(plan.joints.size(), 6U);
  EXPECT_EQ(plan.joints.at(0).name, "shoulder_pan");
  EXPECT_EQ(plan.joints.at(5).id_of_the_motor, 6);
  EXPECT_EQ(plan.joints.at(1).calibration.values().highest_ticks, 2839);
}

TEST(PlanOfTheArmTest, NamesTheValueThatIsMissing) {
  HardwareInfo hardware = hardware_of_the_follower();
  hardware.hardware_parameters.erase("port");
  EXPECT_THAT(failure_of(hardware), HasSubstr("port"));
}

TEST(PlanOfTheArmTest, NamesTheJointWithAWrongValue) {
  HardwareInfo hardware = hardware_of_the_follower();
  hardware.joints.at(2).parameters["lowest_ticks"] = "여기";
  EXPECT_THAT(failure_of(hardware), testing::AllOf(HasSubstr("elbow_flex"), HasSubstr("lowest_ticks")));
}

TEST(PlanOfTheArmTest, RefusesNumbersThatCannotBeRight) {
  HardwareInfo with_text_after_the_number = hardware_of_the_follower();
  with_text_after_the_number.hardware_parameters["longest_wait_for_the_answers_ms"] = "5초";
  EXPECT_THAT(failure_of(with_text_after_the_number), HasSubstr("longest_wait_for_the_answers_ms"));

  HardwareInfo with_half_a_tick = hardware_of_the_follower();
  with_half_a_tick.joints.at(0).parameters["highest_ticks"] = "3316.5";
  EXPECT_THAT(failure_of(with_half_a_tick), HasSubstr("highest_ticks"));

  HardwareInfo with_an_id_for_everyone = hardware_of_the_follower();
  with_an_id_for_everyone.joints.at(0).parameters["id"] = "254";
  EXPECT_THAT(failure_of(with_an_id_for_everyone), HasSubstr("254"));

  HardwareInfo without_a_wait = hardware_of_the_follower();
  without_a_wait.hardware_parameters["longest_wait_for_the_answers_ms"] = "0";
  EXPECT_THAT(failure_of(without_a_wait), HasSubstr("longest_wait_for_the_answers_ms"));

  HardwareInfo with_a_wait_before_now = hardware_of_the_follower();
  with_a_wait_before_now.hardware_parameters["longest_wait_for_the_port_s"] = "-1";
  EXPECT_THAT(failure_of(with_a_wait_before_now), HasSubstr("longest_wait_for_the_port_s"));
}

}  // namespace
}  // namespace so101
