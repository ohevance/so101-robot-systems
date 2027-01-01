#include "so101_supervisor/plan_of_the_recovery.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace so101 {
namespace {

using std::chrono::seconds;

constexpr WhatIsSeen kEverythingRests = {StageOfLife::kActive, StageOfLife::kActive, StageOfLife::kInactive};

std::vector<Step> steps_from(WhatIsSeen seen, StateOfTheSystem state) {
  constexpr int kMoreThanEnough = 10;
  std::vector<Step> steps;
  for (int i = 0; i < kMoreThanEnough; i += 1) {
    const Step step = next_step(seen, state);
    if (step == Step::kNothing) {
      break;
    }
    steps.push_back(step);
    seen = after(step, seen);
  }
  return steps;
}

TEST(NextStep, NothingIsDoneWhenEverythingIsAsItShouldBe) {
  EXPECT_TRUE(steps_from(kEverythingRests, StateOfTheSystem::kReady).empty());
}

TEST(NextStep, TheCableThatWasPulledOutBringsTheDriverBackStepByStep) {
  // 드라이버가 고장을 알리면 ros2_control은 제어기도 끈다. 정책은 아직 깨어 있다.
  const WhatIsSeen seen = {StageOfLife::kUnconfigured, StageOfLife::kInactive, StageOfLife::kActive};
  const std::vector<Step> expected = {
      Step::kLetThePolicyRest, Step::kConfigureTheDriver, Step::kActivateTheDriver, Step::kActivateTheControllers};
  EXPECT_EQ(steps_from(seen, StateOfTheSystem::kRecovering), expected);
}

TEST(NextStep, APolicyThatWasStartedAgainIsMadeReadyButNotWokenUp) {
  const WhatIsSeen seen = {StageOfLife::kActive, StageOfLife::kActive, StageOfLife::kUnconfigured};
  EXPECT_EQ(steps_from(seen, StateOfTheSystem::kRecovering), std::vector<Step>{Step::kConfigureThePolicy});
}

TEST(NextStep, ThePolicyWakesOnlyWhileRunning) {
  for (const StateOfTheSystem state :
       {StateOfTheSystem::kStarting, StateOfTheSystem::kReady, StateOfTheSystem::kRecovering}) {
    EXPECT_EQ(next_step(kEverythingRests, state), Step::kNothing) << name_of(state);
  }
  EXPECT_EQ(next_step(kEverythingRests, StateOfTheSystem::kRunning), Step::kWakeThePolicy);
}

TEST(NextStep, AfterAStopThePolicyIsLaidToRestAndNothingIsTurnedOnAgain) {
  const WhatIsSeen seen = {StageOfLife::kUnconfigured, StageOfLife::kInactive, StageOfLife::kActive};
  EXPECT_EQ(steps_from(seen, StateOfTheSystem::kStopped), std::vector<Step>{Step::kLetThePolicyRest});
}

TEST(NextStep, ControllersThatAreNotLoadedYetAreWaitedFor) {
  const WhatIsSeen seen = {StageOfLife::kActive, StageOfLife::kGone, StageOfLife::kInactive};
  EXPECT_EQ(next_step(seen, StateOfTheSystem::kStarting), Step::kNothing);
}

TEST(NextStep, WhatIsGoneCannotBeTurnedOnFromHere) {
  const WhatIsSeen seen = {StageOfLife::kGone, StageOfLife::kGone, StageOfLife::kGone};
  EXPECT_EQ(next_step(seen, StateOfTheSystem::kRecovering), Step::kNothing);
}

TEST(LimitOfTheRecoveries, OneMoreThanTheLimitIsTooMany) {
  LimitOfTheRecoveries limit(3, seconds(60));
  for (int i = 0; i < 3; i += 1) {
    limit.count_one_at(seconds(10 * i));
  }
  EXPECT_FALSE(limit.is_exceeded());
  limit.count_one_at(seconds(30));
  EXPECT_TRUE(limit.is_exceeded());
}

TEST(LimitOfTheRecoveries, OldOnesAreForgotten) {
  LimitOfTheRecoveries limit(1, seconds(60));
  limit.count_one_at(seconds(0));
  limit.count_one_at(seconds(61));
  EXPECT_FALSE(limit.is_exceeded());
  limit.count_one_at(seconds(121));
  EXPECT_TRUE(limit.is_exceeded());
  limit.forget_all();
  EXPECT_FALSE(limit.is_exceeded());
}

}  // namespace
}  // namespace so101
