#include "so101_controllers/joint_target_gate.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <limits>

namespace so101 {
namespace {

using std::chrono::milliseconds;
using std::chrono::nanoseconds;
using testing::DoubleEq;
using testing::DoubleNear;
using testing::Each;
using testing::Pointwise;

constexpr milliseconds kStart = milliseconds(5000);

LimitsOfTheGate limits_for_the_tests() {
  LimitsOfTheGate limits = {};
  limits.longest_age_of_the_observation = milliseconds(100);
  limits.largest_lead_of_the_clock = milliseconds(20);
  limits.longest_silence = milliseconds(100);
  limits.largest_steps_in_a_cycle.fill(0.03);
  return limits;
}

JointValues every_joint_at(double angle) {
  JointValues values = {};
  values.fill(angle);
  return values;
}

// 누가(session) 몇 번째로(sequence) 보낸 것인가.
struct NumberOfTheTargets {
  std::uint64_t session;
  std::uint64_t sequence;
};

ReceivedTargets targets(const NumberOfTheTargets& number, nanoseconds seen_at, double angle) {
  ReceivedTargets received = {};
  received.session = number.session;
  received.sequence = number.sequence;
  received.time_of_the_observation = seen_at;
  received.positions = every_joint_at(angle);
  return received;
}

ReceivedTargets order_to_stay(const NumberOfTheTargets& number, nanoseconds seen_at) {
  ReceivedTargets received = targets(number, seen_at, 0.0);
  received.stay_where_you_are = true;
  return received;
}

// 팔이 어디에 있는지가 상관없는 시험에서 쓴다.
CommandOfACycle command_of(JointTargetGate& gate, nanoseconds now) {
  return gate.command_for_the_cycle_at(now, every_joint_at(0.0));
}

TEST(JointTargetGateTest, KeepsTheStartingPlaceUntilTheFirstTargets) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.4));
  const CommandOfACycle command = command_of(gate, kStart);
  EXPECT_EQ(command.state, StateOfTheGate::kWaiting);
  EXPECT_THAT(command.targets, Each(DoubleEq(0.4)));
}

TEST(JointTargetGateTest, GoesToTheTargetsItAccepts) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  EXPECT_EQ(gate.consider(targets({1, 1}, kStart, 0.02), kStart), Verdict::kAccepted);
  const CommandOfACycle command = command_of(gate, kStart);
  EXPECT_EQ(command.state, StateOfTheGate::kFollowing);
  EXPECT_FALSE(command.step_was_limited);
  EXPECT_THAT(command.targets, Each(DoubleEq(0.02)));
}

// 먼 목표를 받아도 한 번에 뛰지 않는다. 0.07rad는 0.03, 0.03, 0.01로 나눠 간다.
TEST(JointTargetGateTest, DividesALongStepOverSeveralCycles) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  gate.consider(targets({1, 1}, kStart, 0.07), kStart);
  const CommandOfACycle first = command_of(gate, kStart);
  const CommandOfACycle second = command_of(gate, kStart + milliseconds(10));
  const CommandOfACycle third = command_of(gate, kStart + milliseconds(20));
  EXPECT_THAT(first.targets, Each(DoubleNear(0.03, 1e-12)));
  EXPECT_TRUE(first.step_was_limited);
  EXPECT_THAT(gate.destination(), Each(DoubleEq(0.07)));
  EXPECT_THAT(second.targets, Each(DoubleNear(0.06, 1e-12)));
  EXPECT_TRUE(second.step_was_limited);
  EXPECT_THAT(third.targets, Each(DoubleEq(0.07)));
  EXPECT_FALSE(third.step_was_limited);
  EXPECT_EQ(gate.counts().cycles_with_a_limited_step, 2U);
}

TEST(JointTargetGateTest, DividesAStepDownwardsAsWell) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  gate.consider(targets({1, 1}, kStart, -1.0), kStart);
  EXPECT_THAT(command_of(gate, kStart).targets, Each(DoubleNear(-0.03, 1e-12)));
}

// 도착했을 때의 나이: 99ms와 100ms는 받고, 101ms는 버린다.
TEST(JointTargetGateTest, RefusesTargetsThatWereOldWhenTheyArrived) {
  for (const auto& [age_in_ms, expected] :
       {std::pair(99, Verdict::kAccepted), std::pair(100, Verdict::kAccepted), std::pair(101, Verdict::kTooOld)}) {
    JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
    const nanoseconds now = kStart + milliseconds(age_in_ms);
    EXPECT_EQ(gate.consider(targets({1, 1}, kStart, 0.01), now), expected) << age_in_ms << "ms";
  }
}

// 보내는 쪽의 시계가 20ms까지 앞선 것은 받고, 21ms 앞서면 버린다.
TEST(JointTargetGateTest, RefusesTargetsFromTheFuture) {
  for (const auto& [lead_in_ms, expected] :
       {std::pair(20, Verdict::kAccepted), std::pair(21, Verdict::kFromTheFuture)}) {
    JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
    const nanoseconds seen_at = kStart + milliseconds(lead_in_ms);
    EXPECT_EQ(gate.consider(targets({1, 1}, seen_at, 0.01), kStart), expected) << lead_in_ms << "ms";
  }
}

// 새 목표가 끊긴 뒤로 100ms까지는 따르고, 101ms가 되면 멈춘다.
TEST(JointTargetGateTest, StopsWhenTheTargetsHaveCeased) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  gate.consider(targets({1, 1}, kStart, 5.0), kStart);
  EXPECT_EQ(command_of(gate, kStart + milliseconds(100)).state, StateOfTheGate::kFollowing);
  EXPECT_EQ(command_of(gate, kStart + milliseconds(101)).state, StateOfTheGate::kHolding);
  EXPECT_EQ(command_of(gate, kStart + milliseconds(500)).state, StateOfTheGate::kHolding);
  EXPECT_EQ(gate.counts().times_it_stopped_following, 1U);
}

// 목표는 0.03rad까지 가 있고 팔은 0.01rad에 있을 때 끊겼다. 팔은 0.01에 서고, 집게는 0.03을 지킨다.
TEST(JointTargetGateTest, StandsWhereTheArmIsButKeepsTheGrip) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  gate.consider(targets({1, 1}, kStart, 5.0), kStart);
  gate.command_for_the_cycle_at(kStart, every_joint_at(0.0));

  const CommandOfACycle stopped = gate.command_for_the_cycle_at(kStart + milliseconds(101), every_joint_at(0.01));

  JointValues place = every_joint_at(0.01);
  place.at(kGripper) = 0.03;
  EXPECT_THAT(stopped.targets, Pointwise(DoubleNear(1e-12), place));
  EXPECT_FALSE(stopped.step_was_limited);
  EXPECT_THAT(gate.destination(), Pointwise(DoubleNear(1e-12), place));
  // 선 뒤에 무게로 조금 처지거나 밀려도 목표는 그대로다. 따라 내려가지 않는다.
  const CommandOfACycle later = gate.command_for_the_cycle_at(kStart + milliseconds(500), every_joint_at(-0.02));
  EXPECT_THAT(later.targets, Pointwise(DoubleNear(1e-12), place));
}

TEST(JointTargetGateTest, StandsAtOnceWhenItIsToldTo) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  gate.consider(targets({1, 1}, kStart, 5.0), kStart);
  gate.command_for_the_cycle_at(kStart, every_joint_at(0.0));
  const nanoseconds later = kStart + milliseconds(10);
  EXPECT_EQ(gate.consider(order_to_stay({1, 2}, later), later), Verdict::kAccepted);

  const CommandOfACycle command = gate.command_for_the_cycle_at(later, every_joint_at(0.01));

  EXPECT_THAT(command.targets.at(0), DoubleEq(0.01));
  EXPECT_THAT(command.targets.at(kGripper), DoubleNear(0.03, 1e-12));
  // 서라는 말이 거듭 와도, 그 뒤에 말이 끊겨도, 처음 선 자리에 있는다.
  gate.consider(order_to_stay({1, 3}, later), later);
  EXPECT_THAT(gate.command_for_the_cycle_at(later, every_joint_at(-0.02)).targets.at(0), DoubleEq(0.01));
  const CommandOfACycle silent = gate.command_for_the_cycle_at(later + milliseconds(300), every_joint_at(-0.02));
  EXPECT_EQ(silent.state, StateOfTheGate::kHolding);
  EXPECT_THAT(silent.targets.at(0), DoubleEq(0.01));
}

// 켤 때 이미 서 있다. 잰 자리로 옮기면 무게에 처진 만큼 내려앉는다.
TEST(JointTargetGateTest, AnOrderToStayChangesNothingBeforeTheFirstTargets) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.4));
  gate.consider(order_to_stay({1, 1}, kStart), kStart);
  EXPECT_THAT(gate.command_for_the_cycle_at(kStart, every_joint_at(0.38)).targets, Each(DoubleEq(0.4)));
}

TEST(JointTargetGateTest, FollowsAgainFromWhereItStopped) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  gate.consider(targets({1, 1}, kStart, 0.02), kStart);
  gate.command_for_the_cycle_at(kStart, every_joint_at(0.0));
  gate.command_for_the_cycle_at(kStart + milliseconds(300), every_joint_at(0.02));
  const nanoseconds later = kStart + milliseconds(400);
  EXPECT_EQ(gate.consider(targets({1, 2}, later, 0.9), later), Verdict::kAccepted);
  const CommandOfACycle command = gate.command_for_the_cycle_at(later, every_joint_at(0.02));
  EXPECT_EQ(command.state, StateOfTheGate::kFollowing);
  EXPECT_THAT(command.targets, Each(DoubleNear(0.05, 1e-12)));
}

TEST(JointTargetGateTest, RefusesANumberItAlreadyHasAndTheOnesBefore) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  EXPECT_EQ(gate.consider(targets({7, 5}, kStart, 0.01), kStart), Verdict::kAccepted);
  EXPECT_EQ(gate.consider(targets({7, 5}, kStart, 0.02), kStart), Verdict::kNotNewer);
  EXPECT_EQ(gate.consider(targets({7, 4}, kStart, 0.02), kStart), Verdict::kNotNewer);
  EXPECT_EQ(gate.consider(targets({7, 6}, kStart, 0.02), kStart), Verdict::kAccepted);
  EXPECT_EQ(gate.counts().not_newer, 2U);
}

// 정책이 다시 시작하면 번호는 1로 돌아가지만 session은 커진다. 먼저 있던 쪽이 뒤늦게 보내는 것은 버린다.
TEST(JointTargetGateTest, ObeysWhoeverTookTheArmLast) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  EXPECT_EQ(gate.consider(targets({10, 900}, kStart, 0.01), kStart), Verdict::kAccepted);
  EXPECT_EQ(gate.consider(targets({11, 1}, kStart, 0.02), kStart), Verdict::kAccepted);
  EXPECT_EQ(gate.consider(targets({10, 901}, kStart, 0.01), kStart), Verdict::kNotNewer);
  EXPECT_EQ(gate.last_accepted().session, 11U);
}

TEST(JointTargetGateTest, RefusesValuesThatAreNotFinite) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.2));
  ReceivedTargets received = targets({1, 1}, kStart, 0.21);
  received.positions.at(3) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(gate.consider(received, kStart), Verdict::kNotFinite);
  EXPECT_THAT(command_of(gate, kStart).targets, Each(DoubleEq(0.2)));
  EXPECT_EQ(gate.counts().not_finite, 1U);
}

// 버린 목표는 '새 목표가 왔다'로 치지 않는다. 틀린 값만 계속 오면 팔은 멈춰야 한다.
TEST(JointTargetGateTest, RefusedTargetsDoNotKeepTheArmFollowing) {
  JointTargetGate gate(limits_for_the_tests(), every_joint_at(0.0));
  gate.consider(targets({1, 1}, kStart, 0.01), kStart);
  for (int milliseconds_later = 10; milliseconds_later <= 110; milliseconds_later += 10) {
    const nanoseconds now = kStart + milliseconds(milliseconds_later);
    gate.consider(targets({1, 1}, now, 0.01), now);
  }
  EXPECT_EQ(command_of(gate, kStart + milliseconds(110)).state, StateOfTheGate::kHolding);
}

}  // namespace
}  // namespace so101
