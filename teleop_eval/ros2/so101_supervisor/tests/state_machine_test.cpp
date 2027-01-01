#include "so101_supervisor/state_machine.hpp"

#include <gtest/gtest.h>

#include <set>
#include <utility>

namespace so101 {
namespace {

constexpr std::array<StateOfTheSystem, 5> kEveryState = {StateOfTheSystem::kStarting,
                                                         StateOfTheSystem::kReady,
                                                         StateOfTheSystem::kRunning,
                                                         StateOfTheSystem::kRecovering,
                                                         StateOfTheSystem::kStopped};
constexpr std::array<Event, 7> kEveryEvent = {Event::kEveryPartIsWell,
                                              Event::kAPartHasFailed,
                                              Event::kRecoveryGaveUp,
                                              Event::kDrivingWasAsked,
                                              Event::kRestWasAsked,
                                              Event::kStopWasAsked,
                                              Event::kResetWasAsked};

// 처음 상태에서 그 상태까지 가는 길. 상태를 밖에서 정해 줄 수는 없다.
StateMachine machine_in(StateOfTheSystem state) {
  StateMachine machine;
  if (state == StateOfTheSystem::kStarting) {
    return machine;
  }
  if (state == StateOfTheSystem::kStopped) {
    machine.take(Event::kStopWasAsked);
    return machine;
  }
  machine.take(Event::kEveryPartIsWell);
  if (state == StateOfTheSystem::kRunning) {
    machine.take(Event::kDrivingWasAsked);
  } else if (state == StateOfTheSystem::kRecovering) {
    machine.take(Event::kAPartHasFailed);
  }
  return machine;
}

TEST(StateMachine, EveryStateCanBeReached) {
  for (const StateOfTheSystem state : kEveryState) {
    EXPECT_EQ(machine_in(state).state(), state) << name_of(state);
  }
}

// 상태 다섯과 일 일곱의 짝 35개를 모두 본다. 표에 있는 13개만 상태를 바꾸고, 나머지 22개는 그대로 둔다.
TEST(StateMachine, OnlyTheTransitionsInTheTableChangeTheState) {
  std::size_t number_of_changes = 0;
  for (const StateOfTheSystem state : kEveryState) {
    for (const Event event : kEveryEvent) {
      StateMachine machine = machine_in(state);
      const std::optional<StateOfTheSystem> next = machine.take(event);
      if (next.has_value()) {
        number_of_changes += 1;
        EXPECT_EQ(machine.state(), next.value());
      } else {
        EXPECT_EQ(machine.state(), state);
      }
    }
  }
  EXPECT_EQ(number_of_changes, kWaysToChange.size());
}

TEST(StateMachine, NoPairOfStateAndEventIsWrittenTwice) {
  std::set<std::pair<StateOfTheSystem, Event>> pairs;
  for (const WayToChange& way : kWaysToChange) {
    EXPECT_TRUE(pairs.insert({way.from, way.event}).second);
  }
}

TEST(StateMachine, AStopWorksFromEveryStateThatIsNotStopped) {
  for (const StateOfTheSystem state : kEveryState) {
    StateMachine machine = machine_in(state);
    machine.take(Event::kStopWasAsked);
    EXPECT_EQ(machine.state(), StateOfTheSystem::kStopped) << name_of(state);
  }
}

// 고장 난 뒤에는 누가 시키지 않는 한 다시 움직이지 않는다.
TEST(StateMachine, NothingMovesByItselfAfterARecovery) {
  StateMachine machine = machine_in(StateOfTheSystem::kRunning);
  machine.take(Event::kAPartHasFailed);
  machine.take(Event::kEveryPartIsWell);
  EXPECT_EQ(machine.state(), StateOfTheSystem::kReady);
}

TEST(StateMachine, DrivingIsRefusedWhileSomethingIsWrong) {
  for (const StateOfTheSystem state :
       {StateOfTheSystem::kStarting, StateOfTheSystem::kRecovering, StateOfTheSystem::kStopped}) {
    StateMachine machine = machine_in(state);
    EXPECT_FALSE(machine.take(Event::kDrivingWasAsked).has_value()) << name_of(state);
  }
}

TEST(StateMachine, OnlyAResetLeavesTheStop) {
  for (const Event event : kEveryEvent) {
    StateMachine machine = machine_in(StateOfTheSystem::kStopped);
    EXPECT_EQ(machine.take(event).has_value(), event == Event::kResetWasAsked);
  }
}

}  // namespace
}  // namespace so101
