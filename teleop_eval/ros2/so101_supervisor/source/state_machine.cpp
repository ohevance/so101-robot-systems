#include "so101_supervisor/state_machine.hpp"

#include <algorithm>

namespace so101 {

StateOfTheSystem StateMachine::state() const {
  return state_;
}

std::optional<StateOfTheSystem> StateMachine::take(Event event) {
  const auto* const found = std::find_if(kWaysToChange.begin(), kWaysToChange.end(), [&](const WayToChange& way) {
    return way.from == state_ && way.event == event;
  });
  if (found == kWaysToChange.end()) {
    return std::nullopt;
  }
  state_ = found->next;
  return state_;
}

std::string_view name_of(StateOfTheSystem state) {
  switch (state) {
    case StateOfTheSystem::kStarting:
      return "켜는 중";
    case StateOfTheSystem::kReady:
      return "준비됨";
    case StateOfTheSystem::kRunning:
      return "정책이 움직이는 중";
    case StateOfTheSystem::kRecovering:
      return "되살리는 중";
    case StateOfTheSystem::kStopped:
      break;
  }
  return "멈춤";
}

}  // namespace so101
