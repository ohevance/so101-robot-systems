#include "so101_supervisor/plan_of_the_recovery.hpp"

namespace so101 {

using std::chrono::nanoseconds;

Step next_step(const WhatIsSeen& seen, StateOfTheSystem state) {
  const bool policy_should_drive = state == StateOfTheSystem::kRunning;
  // 멈추는 일이 먼저다. 되살리는 동안 정책이 깨어 있으면, 고쳐진 순간에 팔이 저절로 움직인다.
  if (!policy_should_drive && seen.policy == StageOfLife::kActive) {
    return Step::kLetThePolicyRest;
  }
  if (state == StateOfTheSystem::kStopped) {
    // 사람이 풀기 전에는 아무것도 다시 켜지 않는다.
    return Step::kNothing;
  }
  switch (seen.driver) {
    case StageOfLife::kUnconfigured:
      return Step::kConfigureTheDriver;
    case StageOfLife::kInactive:
      return Step::kActivateTheDriver;
    case StageOfLife::kActive:
      // 불러오고 준비하는 일은 켤 때 launch의 spawner가 한다. 여기서는 준비된 것을 켜기만 한다.
      if (seen.controllers == StageOfLife::kInactive) {
        return Step::kActivateTheControllers;
      }
      break;
    case StageOfLife::kGone:
      // 제어하는 프로세스가 없다. 여기서 켤 수 있는 것이 아니다. 정책은 준비해 둔다.
      break;
  }
  if (seen.policy == StageOfLife::kUnconfigured) {
    return Step::kConfigureThePolicy;
  }
  if (policy_should_drive && seen.policy == StageOfLife::kInactive) {
    return Step::kWakeThePolicy;
  }
  return Step::kNothing;
}

WhatIsSeen after(Step step, WhatIsSeen seen) {
  switch (step) {
    case Step::kLetThePolicyRest:
    case Step::kConfigureThePolicy:
      seen.policy = StageOfLife::kInactive;
      break;
    case Step::kWakeThePolicy:
      seen.policy = StageOfLife::kActive;
      break;
    case Step::kConfigureTheDriver:
      seen.driver = StageOfLife::kInactive;
      break;
    case Step::kActivateTheDriver:
      seen.driver = StageOfLife::kActive;
      break;
    case Step::kActivateTheControllers:
      seen.controllers = StageOfLife::kActive;
      break;
    case Step::kNothing:
      break;
  }
  return seen;
}

LimitOfTheRecoveries::LimitOfTheRecoveries(std::size_t most_recoveries, nanoseconds within)
    : most_recoveries_(most_recoveries), within_(within) {
}

void LimitOfTheRecoveries::count_one_at(nanoseconds now) {
  times_.push_back(now);
  while (now - times_.front() > within_) {
    times_.pop_front();
  }
}

bool LimitOfTheRecoveries::is_exceeded() const {
  return times_.size() > most_recoveries_;
}

void LimitOfTheRecoveries::forget_all() {
  times_.clear();
}

}  // namespace so101
