#include "so101_controllers/joint_target_gate.hpp"

#include <algorithm>
#include <cmath>

namespace so101 {

namespace {

using std::chrono::nanoseconds;

bool every_value_is_finite(const JointValues& values);

}  // namespace

JointTargetGate::JointTargetGate(const LimitsOfTheGate& limits, const JointValues& starting_targets)
    : limits_(limits), commanded_(starting_targets), destination_(starting_targets) {
}

Verdict JointTargetGate::consider(const ReceivedTargets& received, nanoseconds now) {
  const Verdict verdict = verdict_on(received, now);
  count(verdict);
  if (verdict == Verdict::kAccepted) {
    last_accepted_ = received;
    time_of_the_last_acceptance_ = now;
    state_ = StateOfTheGate::kFollowing;
    should_stand_ = received.stay_where_you_are && !is_standing_;
    if (!received.stay_where_you_are) {
      destination_ = received.positions;
      is_standing_ = false;
    }
  }
  return verdict;
}

CommandOfACycle JointTargetGate::command_for_the_cycle_at(nanoseconds now, const JointValues& measured) {
  stop_if_the_targets_have_ceased(now);
  if (should_stand_) {
    stand_at(measured);
  }
  CommandOfACycle command = {};
  command.state = state_;
  for (std::size_t i = 0; i < kNumberOfJoints; i += 1) {
    const double largest_step = limits_.largest_steps_in_a_cycle.at(i);
    const double wanted_step = destination_.at(i) - commanded_.at(i);
    const double step = std::clamp(wanted_step, -largest_step, largest_step);
    if (step != wanted_step) {
      command.step_was_limited = true;
      commanded_.at(i) += step;
    } else {
      // 더하고 빼면서 생기는 끝자리의 차이가 쌓이지 않게, 닿을 수 있으면 목표 그대로 둔다.
      commanded_.at(i) = destination_.at(i);
    }
  }
  if (command.step_was_limited) {
    counts_.cycles_with_a_limited_step += 1;
  }
  command.targets = commanded_;
  return command;
}

const ReceivedTargets& JointTargetGate::last_accepted() const {
  return last_accepted_;
}

const JointValues& JointTargetGate::destination() const {
  return destination_;
}

const CountsOfTheGate& JointTargetGate::counts() const {
  return counts_;
}

Verdict JointTargetGate::verdict_on(const ReceivedTargets& received, nanoseconds now) const {
  if (!every_value_is_finite(received.positions)) {
    return Verdict::kNotFinite;
  }
  if (!is_newer_than_the_last(received)) {
    return Verdict::kNotNewer;
  }
  const nanoseconds age = now - received.time_of_the_observation;
  if (age > limits_.longest_age_of_the_observation) {
    return Verdict::kTooOld;
  }
  if (age < -limits_.largest_lead_of_the_clock) {
    return Verdict::kFromTheFuture;
  }
  return Verdict::kAccepted;
}

bool JointTargetGate::is_newer_than_the_last(const ReceivedTargets& received) const {
  if (received.session != last_accepted_.session) {
    return received.session > last_accepted_.session;
  }
  return received.sequence > last_accepted_.sequence;
}

void JointTargetGate::count(Verdict verdict) {
  switch (verdict) {
    case Verdict::kAccepted:
      counts_.accepted += 1;
      break;
    case Verdict::kTooOld:
      counts_.too_old += 1;
      break;
    case Verdict::kFromTheFuture:
      counts_.from_the_future += 1;
      break;
    case Verdict::kNotNewer:
      counts_.not_newer += 1;
      break;
    case Verdict::kNotFinite:
      counts_.not_finite += 1;
      break;
  }
}

void JointTargetGate::stop_if_the_targets_have_ceased(nanoseconds now) {
  const bool targets_have_ceased = now - time_of_the_last_acceptance_ > limits_.longest_silence;
  if (state_ != StateOfTheGate::kFollowing || !targets_have_ceased) {
    return;
  }
  should_stand_ = !is_standing_;
  state_ = StateOfTheGate::kHolding;
  counts_.times_it_stopped_following += 1;
}

void JointTargetGate::stand_at(const JointValues& measured) {
  const double grip = commanded_.at(kGripper);
  commanded_ = measured;
  commanded_.at(kGripper) = grip;
  destination_ = commanded_;
  should_stand_ = false;
  is_standing_ = true;
}

namespace {

bool every_value_is_finite(const JointValues& values) {
  return std::all_of(values.begin(), values.end(), [](double value) {
    return std::isfinite(value);
  });
}

}  // namespace

}  // namespace so101
