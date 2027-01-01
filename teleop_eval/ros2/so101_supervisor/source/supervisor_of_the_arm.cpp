#include "so101_supervisor/supervisor_of_the_arm.hpp"

namespace so101 {

namespace {

using diagnostic_msgs::msg::DiagnosticStatus;
using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::milliseconds;
using std::chrono::nanoseconds;
using std::chrono::seconds;
using std::chrono::steady_clock;

constexpr milliseconds kTimeBetweenTwoLooks(20);
constexpr milliseconds kTimeBetweenTwoTellings(500);
constexpr int kMostStepsFailedInARow = 3;
constexpr seconds kRestAfterAFailedStep(1);
constexpr std::size_t kMessagesKept = 10;

nanoseconds steady_now();
std::uint8_t number_in_the_message(StateOfTheSystem state);
std::uint8_t level_in_the_diagnostics(StateOfTheSystem state);

}  // namespace

SupervisorOfTheArm::SupervisorOfTheArm()
    : rclcpp::Node("supervisor_of_the_arm"),
      longest_start_of_the_policy_(duration_from("longest_start_of_the_policy_s")),
      longest_recovery_(duration_from("longest_recovery_s")),
      eyes_(*this, settings_of_the_eyes()),
      hands_(*this),
      every_part_is_well_(duration_from("time_to_be_well_s")),
      limit_of_the_recoveries_(static_cast<std::size_t>(declare_parameter<int>("most_recoveries")),
                               duration_from("recoveries_within_s")),
      time_of_the_last_change_(steady_now()),
      state_publisher_(create_publisher<SupervisorState>("~/state", rclcpp::QoS(1).transient_local())),
      diagnostics_publisher_(
          create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", rclcpp::QoS(kMessagesKept))),
      targets_publisher_(create_publisher<JointTargets>("/arm_controller/targets", rclcpp::QoS(kMessagesKept))) {
  eyes_.when_a_report_comes([this](const ArmReport& report) {
    if (should_take_the_arm_over_) {
      take_the_arm_over(report);
      should_take_the_arm_over_ = false;
    }
  });
  offer_the_services();
  timer_ = create_wall_timer(kTimeBetweenTwoLooks, [this]() {
    look_around();
  });
}

void SupervisorOfTheArm::offer_the_services() {
  driving_service_ = create_service<SetBool>(
      "~/let_the_policy_drive",
      [this](const std::shared_ptr<SetBool::Request>& request, const std::shared_ptr<SetBool::Response>& response) {
        Event event = Event::kRestWasAsked;
        std::string why = "정책을 쉬게 하라고 했다";
        if (request->data) {
          event = Event::kDrivingWasAsked;
          why = "정책에게 팔을 맡기라고 했다";
        }
        response->success = take(event, why, steady_now());
        response->message = std::string(name_of(machine_.state())) + ": " + why_;
      });
  stop_service_ = create_service<Trigger>(
      "~/stop", [this](const std::shared_ptr<Trigger::Request>&, const std::shared_ptr<Trigger::Response>& response) {
        take(Event::kStopWasAsked, "멈추라고 했다", steady_now());
        // 이미 멈춰 있었어도 바라는 대로 된 것이다.
        response->success = machine_.state() == StateOfTheSystem::kStopped;
        response->message = std::string(name_of(machine_.state())) + ": " + why_;
      });
  reset_service_ = create_service<Trigger>(
      "~/reset", [this](const std::shared_ptr<Trigger::Request>&, const std::shared_ptr<Trigger::Response>& response) {
        limit_of_the_recoveries_.forget_all();
        response->success = take(Event::kResetWasAsked, "다시 시작하라고 했다", steady_now());
        response->message = std::string(name_of(machine_.state())) + ": " + why_;
      });
}

void SupervisorOfTheArm::look_around() {
  const nanoseconds now = steady_now();
  eyes_.look_again(machine_.state(), now);
  troubles_ = eyes_.troubles(machine_.state(), now);
  every_part_is_well_.observe(troubles_.empty(), now);
  if (!troubles_.empty()) {
    take(Event::kAPartHasFailed, troubles_.front(), now);
  } else if (every_part_is_well_.has_held(now)) {
    take(Event::kEveryPartIsWell, "모두 멀쩡하다", now);
  }
  give_up_if_there_is_no_hope(now);
  go_one_step_further(now);
  if (now - time_of_the_last_telling_ >= kTimeBetweenTwoTellings) {
    tell_the_state(now);
  }
}

bool SupervisorOfTheArm::take(Event event, const std::string& why, nanoseconds now) {
  const std::optional<StateOfTheSystem> next = machine_.take(event);
  if (!next.has_value()) {
    return false;
  }
  why_ = why;
  time_of_the_last_change_ = now;
  steps_failed_in_a_row_ = 0;
  RCLCPP_INFO(get_logger(), "%s: %s", std::string(name_of(next.value())).c_str(), why.c_str());
  if (next.value() == StateOfTheSystem::kRunning) {
    eyes_.allow_a_silent_start(now, longest_start_of_the_policy_);
    should_take_the_arm_over_ = false;
  } else {
    should_take_the_arm_over_ = true;
  }
  if (next.value() == StateOfTheSystem::kRecovering) {
    recoveries_ += 1;
    limit_of_the_recoveries_.count_one_at(now);
  }
  tell_the_state(now);
  return true;
}

void SupervisorOfTheArm::go_one_step_further(nanoseconds now) {
  const std::optional<OutcomeOfAStep> outcome = hands_.take_the_outcome(now);
  if (outcome.has_value()) {
    if (outcome->is_done) {
      steps_failed_in_a_row_ = 0;
      eyes_.believe_that_it_is_done(outcome->step);
      // 드라이버와 제어기를 새로 켜면 제어기는 누가 팔을 쥐고 있었는지 잊는다. 다시 넘겨받아 앞의 정책을 막는다.
      should_take_the_arm_over_ = should_take_the_arm_over_ || outcome->step == Step::kActivateTheControllers;
    } else {
      steps_failed_in_a_row_ += 1;
      time_of_the_next_step_ = now + kRestAfterAFailedStep;
      RCLCPP_WARN(get_logger(), "하지 못했다: %s", words_about(outcome->step).c_str());
    }
  }
  if (hands_.is_busy() || now < time_of_the_next_step_) {
    return;
  }
  const Step step = next_step(eyes_.seen(), machine_.state());
  if (step != Step::kNothing && hands_.begin(step, now)) {
    RCLCPP_INFO(get_logger(), "한다: %s", words_about(step).c_str());
  }
}

void SupervisorOfTheArm::give_up_if_there_is_no_hope(nanoseconds now) {
  const bool is_recovering =
      machine_.state() == StateOfTheSystem::kRecovering || machine_.state() == StateOfTheSystem::kStarting;
  if (!is_recovering) {
    return;
  }
  if (limit_of_the_recoveries_.is_exceeded()) {
    take(Event::kRecoveryGaveUp, "고장이 너무 자주 난다. 마지막 것: " + why_, now);
  } else if (steps_failed_in_a_row_ >= kMostStepsFailedInARow) {
    take(Event::kRecoveryGaveUp, "되살리는 일이 세 번 이어서 되지 않았다. 처음 까닭: " + why_, now);
  } else if (now - time_of_the_last_change_ > longest_recovery_) {
    take(Event::kRecoveryGaveUp, "정한 시간 안에 되살아나지 않았다. 처음 까닭: " + why_, now);
  }
}

void SupervisorOfTheArm::take_the_arm_over(const ArmReport& report) {
  JointTargets message;
  message.header.stamp = now();
  message.session = static_cast<std::uint64_t>(now().nanoseconds());
  message.sequence = 1;
  message.time_of_the_observation = message.header.stamp;
  message.positions = report.targets;
  message.stay_where_you_are = true;
  targets_publisher_->publish(message);
}

void SupervisorOfTheArm::tell_the_state(nanoseconds now) {
  time_of_the_last_telling_ = now;
  SupervisorState message;
  message.header.stamp = get_clock()->now();
  message.state = number_in_the_message(machine_.state());
  message.why = why_;
  message.seconds_in_this_state = duration<double>(now - time_of_the_last_change_).count();
  message.troubles = troubles_;
  message.recoveries = recoveries_;
  state_publisher_->publish(message);

  DiagnosticStatus status;
  status.name = "so101: 시스템 전체";
  status.hardware_id = "so101";
  status.level = level_in_the_diagnostics(machine_.state());
  status.message = std::string(name_of(machine_.state())) + ": " + why_;
  for (std::size_t i = 0; i < troubles_.size(); i += 1) {
    diagnostic_msgs::msg::KeyValue trouble;
    trouble.key = "trouble " + std::to_string(i + 1);
    trouble.value = troubles_.at(i);
    status.values.push_back(trouble);
  }
  diagnostic_msgs::msg::DiagnosticArray diagnostics;
  diagnostics.header = message.header;
  diagnostics.status.push_back(status);
  diagnostics_publisher_->publish(diagnostics);
}

nanoseconds SupervisorOfTheArm::duration_from(const std::string& name_of_the_seconds) {
  return duration_cast<nanoseconds>(duration<double>(declare_parameter<double>(name_of_the_seconds)));
}

SettingsOfTheEyes SupervisorOfTheArm::settings_of_the_eyes() {
  SettingsOfTheEyes settings = {};
  settings.longest_silence_of_a_camera = duration_from("longest_silence_of_a_camera_s");
  settings.longest_silence_of_the_arm = duration_from("longest_silence_of_the_arm_s");
  settings.longest_silence_of_the_policy = duration_from("longest_silence_of_the_policy_s");
  settings.motors.hottest_celsius = declare_parameter<double>("hottest_celsius");
  settings.motors.cool_enough_celsius = declare_parameter<double>("cool_enough_celsius");
  settings.motors.lowest_volts = declare_parameter<double>("lowest_volts");
  return settings;
}

namespace {

nanoseconds steady_now() {
  return steady_clock::now().time_since_epoch();
}

std::uint8_t number_in_the_message(StateOfTheSystem state) {
  using so101_interfaces::msg::SupervisorState;
  switch (state) {
    case StateOfTheSystem::kStarting:
      return SupervisorState::STARTING;
    case StateOfTheSystem::kReady:
      return SupervisorState::READY;
    case StateOfTheSystem::kRunning:
      return SupervisorState::RUNNING;
    case StateOfTheSystem::kRecovering:
      return SupervisorState::RECOVERING;
    case StateOfTheSystem::kStopped:
      break;
  }
  return SupervisorState::STOPPED;
}

std::uint8_t level_in_the_diagnostics(StateOfTheSystem state) {
  switch (state) {
    case StateOfTheSystem::kReady:
    case StateOfTheSystem::kRunning:
      return DiagnosticStatus::OK;
    case StateOfTheSystem::kStarting:
    case StateOfTheSystem::kRecovering:
      return DiagnosticStatus::WARN;
    case StateOfTheSystem::kStopped:
      break;
  }
  return DiagnosticStatus::ERROR;
}

}  // namespace

}  // namespace so101

int main(int number_of_arguments, char** arguments) {
  rclcpp::init(number_of_arguments, arguments);
  rclcpp::spin(std::make_shared<so101::SupervisorOfTheArm>());
  rclcpp::shutdown();
  return 0;
}
