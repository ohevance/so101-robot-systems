#include "so101_controllers/joint_target_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/logging.hpp"

namespace so101 {

namespace {

using controller_interface::CallbackReturn;
using controller_interface::InterfaceConfiguration;
using controller_interface::return_type;
using hardware_interface::HW_IF_POSITION;
using hardware_interface::HW_IF_VELOCITY;
using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::nanoseconds;
using std::chrono::steady_clock;

// 상태 인터페이스의 순서: 여섯 관절의 각도, 그다음에 여섯 관절의 속도.
constexpr std::size_t kFirstPosition = 0;
constexpr std::size_t kFirstVelocity = kNumberOfJoints;

constexpr double kDefaultLongestAgeOfTheObservationInSeconds = 0.1;
constexpr double kDefaultLargestLeadOfTheClockInSeconds = 0.02;
constexpr double kDefaultLongestSilenceInSeconds = 0.1;

std::string name_of_the_interface(const std::string& joint, const std::string& kind);
nanoseconds nanoseconds_from(double seconds);
std::uint8_t number_in_the_report(StateOfTheGate state);

}  // namespace

CallbackReturn JointTargetController::on_init() {
  auto_declare<std::vector<std::string>>("joints", std::vector<std::string>());
  auto_declare<std::vector<double>>("largest_speeds_rad_per_s", std::vector<double>());
  auto_declare<double>("longest_age_of_the_observation_s", kDefaultLongestAgeOfTheObservationInSeconds);
  auto_declare<double>("largest_lead_of_the_clock_s", kDefaultLargestLeadOfTheClockInSeconds);
  auto_declare<double>("longest_silence_s", kDefaultLongestSilenceInSeconds);
  return CallbackReturn::SUCCESS;
}

InterfaceConfiguration JointTargetController::command_interface_configuration() const {
  InterfaceConfiguration configuration;
  configuration.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  configuration.names = names_of_the_interfaces(HW_IF_POSITION);
  return configuration;
}

InterfaceConfiguration JointTargetController::state_interface_configuration() const {
  InterfaceConfiguration configuration;
  configuration.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  configuration.names = names_of_the_interfaces(HW_IF_POSITION);
  const std::vector<std::string> velocities = names_of_the_interfaces(HW_IF_VELOCITY);
  configuration.names.insert(configuration.names.end(), velocities.begin(), velocities.end());
  return configuration;
}

CallbackReturn JointTargetController::on_configure(const rclcpp_lifecycle::State& /*previous_state*/) {
  joints_ = get_node()->get_parameter("joints").as_string_array();
  const std::vector<double> speeds = get_node()->get_parameter("largest_speeds_rad_per_s").as_double_array();
  if (joints_.size() != kNumberOfJoints || speeds.size() != kNumberOfJoints) {
    RCLCPP_ERROR(get_node()->get_logger(),
                 "joints와 largest_speeds_rad_per_s에는 값이 %zu개씩 있어야 합니다(지금 %zu개와 %zu개).",
                 kNumberOfJoints,
                 joints_.size(),
                 speeds.size());
    return CallbackReturn::ERROR;
  }
  const bool every_speed_is_positive = std::all_of(speeds.begin(), speeds.end(), [](double speed) {
    return speed > 0.0;
  });
  if (!every_speed_is_positive || get_update_rate() == 0) {
    RCLCPP_ERROR(get_node()->get_logger(), "largest_speeds_rad_per_s와 제어 주기는 0보다 커야 합니다.");
    return CallbackReturn::ERROR;
  }
  for (std::size_t i = 0; i < kNumberOfJoints; i += 1) {
    limits_.largest_steps_in_a_cycle.at(i) = speeds.at(i) / get_update_rate();
  }
  limits_.longest_age_of_the_observation =
      nanoseconds_from(get_node()->get_parameter("longest_age_of_the_observation_s").as_double());
  limits_.largest_lead_of_the_clock =
      nanoseconds_from(get_node()->get_parameter("largest_lead_of_the_clock_s").as_double());
  limits_.longest_silence = nanoseconds_from(get_node()->get_parameter("longest_silence_s").as_double());

  subscription_ = get_node()->create_subscription<JointTargets>(
      "~/targets", rclcpp::SystemDefaultsQoS(), [this](const JointTargets& message) {
        put_into_the_queue(message);
      });
  publisher_ = std::make_unique<realtime_tools::RealtimePublisher<ArmReport>>(
      get_node()->create_publisher<ArmReport>("~/report", rclcpp::SystemDefaultsQoS()));
  return CallbackReturn::SUCCESS;
}

CallbackReturn JointTargetController::on_activate(const rclcpp_lifecycle::State& /*previous_state*/) {
  // 잰 자리가 아니라 모터가 지금 지키고 있는 목표에서 시작한다. 잰 자리에서 시작하면 집게가 물고 있던 것을 놓치고,
  // 무게에 처진 만큼 팔이 더 처진다.
  const std::optional<JointValues> targets = targets_of_the_motors();
  if (!targets.has_value()) {
    RCLCPP_ERROR(get_node()->get_logger(), "모터가 지키고 있는 목표를 드라이버가 적어 두지 않아 켤 수 없습니다.");
    return CallbackReturn::ERROR;
  }
  // 꺼져 있는 동안 쌓인 목표는 버린다.
  ReceivedTargets old_targets = {};
  while (targets_that_came_.pop(old_targets)) {
  }
  gate_ = std::make_unique<JointTargetGate>(limits_, targets.value());
  cycles_since_it_was_activated_ = 0;
  return CallbackReturn::SUCCESS;
}

return_type JointTargetController::update(const rclcpp::Time& time, const rclcpp::Duration& /*period*/) {
  const std::optional<JointValues> positions = measured(kFirstPosition);
  if (!positions.has_value()) {
    return return_type::ERROR;
  }
  const nanoseconds now = steady_clock::now().time_since_epoch();
  consider_what_came(now);
  const CommandOfACycle command = gate_->command_for_the_cycle_at(now, positions.value());
  if (!send_to_the_motors(command)) {
    return return_type::ERROR;
  }
  report(time, command, positions.value());
  return return_type::OK;
}

void JointTargetController::put_into_the_queue(const JointTargets& message) {
  ReceivedTargets received = {};
  received.session = message.session;
  received.sequence = message.sequence;
  received.time_of_the_observation = on_the_steady_clock(message.time_of_the_observation);
  received.positions = message.positions;
  received.stay_where_you_are = message.stay_where_you_are;
  received.stamp_of_the_observation = nanoseconds(rclcpp::Time(message.time_of_the_observation).nanoseconds());
  if (!targets_that_came_.push(received)) {
    RCLCPP_WARN(get_node()->get_logger(), "목표가 제어 주기보다 너무 빨리 와서 하나를 버렸습니다.");
  }
}

nanoseconds JointTargetController::on_the_steady_clock(const rclcpp::Time& time_of_the_sender) const {
  const nanoseconds age = nanoseconds((get_node()->now() - time_of_the_sender).nanoseconds());
  return steady_clock::now().time_since_epoch() - age;
}

std::vector<std::string> JointTargetController::names_of_the_interfaces(const std::string& kind) const {
  std::vector<std::string> names;
  names.reserve(joints_.size());
  for (const std::string& joint : joints_) {
    names.push_back(name_of_the_interface(joint, kind));
  }
  return names;
}

std::optional<JointValues> JointTargetController::measured(std::size_t first_interface) const {
  JointValues values = {};
  for (std::size_t i = 0; i < kNumberOfJoints; i += 1) {
    const std::optional<double> value = state_interfaces_.at(first_interface + i).get_optional();
    if (!value.has_value() || !std::isfinite(value.value())) {
      return std::nullopt;
    }
    values.at(i) = value.value();
  }
  return values;
}

std::optional<JointValues> JointTargetController::targets_of_the_motors() const {
  JointValues targets = {};
  for (std::size_t i = 0; i < kNumberOfJoints; i += 1) {
    const std::optional<double> value = command_interfaces_.at(i).get_optional();
    if (!value.has_value() || !std::isfinite(value.value())) {
      return std::nullopt;
    }
    targets.at(i) = value.value();
  }
  return targets;
}

void JointTargetController::consider_what_came(nanoseconds now) {
  ReceivedTargets received = {};
  while (targets_that_came_.pop(received)) {
    gate_->consider(received, now);
  }
}

bool JointTargetController::send_to_the_motors(const CommandOfACycle& command) {
  bool every_command_was_taken = true;
  for (std::size_t i = 0; i < kNumberOfJoints; i += 1) {
    const bool was_taken = command_interfaces_.at(i).set_value(command.targets.at(i));
    every_command_was_taken = every_command_was_taken && was_taken;
  }
  return every_command_was_taken;
}

void JointTargetController::report(const rclcpp::Time& time,
                                   const CommandOfACycle& command,
                                   const JointValues& positions) {
  const CountsOfTheGate& counts = gate_->counts();
  const ReceivedTargets& last = gate_->last_accepted();
  cycles_since_it_was_activated_ += 1;
  report_.header.stamp = time;
  report_.cycle = cycles_since_it_was_activated_;
  report_.state = number_in_the_report(command.state);
  report_.positions = positions;
  report_.velocities = measured(kFirstVelocity).value_or(JointValues{});
  report_.targets = command.targets;
  report_.destination = gate_->destination();
  report_.time_the_targets_were_sent = get_node()->now();
  report_.session = last.session;
  report_.sequence = last.sequence;
  report_.time_of_the_observation = rclcpp::Time(last.stamp_of_the_observation.count());
  report_.accepted = counts.accepted;
  report_.refused_as_too_old = counts.too_old;
  report_.refused_as_from_the_future = counts.from_the_future;
  report_.refused_as_not_newer = counts.not_newer;
  report_.refused_as_not_finite = counts.not_finite;
  report_.cycles_with_a_limited_step = counts.cycles_with_a_limited_step;
  report_.times_it_stopped_following = counts.times_it_stopped_following;
  // 앞의 보고를 아직 보내는 중이면 이번 것은 거른다. 제어 주기가 기다리지 않게 하려는 것이다.
  static_cast<void>(publisher_->try_publish(report_));
}

namespace {

std::string name_of_the_interface(const std::string& joint, const std::string& kind) {
  return joint + "/" + kind;
}

nanoseconds nanoseconds_from(double seconds) {
  return duration_cast<nanoseconds>(duration<double>(seconds));
}

std::uint8_t number_in_the_report(StateOfTheGate state) {
  switch (state) {
    case StateOfTheGate::kFollowing:
      return so101_interfaces::msg::ArmReport::FOLLOWING;
    case StateOfTheGate::kHolding:
      return so101_interfaces::msg::ArmReport::HOLDING;
    case StateOfTheGate::kWaiting:
      break;
  }
  return so101_interfaces::msg::ArmReport::WAITING;
}

}  // namespace

}  // namespace so101

PLUGINLIB_EXPORT_CLASS(so101::JointTargetController, controller_interface::ControllerInterface)
