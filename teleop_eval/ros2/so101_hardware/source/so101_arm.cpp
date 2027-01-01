#include "so101_hardware/so101_arm.hpp"

#include <algorithm>
#include <chrono>
#include <system_error>
#include <thread>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/logging.hpp"

namespace so101 {

namespace {

using hardware_interface::CallbackReturn;
using hardware_interface::return_type;
using motor_bus::OutcomeOfATransfer;
using motor_bus::PresentStateOfAMotor;
using std::chrono::steady_clock;

constexpr std::chrono::milliseconds kTimeBetweenTwoTriesToOpen(100);
constexpr int kTriesToHearEveryMotor = 5;
// 보정할 때 손으로 정한 끝에서 이만큼(4.4도)은 벗어나 있을 수 있다. 더 벗어나 있으면 이 팔의 보정 값이 아닐 수 있다.
constexpr int kTicksAllowedBeyondTheEnds = 50;
constexpr double kThousandthsInOne = 1000.0;
constexpr int kTorqueOn = 1;
constexpr int kTorqueOff = 0;

constexpr const char* kLoad = "load";
constexpr const char* kVoltage = "voltage";
constexpr const char* kTemperature = "temperature";
constexpr const char* kAlarms = "alarms";

}  // namespace

CallbackReturn So101Arm::on_init(const hardware_interface::HardwareComponentInterfaceParams& params) {
  const CallbackReturn outcome_of_the_base = hardware_interface::SystemInterface::on_init(params);
  if (outcome_of_the_base != CallbackReturn::SUCCESS) {
    return outcome_of_the_base;
  }
  try {
    plan_ = plan_from(params.hardware_info);
  } catch (const std::invalid_argument& failure) {
    RCLCPP_ERROR(get_logger(), "팔의 설정을 읽지 못했습니다: %s", failure.what());
    return CallbackReturn::ERROR;
  }
  const std::size_t number_of_joints = plan_.joints.size();
  states_.resize(number_of_joints);
  positions_in_ticks_.assign(number_of_joints, 0);
  cycles_without_an_answer_.assign(number_of_joints, 0);
  for (const JointOnTheBus& joint : plan_.joints) {
    goals_in_ticks_.push_back({joint.id_of_the_motor, 0});
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn So101Arm::on_configure(const rclcpp_lifecycle::State& /*previous_state*/) {
  find_the_places_of_the_values();
  bus_ = bus_opened_in_time();
  if (bus_ == nullptr) {
    return CallbackReturn::FAILURE;
  }
  for (const JointOnTheBus& joint : plan_.joints) {
    if (!motor_is_as_expected(joint)) {
      bus_.reset();
      return CallbackReturn::FAILURE;
    }
  }
  if (!every_motor_tells_its_place()) {
    bus_.reset();
    return CallbackReturn::FAILURE;
  }
  RCLCPP_INFO(get_logger(), "%s의 모터 %zu대가 모두 답합니다.", plan_.port.c_str(), plan_.joints.size());
  return CallbackReturn::SUCCESS;
}

CallbackReturn So101Arm::on_activate(const rclcpp_lifecycle::State& /*previous_state*/) {
  if (!every_motor_tells_its_place()) {
    return CallbackReturn::ERROR;
  }
  for (std::size_t i = 0; i < plan_.joints.size(); i += 1) {
    if (!is_where_the_calibration_allows(i)) {
      return CallbackReturn::ERROR;
    }
  }
  if (!hold_without_a_jerk()) {
    RCLCPP_ERROR(get_logger(), "모터에 힘을 주지 못했습니다.");
    return CallbackReturn::ERROR;
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn So101Arm::on_deactivate(const rclcpp_lifecycle::State& /*previous_state*/) {
  // 힘을 빼면 팔이 제 무게에 떨어진다. 그러라고 적어 두었을 때만 뺀다.
  if (plan_.goes_limp_when_deactivated) {
    switch_the_torque(false);
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn So101Arm::on_cleanup(const rclcpp_lifecycle::State& /*previous_state*/) {
  bus_.reset();
  return CallbackReturn::SUCCESS;
}

CallbackReturn So101Arm::on_error(const rclcpp_lifecycle::State& /*previous_state*/) {
  // 포트를 닫아 두어야 케이블을 다시 꽂았을 때 새로 열 수 있다. SUCCESS를 돌려주면 configure부터 다시 할 수 있다.
  bus_.reset();
  RCLCPP_WARN(get_logger(), "모터 버스를 닫았습니다. 모터는 마지막 목표에 머뭅니다. 다시 configure하면 이어서 씁니다.");
  return CallbackReturn::SUCCESS;
}

return_type So101Arm::read(const rclcpp::Time& /*time*/, const rclcpp::Duration& /*period*/) {
  if (bus_ == nullptr) {
    return return_type::ERROR;
  }
  const OutcomeOfATransfer outcome = bus_->read_the_present_states(states_);
  if (outcome == OutcomeOfATransfer::kPortIsGone) {
    RCLCPP_ERROR(get_logger(), "포트가 없어졌습니다: %s. 케이블이 빠졌을 수 있습니다.", plan_.port.c_str());
    return return_type::ERROR;
  }
  show_the_motors_that_answered();
  if (some_motor_has_been_silent_for_too_long()) {
    return return_type::ERROR;
  }
  return return_type::OK;
}

return_type So101Arm::write(const rclcpp::Time& /*time*/, const rclcpp::Duration& /*period*/) {
  if (bus_ == nullptr) {
    return return_type::ERROR;
  }
  for (std::size_t i = 0; i < places_.size(); i += 1) {
    double angle_in_radians = 0.0;
    if (!get_command(places_.at(i).goal, angle_in_radians, false)) {
      continue;
    }
    const std::optional<int> goal = plan_.joints.at(i).calibration.goal_in_ticks(angle_in_radians);
    // 각도가 숫자가 아니면 앞의 목표를 그대로 둔다.
    if (goal.has_value()) {
      goals_in_ticks_.at(i).value = goal.value();
    }
  }
  if (bus_->write_the_goal_positions(goals_in_ticks_) != OutcomeOfATransfer::kDone) {
    RCLCPP_ERROR(get_logger(), "목표를 보내지 못했습니다: %s", plan_.port.c_str());
    return return_type::ERROR;
  }
  return return_type::OK;
}

void So101Arm::find_the_places_of_the_values() {
  places_.clear();
  for (const JointOnTheBus& joint : plan_.joints) {
    const std::string prefix = joint.name + "/";
    PlacesOfAJoint places;
    places.position = get_state_interface_handle(prefix + hardware_interface::HW_IF_POSITION);
    places.velocity = get_state_interface_handle(prefix + hardware_interface::HW_IF_VELOCITY);
    places.load = get_state_interface_handle(prefix + kLoad);
    places.voltage = get_state_interface_handle(prefix + kVoltage);
    places.temperature = get_state_interface_handle(prefix + kTemperature);
    places.alarms = get_state_interface_handle(prefix + kAlarms);
    places.goal = get_command_interface_handle(prefix + hardware_interface::HW_IF_POSITION);
    places_.push_back(places);
  }
}

std::unique_ptr<motor_bus::MotorBus> So101Arm::bus_opened_in_time() const {
  motor_bus::PlanOfTheBus plan_of_the_bus = {};
  plan_of_the_bus.path_of_the_port = plan_.port;
  plan_of_the_bus.longest_wait_for_the_answers = plan_.longest_wait_for_the_answers;
  for (const JointOnTheBus& joint : plan_.joints) {
    plan_of_the_bus.ids_of_the_motors.push_back(joint.id_of_the_motor);
  }
  const steady_clock::time_point deadline = steady_clock::now() + plan_.longest_wait_for_the_port;
  while (true) {
    try {
      return std::make_unique<motor_bus::MotorBus>(plan_of_the_bus);
    } catch (const std::system_error& failure) {
      if (steady_clock::now() >= deadline) {
        RCLCPP_ERROR(get_logger(), "모터 버스를 열지 못했습니다: %s", failure.what());
        return nullptr;
      }
    }
    std::this_thread::sleep_for(kTimeBetweenTwoTriesToOpen);
  }
}

bool So101Arm::motor_is_as_expected(const JointOnTheBus& joint) {
  const std::optional<int> model = bus_->read_a_register(joint.id_of_the_motor, motor_bus::kModelNumber);
  if (!model.has_value()) {
    RCLCPP_ERROR(get_logger(), "%s의 모터(%d번)가 답하지 않습니다.", joint.name.c_str(), joint.id_of_the_motor);
    return false;
  }
  if (model.value() != motor_bus::kModelNumberOfTheSts3215) {
    RCLCPP_ERROR(get_logger(),
                 "%s의 모터(%d번)는 STS3215가 아닙니다(모델 번호 %d).",
                 joint.name.c_str(),
                 joint.id_of_the_motor,
                 model.value());
    return false;
  }
  const std::optional<int> mode = bus_->read_a_register(joint.id_of_the_motor, motor_bus::kOperatingMode);
  if (mode != motor_bus::kOperatingModeForPositions) {
    RCLCPP_ERROR(
        get_logger(), "%s의 모터(%d번)가 위치 제어로 되어 있지 않습니다.", joint.name.c_str(), joint.id_of_the_motor);
    return false;
  }
  return true;
}

bool So101Arm::every_motor_tells_its_place() {
  for (int i = 0; i < kTriesToHearEveryMotor; i += 1) {
    const OutcomeOfATransfer outcome = bus_->read_the_present_states(states_);
    show_the_motors_that_answered();
    if (outcome == OutcomeOfATransfer::kDone) {
      return true;
    }
  }
  RCLCPP_ERROR(get_logger(), "모터 여섯 대의 자리를 한 번에 읽지 못했습니다(%d번 물음).", kTriesToHearEveryMotor);
  return false;
}

bool So101Arm::is_where_the_calibration_allows(std::size_t number_of_the_joint) const {
  const JointOnTheBus& joint = plan_.joints.at(number_of_the_joint);
  const motor_bus::ValuesOfACalibration& ends = joint.calibration.values();
  const int position = positions_in_ticks_.at(number_of_the_joint);
  const bool is_allowed = position >= ends.lowest_ticks - kTicksAllowedBeyondTheEnds &&
                          position <= ends.highest_ticks + kTicksAllowedBeyondTheEnds;
  if (!is_allowed) {
    RCLCPP_ERROR(get_logger(),
                 "%s이(가) 보정한 범위의 밖에 있습니다(눈금 %d, 범위 %d에서 %d). 이 팔의 보정 값인지 확인하십시오.",
                 joint.name.c_str(),
                 position,
                 ends.lowest_ticks,
                 ends.highest_ticks);
  }
  return is_allowed;
}

bool So101Arm::hold_without_a_jerk() {
  for (std::size_t i = 0; i < places_.size(); i += 1) {
    const std::optional<int> goal = goal_that_changes_nothing(i);
    if (!goal.has_value()) {
      return false;
    }
    goals_in_ticks_.at(i).value = goal.value();
    const double angle = plan_.joints.at(i).calibration.angle_in_radians(goal.value());
    if (!set_command(places_.at(i).goal, angle, true)) {
      return false;
    }
  }
  if (bus_->write_the_goal_positions(goals_in_ticks_) != OutcomeOfATransfer::kDone) {
    return false;
  }
  switch_the_torque(true);
  return std::all_of(plan_.joints.begin(), plan_.joints.end(), [this](const JointOnTheBus& joint) {
    return bus_->read_a_register(joint.id_of_the_motor, motor_bus::kTorqueEnable) == kTorqueOn;
  });
}

std::optional<int> So101Arm::goal_that_changes_nothing(std::size_t number_of_the_joint) {
  const std::uint8_t motor = plan_.joints.at(number_of_the_joint).id_of_the_motor;
  const std::optional<int> torque = bus_->read_a_register(motor, motor_bus::kTorqueEnable);
  if (!torque.has_value()) {
    return std::nullopt;
  }
  if (torque.value() == kTorqueOn) {
    // 집게가 무엇을 물고 있으면 목표와 잰 자리가 다르다. 잰 자리를 목표로 주면 무는 힘이 없어져 놓친다.
    return bus_->read_a_register(motor, motor_bus::kGoalPosition);
  }
  return positions_in_ticks_.at(number_of_the_joint);
}

void So101Arm::switch_the_torque(bool should_hold) {
  int torque = kTorqueOff;
  if (should_hold) {
    torque = kTorqueOn;
  }
  for (const JointOnTheBus& joint : plan_.joints) {
    if (!bus_->write_a_register({joint.id_of_the_motor, torque}, motor_bus::kTorqueEnable)) {
      RCLCPP_ERROR(get_logger(), "%s의 힘을 바꾸지 못했습니다(%d).", joint.name.c_str(), torque);
    }
  }
}

void So101Arm::show_the_motors_that_answered() {
  for (std::size_t i = 0; i < states_.size(); i += 1) {
    const std::optional<PresentStateOfAMotor>& state = states_.at(i);
    if (state.has_value()) {
      show(i, state.value());
      cycles_without_an_answer_.at(i) = 0;
    } else {
      cycles_without_an_answer_.at(i) += 1;
    }
  }
}

void So101Arm::show(std::size_t number_of_the_joint, const PresentStateOfAMotor& state) {
  positions_in_ticks_.at(number_of_the_joint) = state.position_in_ticks;
  const motor_bus::CalibrationOfAMotor& calibration = plan_.joints.at(number_of_the_joint).calibration;
  const PlacesOfAJoint& places = places_.at(number_of_the_joint);
  // 값을 읽는 쪽이 마침 같은 자리를 잡고 있으면 이번에는 건너뛴다. 다음 주기(10ms 뒤)에 다시 쓴다.
  constexpr bool kDoNotWait = false;
  static_cast<void>(set_state(places.position, calibration.angle_in_radians(state.position_in_ticks), kDoNotWait));
  static_cast<void>(
      set_state(places.velocity, calibration.speed_in_radians_per_second(state.speed_in_ticks_per_second), kDoNotWait));
  static_cast<void>(set_state(places.load, state.load_in_thousandths / kThousandthsInOne, kDoNotWait));
  static_cast<void>(set_state(places.voltage, state.voltage_in_volts, kDoNotWait));
  static_cast<void>(set_state(places.temperature, static_cast<double>(state.temperature_in_celsius), kDoNotWait));
  static_cast<void>(set_state(places.alarms, static_cast<double>(state.alarms), kDoNotWait));
}

bool So101Arm::some_motor_has_been_silent_for_too_long() const {
  for (std::size_t i = 0; i < cycles_without_an_answer_.size(); i += 1) {
    if (cycles_without_an_answer_.at(i) > plan_.most_cycles_without_an_answer) {
      RCLCPP_ERROR(get_logger(),
                   "%s의 모터(%d번)가 %d주기 동안 답하지 않았습니다.",
                   plan_.joints.at(i).name.c_str(),
                   plan_.joints.at(i).id_of_the_motor,
                   cycles_without_an_answer_.at(i));
      return true;
    }
  }
  return false;
}

}  // namespace so101

PLUGINLIB_EXPORT_CLASS(so101::So101Arm, hardware_interface::SystemInterface)
