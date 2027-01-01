#include "so101_supervisor/eyes_on_the_parts.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include "lifecycle_msgs/msg/state.hpp"

namespace so101 {

namespace {

using std::chrono::milliseconds;
using std::chrono::nanoseconds;
using std::chrono::steady_clock;

constexpr const char* kDriver = "so101_arm";
constexpr const char* kArmController = "arm_controller";
constexpr const char* kStateBroadcaster = "joint_state_broadcaster";
// 1초에 100번 오는 것을 50번만 본다. 둘러보는 것도 50번이라 더 자주 보아도 쓸 데가 없다.
constexpr milliseconds kTimeBetweenTwoLooksAtTheMotors(20);

nanoseconds steady_now();
StageOfLife stage_from(std::uint8_t id_of_the_state);
StageOfLife stage_from(const std::string& name_of_the_state);
double value_of(const control_msgs::msg::InterfaceValue& values, const std::string& name);

}  // namespace

EyesOnTheParts::EyesOnTheParts(rclcpp::Node& node, const SettingsOfTheEyes& settings)
    : top_camera_(settings.longest_silence_of_a_camera),
      wrist_camera_(settings.longest_silence_of_a_camera),
      arm_(settings.longest_silence_of_the_arm),
      policy_drives_(settings.longest_silence_of_the_policy),
      motors_(settings.motors),
      question_about_the_driver_(
          node,
          "/controller_manager/list_hardware_components",
          [this](const ListHardwareComponents::Response& answer) {
            driver_ = StageOfLife::kGone;
            for (const controller_manager_msgs::msg::HardwareComponentState& component : answer.component) {
              if (component.name == kDriver) {
                driver_ = stage_from(component.state.id);
              }
            }
          },
          [this]() {
            driver_ = StageOfLife::kGone;
          }),
      question_about_the_controllers_(
          node,
          "/controller_manager/list_controllers",
          [this](const ListControllers::Response& answer) {
            // 둘 가운데 덜 켜진 쪽을 본다. 아직 불러오지 않은 것이 있으면 kGone이다.
            StageOfLife arm_controller = StageOfLife::kGone;
            StageOfLife state_broadcaster = StageOfLife::kGone;
            for (const controller_manager_msgs::msg::ControllerState& controller : answer.controller) {
              if (controller.name == kArmController) {
                arm_controller = stage_from(controller.state);
              } else if (controller.name == kStateBroadcaster) {
                state_broadcaster = stage_from(controller.state);
              }
            }
            controllers_ = std::min(arm_controller, state_broadcaster);
          },
          [this]() {
            controllers_ = StageOfLife::kGone;
          }),
      question_about_the_policy_(
          node,
          "/inference_of_the_policy/get_state",
          [this](const GetState::Response& answer) {
            policy_ = stage_from(answer.current_state.id);
          },
          [this]() {
            policy_ = StageOfLife::kGone;
          }) {
  // 그림은 크다. 함께 나오는 작은 메시지(camera_info)만 받아 그림이 오고 있는지 안다.
  top_camera_subscription_ = node.create_subscription<sensor_msgs::msg::CameraInfo>(
      "/cameras/top/camera_info", rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::CameraInfo&) {
        top_camera_.beat(steady_now());
      });
  wrist_camera_subscription_ = node.create_subscription<sensor_msgs::msg::CameraInfo>(
      "/cameras/wrist/camera_info", rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::CameraInfo&) {
        wrist_camera_.beat(steady_now());
      });
  report_subscription_ = node.create_subscription<ArmReport>(
      "/arm_controller/report", rclcpp::SensorDataQoS(), [this](const ArmReport& report) {
        look_at_the_report(report);
      });
  motors_subscription_ = node.create_subscription<DynamicJointState>(
      "/dynamic_joint_states", rclcpp::SensorDataQoS(), [this](const DynamicJointState& motors) {
        look_at_the_motors(motors);
      });
}

void EyesOnTheParts::look_again(StateOfTheSystem state, nanoseconds now) {
  question_about_the_policy_.ask_if_it_is_time(now);
  // 정책이 움직이는 동안 보고가 오고 있으면 드라이버와 제어기는 켜져 있는 것이다. 제어하는 프로그램을 물음으로
  // 붙잡지 않는다.
  if (state == StateOfTheSystem::kRunning && arm_.is_alive(now)) {
    driver_ = StageOfLife::kActive;
    controllers_ = StageOfLife::kActive;
    return;
  }
  question_about_the_driver_.ask_if_it_is_time(now);
  question_about_the_controllers_.ask_if_it_is_time(now);
}

void EyesOnTheParts::believe_that_it_is_done(Step step) {
  const WhatIsSeen now_seen = after(step, seen());
  driver_ = now_seen.driver;
  controllers_ = now_seen.controllers;
  policy_ = now_seen.policy;
  // 바뀌기 전에 물은 것의 답은 옛것이다.
  question_about_the_driver_.take_back();
  question_about_the_controllers_.take_back();
  question_about_the_policy_.take_back();
}

void EyesOnTheParts::allow_a_silent_start(nanoseconds now, nanoseconds longest_start) {
  policy_drives_.beat(now + longest_start);
}

void EyesOnTheParts::when_a_report_comes(std::function<void(const ArmReport&)> what_to_do) {
  what_to_do_with_a_report_ = std::move(what_to_do);
}

WhatIsSeen EyesOnTheParts::seen() const {
  return {driver_, controllers_, policy_};
}

std::vector<std::string> EyesOnTheParts::troubles(StateOfTheSystem state, nanoseconds now) const {
  std::vector<std::string> troubles;
  if (!top_camera_.is_alive(now)) {
    troubles.emplace_back("위쪽 카메라의 그림이 오지 않는다");
  }
  if (!wrist_camera_.is_alive(now)) {
    troubles.emplace_back("손목 카메라의 그림이 오지 않는다");
  }
  add_the_troubles_of_the_arm(now, troubles);
  add_the_troubles_of_the_policy(state, now, troubles);
  return troubles;
}

void EyesOnTheParts::add_the_troubles_of_the_arm(nanoseconds now, std::vector<std::string>& troubles) const {
  if (driver_ == StageOfLife::kGone) {
    troubles.emplace_back("제어하는 프로그램이 없다");
  } else if (driver_ != StageOfLife::kActive) {
    troubles.emplace_back("모터 버스가 끊겼다");
  } else if (controllers_ != StageOfLife::kActive) {
    troubles.emplace_back("제어기가 꺼져 있다");
  } else if (!arm_.is_alive(now)) {
    troubles.emplace_back("팔의 보고가 오지 않는다");
  } else if (motors_.why_not().has_value()) {
    troubles.push_back(motors_.why_not().value());
  }
}

void EyesOnTheParts::add_the_troubles_of_the_policy(StateOfTheSystem state,
                                                    nanoseconds now,
                                                    std::vector<std::string>& troubles) const {
  if (state == StateOfTheSystem::kRunning) {
    // 움직이는 동안에는 노드의 상태가 아니라 하는 일을 본다. 살아 있어도 목표를 내지 않으면 고장이다.
    if (!policy_drives_.is_alive(now)) {
      troubles.emplace_back("정책의 목표가 오지 않는다");
    }
  } else if (policy_ == StageOfLife::kGone) {
    troubles.emplace_back("추론 노드가 답하지 않는다");
  } else if (policy_ == StageOfLife::kUnconfigured) {
    troubles.emplace_back("정책이 아직 준비되지 않았다");
  }
}

void EyesOnTheParts::look_at_the_motors(const DynamicJointState& motors) {
  const nanoseconds now = steady_now();
  if (now - time_of_the_last_look_at_the_motors_ < kTimeBetweenTwoLooksAtTheMotors) {
    return;
  }
  time_of_the_last_look_at_the_motors_ = now;
  std::vector<ConditionOfAMotor> conditions;
  for (std::size_t i = 0; i < motors.joint_names.size(); i += 1) {
    const control_msgs::msg::InterfaceValue& values = motors.interface_values.at(i);
    conditions.push_back({motors.joint_names.at(i),
                          value_of(values, "temperature"),
                          value_of(values, "voltage"),
                          value_of(values, "alarms")});
  }
  motors_.observe(conditions);
}

void EyesOnTheParts::look_at_the_report(const ArmReport& report) {
  const nanoseconds now = steady_now();
  arm_.beat(now);
  if (report.state == ArmReport::FOLLOWING && policy_drives_.is_alive(now)) {
    policy_drives_.beat(now);
  }
  if (what_to_do_with_a_report_) {
    what_to_do_with_a_report_(report);
  }
}

namespace {

nanoseconds steady_now() {
  return steady_clock::now().time_since_epoch();
}

StageOfLife stage_from(std::uint8_t id_of_the_state) {
  using lifecycle_msgs::msg::State;
  switch (id_of_the_state) {
    case State::PRIMARY_STATE_UNCONFIGURED:
      return StageOfLife::kUnconfigured;
    case State::PRIMARY_STATE_INACTIVE:
      return StageOfLife::kInactive;
    case State::PRIMARY_STATE_ACTIVE:
      return StageOfLife::kActive;
    default:
      return StageOfLife::kGone;
  }
}

StageOfLife stage_from(const std::string& name_of_the_state) {
  if (name_of_the_state == "active") {
    return StageOfLife::kActive;
  }
  if (name_of_the_state == "inactive") {
    return StageOfLife::kInactive;
  }
  return StageOfLife::kUnconfigured;
}

double value_of(const control_msgs::msg::InterfaceValue& values, const std::string& name) {
  for (std::size_t i = 0; i < values.interface_names.size(); i += 1) {
    if (values.interface_names.at(i) == name) {
      return values.values.at(i);
    }
  }
  return std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

}  // namespace so101
