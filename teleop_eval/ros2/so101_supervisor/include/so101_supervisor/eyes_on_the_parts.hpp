#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "control_msgs/msg/dynamic_joint_state.hpp"
#include "controller_manager_msgs/srv/list_controllers.hpp"
#include "controller_manager_msgs/srv/list_hardware_components.hpp"
#include "lifecycle_msgs/srv/get_state.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "so101_interfaces/msg/arm_report.hpp"
#include "so101_supervisor/ask_a_service.hpp"
#include "so101_supervisor/health_of_the_parts.hpp"
#include "so101_supervisor/plan_of_the_recovery.hpp"

namespace so101 {

struct SettingsOfTheEyes {
  std::chrono::nanoseconds longest_silence_of_a_camera;
  std::chrono::nanoseconds longest_silence_of_the_arm;
  // 정책이 팔을 움직이는 동안, 제어기가 새 목표를 이만큼 받지 못하면 고장이다.
  std::chrono::nanoseconds longest_silence_of_the_policy;
  LimitsOfTheMotors motors;
};

// 카메라, 드라이버, 제어기, 모터, 추론 노드가 지금 어떤지를 토픽과 서비스로 본다.
class EyesOnTheParts {
 public:
  using ArmReport = so101_interfaces::msg::ArmReport;

  EyesOnTheParts(rclcpp::Node& node, const SettingsOfTheEyes& settings);

  // 물어봐야 아는 것(드라이버, 제어기, 추론 노드가 어디까지 켜져 있는지)을 묻는다. 둘러볼 때마다 부른다.
  void look_again(StateOfTheSystem state, std::chrono::nanoseconds now);
  // 그 일이 되었다는 답을 들었다. 새로 볼 때까지 된 모습으로 여긴다.
  void believe_that_it_is_done(Step step);
  // 정책이 막 깨어났다. 첫 목표가 나올 때까지 이만큼은 조용해도 된다.
  void allow_a_silent_start(std::chrono::nanoseconds now, std::chrono::nanoseconds longest_start);
  // 팔의 보고가 올 때마다 부를 것.
  void when_a_report_comes(std::function<void(const ArmReport&)> what_to_do);

  [[nodiscard]] WhatIsSeen seen() const;
  // 멀쩡하지 않은 것마다 한 줄. 모두 멀쩡하면 비어 있다.
  [[nodiscard]] std::vector<std::string> troubles(StateOfTheSystem state, std::chrono::nanoseconds now) const;

 private:
  using DynamicJointState = control_msgs::msg::DynamicJointState;
  using GetState = lifecycle_msgs::srv::GetState;
  using ListControllers = controller_manager_msgs::srv::ListControllers;
  using ListHardwareComponents = controller_manager_msgs::srv::ListHardwareComponents;

  void look_at_the_motors(const DynamicJointState& motors);
  void look_at_the_report(const ArmReport& report);
  void add_the_troubles_of_the_arm(std::chrono::nanoseconds now, std::vector<std::string>& troubles) const;
  void add_the_troubles_of_the_policy(StateOfTheSystem state,
                                      std::chrono::nanoseconds now,
                                      std::vector<std::string>& troubles) const;

  Heartbeat top_camera_;
  Heartbeat wrist_camera_;
  Heartbeat arm_;
  Heartbeat policy_drives_;
  SafetyOfTheMotors motors_;
  std::chrono::nanoseconds time_of_the_last_look_at_the_motors_ = std::chrono::nanoseconds(0);
  StageOfLife driver_ = StageOfLife::kGone;
  StageOfLife controllers_ = StageOfLife::kGone;
  StageOfLife policy_ = StageOfLife::kGone;
  std::function<void(const ArmReport&)> what_to_do_with_a_report_;

  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr top_camera_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr wrist_camera_subscription_;
  rclcpp::Subscription<ArmReport>::SharedPtr report_subscription_;
  rclcpp::Subscription<DynamicJointState>::SharedPtr motors_subscription_;
  RepeatedQuestion<ListHardwareComponents> question_about_the_driver_;
  RepeatedQuestion<ListControllers> question_about_the_controllers_;
  RepeatedQuestion<GetState> question_about_the_policy_;
};

}  // namespace so101
