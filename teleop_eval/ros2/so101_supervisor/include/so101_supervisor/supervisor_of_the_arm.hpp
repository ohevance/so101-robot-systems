#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "rclcpp/rclcpp.hpp"
#include "so101_interfaces/msg/arm_report.hpp"
#include "so101_interfaces/msg/joint_targets.hpp"
#include "so101_interfaces/msg/supervisor_state.hpp"
#include "so101_supervisor/eyes_on_the_parts.hpp"
#include "so101_supervisor/hands_on_the_parts.hpp"
#include "so101_supervisor/health_of_the_parts.hpp"
#include "so101_supervisor/plan_of_the_recovery.hpp"
#include "so101_supervisor/state_machine.hpp"
#include "std_srvs/srv/set_bool.hpp"
#include "std_srvs/srv/trigger.hpp"

namespace so101 {

// 팔 전체를 지켜보고, 고장이 나면 멈추고 되살리는 노드. 1초에 50번 둘러본다.
//
//   보기(EyesOnTheParts) → 상태(StateMachine) → 다음 일(next_step) → 하기(HandsOnTheParts)
//
// 팔을 멈추는 일은 이 노드가 없어도 된다. 목표가 끊기면 제어기가 0.1초 뒤에 멈추고, 제어하는 프로그램이 죽으면 모터가
// 마지막 자리에 머문다. 이 노드는 그 위에서, 멈춘 뒤에 저절로 다시 움직이지 않게 하고 고장 난 부분을 되살린다.
class SupervisorOfTheArm : public rclcpp::Node {
 public:
  SupervisorOfTheArm();

 private:
  using ArmReport = so101_interfaces::msg::ArmReport;
  using JointTargets = so101_interfaces::msg::JointTargets;
  using SetBool = std_srvs::srv::SetBool;
  using SupervisorState = so101_interfaces::msg::SupervisorState;
  using Trigger = std_srvs::srv::Trigger;

  void look_around();
  // 상태가 바뀌었으면 참이다.
  bool take(Event event, const std::string& why, std::chrono::nanoseconds now);
  void go_one_step_further(std::chrono::nanoseconds now);
  // 되살리는 일이 너무 오래 걸리거나, 거듭 되지 않거나, 고장이 너무 잦으면 멈추고 사람을 부른다.
  void give_up_if_there_is_no_hope(std::chrono::nanoseconds now);
  // 팔을 넘겨받아 그 자리에 세운다. 그 전에 팔을 쥐고 있던 쪽의 목표는 제어기가 더 받지 않는다.
  void take_the_arm_over(const ArmReport& report);
  void tell_the_state(std::chrono::nanoseconds now);
  void offer_the_services();
  [[nodiscard]] std::chrono::nanoseconds duration_from(const std::string& name_of_the_seconds);
  [[nodiscard]] SettingsOfTheEyes settings_of_the_eyes();

  std::chrono::nanoseconds longest_start_of_the_policy_;
  std::chrono::nanoseconds longest_recovery_;
  EyesOnTheParts eyes_;
  HandsOnTheParts hands_;
  StateMachine machine_;
  SteadyTruth every_part_is_well_;
  LimitOfTheRecoveries limit_of_the_recoveries_;
  std::vector<std::string> troubles_;
  std::string why_ = "방금 켰다";
  std::chrono::nanoseconds time_of_the_last_change_;
  std::chrono::nanoseconds time_of_the_last_telling_ = std::chrono::nanoseconds(0);
  std::uint32_t recoveries_ = 0;
  int steps_failed_in_a_row_ = 0;
  std::chrono::nanoseconds time_of_the_next_step_ = std::chrono::nanoseconds(0);
  bool should_take_the_arm_over_ = false;

  rclcpp::Publisher<SupervisorState>::SharedPtr state_publisher_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_publisher_;
  rclcpp::Publisher<JointTargets>::SharedPtr targets_publisher_;
  rclcpp::Service<SetBool>::SharedPtr driving_service_;
  rclcpp::Service<Trigger>::SharedPtr stop_service_;
  rclcpp::Service<Trigger>::SharedPtr reset_service_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace so101
