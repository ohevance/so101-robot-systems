#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "rclcpp/subscription.hpp"
#include "realtime_tools/lock_free_queue.hpp"
#include "realtime_tools/realtime_publisher.hpp"
#include "so101_controllers/joint_target_gate.hpp"
#include "so101_interfaces/msg/arm_report.hpp"
#include "so101_interfaces/msg/joint_targets.hpp"

namespace so101 {

// 정책이 보낸 목표를 검사해 모터에 넘기는 ros2_control의 제어기. 판단은 JointTargetGate가 하고, 여기서는 받고 보낸다.
//
//   ~/targets (JointTargets)  → 줄(큐) → 제어 주기마다 검사 → 관절의 position 명령
//   ~/report  (ArmReport)     ← 잰 각도와 속도, 모터에 보낸 목표, 센 수
//
// 받는 스레드와 제어하는 스레드는 잠금 없는 줄로만 이어진다. 제어 주기가 받는 쪽을 기다리는 일은 없다.
class JointTargetController : public controller_interface::ControllerInterface {
 public:
  controller_interface::CallbackReturn on_init() override;
  [[nodiscard]] controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  [[nodiscard]] controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::return_type update(const rclcpp::Time& time, const rclcpp::Duration& period) override;

 private:
  using ArmReport = so101_interfaces::msg::ArmReport;
  using JointTargets = so101_interfaces::msg::JointTargets;
  // 제어 주기 사이에 목표가 이보다 많이 오는 일은 없다(정책은 1초에 30번, 제어는 1초에 100번).
  static constexpr std::size_t kMostTargetsBetweenTwoCycles = 32;

  void put_into_the_queue(const JointTargets& message);
  // 보낸 쪽이 적은 시각(ROS 시간)을 단조 시계의 시각으로 옮긴다.
  [[nodiscard]] std::chrono::nanoseconds on_the_steady_clock(const rclcpp::Time& time_of_the_sender) const;
  [[nodiscard]] std::vector<std::string> names_of_the_interfaces(const std::string& kind) const;
  [[nodiscard]] std::optional<JointValues> measured(std::size_t first_interface) const;
  // 모터가 지금 지키고 있는 목표. 드라이버가 켜질 때 적어 두고, 그 뒤로는 이 제어기가 쓴 값이다.
  [[nodiscard]] std::optional<JointValues> targets_of_the_motors() const;
  void consider_what_came(std::chrono::nanoseconds now);
  bool send_to_the_motors(const CommandOfACycle& command);
  void report(const rclcpp::Time& time, const CommandOfACycle& command, const JointValues& positions);

  std::vector<std::string> joints_;
  LimitsOfTheGate limits_ = {};
  std::unique_ptr<JointTargetGate> gate_;
  realtime_tools::LockFreeSPSCQueue<ReceivedTargets, kMostTargetsBetweenTwoCycles> targets_that_came_;
  rclcpp::Subscription<JointTargets>::SharedPtr subscription_;
  std::unique_ptr<realtime_tools::RealtimePublisher<ArmReport>> publisher_;
  ArmReport report_;
  std::uint64_t cycles_since_it_was_activated_ = 0;
};

}  // namespace so101
