#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "hardware_interface/system_interface.hpp"
#include "motor_bus/motor_bus.hpp"
#include "so101_hardware/plan_of_the_arm.hpp"

namespace so101 {

// SO-101의 모터 버스를 ros2_control에 잇는 드라이버.
//
//   켜기 전(configure)  포트를 열고, 모터가 모두 있는지, 종류와 동작 방식이 맞는지 본다. 힘은 주지 않는다.
//   켤 때(activate)     켜는 순간에 팔이 움직이지 않게 한다. 힘이 빠져 있던 모터에는 지금 자리를 목표로 준 다음에 힘을
//                       준다. 이미 힘을 주고 있던 모터(케이블이 빠졌다가 돌아온 때)는 지키던 목표를 그대로 잇는다.
//   주기마다(read)      요청 하나로 모터 여섯 대의 상태를 읽는다.
//   주기마다(write)     요청 하나로 모터 여섯 대의 목표를 보낸다.
//   고장(error)         포트를 닫는다. 모터는 마지막 목표에 스스로 머문다. 다시 configure와 activate를 하면 이어서
//   쓴다.
class So101Arm : public hardware_interface::SystemInterface {
 public:
  hardware_interface::CallbackReturn on_init(
      const hardware_interface::HardwareComponentInterfaceParams& params) override;
  hardware_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State& previous_state) override;
  hardware_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;
  hardware_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State& previous_state) override;
  hardware_interface::CallbackReturn on_cleanup(const rclcpp_lifecycle::State& previous_state) override;
  hardware_interface::CallbackReturn on_error(const rclcpp_lifecycle::State& previous_state) override;

  hardware_interface::return_type read(const rclcpp::Time& time, const rclcpp::Duration& period) override;
  hardware_interface::return_type write(const rclcpp::Time& time, const rclcpp::Duration& period) override;

 private:
  // 이름으로 찾는 일은 처음에 한 번만 한다. 제어 주기 안에서는 찾아 둔 것을 쓴다.
  struct PlacesOfAJoint {
    hardware_interface::StateInterface::SharedPtr position;
    hardware_interface::StateInterface::SharedPtr velocity;
    hardware_interface::StateInterface::SharedPtr load;
    hardware_interface::StateInterface::SharedPtr voltage;
    hardware_interface::StateInterface::SharedPtr temperature;
    hardware_interface::StateInterface::SharedPtr alarms;
    hardware_interface::CommandInterface::SharedPtr goal;
  };

  void find_the_places_of_the_values();
  // 정한 시간 안에 열지 못하면 비어 있다.
  [[nodiscard]] std::unique_ptr<motor_bus::MotorBus> bus_opened_in_time() const;
  [[nodiscard]] bool motor_is_as_expected(const JointOnTheBus& joint);
  [[nodiscard]] bool every_motor_tells_its_place();
  [[nodiscard]] bool is_where_the_calibration_allows(std::size_t number_of_the_joint) const;
  [[nodiscard]] bool hold_without_a_jerk();
  // 그 모터가 답하지 않으면 비어 있다.
  [[nodiscard]] std::optional<int> goal_that_changes_nothing(std::size_t number_of_the_joint);
  void switch_the_torque(bool should_hold);
  void show_the_motors_that_answered();
  void show(std::size_t number_of_the_joint, const motor_bus::PresentStateOfAMotor& state);
  [[nodiscard]] bool some_motor_has_been_silent_for_too_long() const;

  PlanOfTheArm plan_;
  std::unique_ptr<motor_bus::MotorBus> bus_;
  std::vector<PlacesOfAJoint> places_;
  motor_bus::PresentStates states_;
  // 마지막으로 들은 자리. 이번 주기에 답하지 않은 모터는 앞의 값이 남는다.
  std::vector<int> positions_in_ticks_;
  std::vector<motor_bus::ValueForAMotor> goals_in_ticks_;
  std::vector<int> cycles_without_an_answer_;
};

}  // namespace so101
