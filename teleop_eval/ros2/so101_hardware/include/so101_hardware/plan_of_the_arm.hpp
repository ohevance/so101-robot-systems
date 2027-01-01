#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "hardware_interface/hardware_info.hpp"
#include "motor_bus/calibration_of_a_motor.hpp"
#include "motor_bus/packet.hpp"

namespace so101 {

struct JointOnTheBus {
  std::string name;
  std::uint8_t id_of_the_motor;
  motor_bus::CalibrationOfAMotor calibration;
};

// 로봇의 설명(URDF의 <ros2_control>)에 적힌 팔의 설정.
struct PlanOfTheArm {
  std::string port;
  // 포트를 열 수 있게 될 때까지 이만큼 기다린다. USB는 꽂은 뒤 포트가 생기고 권한이 정해지기까지 시간이 걸린다.
  std::chrono::milliseconds longest_wait_for_the_port = std::chrono::milliseconds(0);
  std::chrono::microseconds longest_wait_for_the_answers = std::chrono::microseconds(0);
  // 모터 하나가 이보다 많은 주기를 이어서 답하지 않으면 고장으로 본다.
  int most_cycles_without_an_answer = 0;
  bool goes_limp_when_deactivated = false;
  std::vector<JointOnTheBus> joints;
};

// 빠졌거나 읽을 수 없는 값이 있으면 어느 값인지 적어 std::invalid_argument를 던진다.
PlanOfTheArm plan_from(const hardware_interface::HardwareInfo& description);

}  // namespace so101
