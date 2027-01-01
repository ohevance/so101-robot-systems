#include "description_for_the_tests.hpp"

#include <array>
#include <sstream>

#include "hardware_interface/component_parser.hpp"

namespace so101 {

namespace {

struct JointToDescribe {
  std::string name;
  int id;
  int lowest_ticks;
  int highest_ticks;
  double ticks_at_zero;
  double radians_per_tick;
};

const std::array<JointToDescribe, 6>& joints_of_the_follower() {
  // 0도는 두 끝의 가운데이고, 한 눈금은 2π/4095 rad다. 집게는 -10도(닫힘)에서 100도(열림)를 두 끝에 맞춘 값이다.
  static const std::array<JointToDescribe, 6> joints = {{
      {"shoulder_pan", 1, 765, 3316, 2040.5, 0.001534355},
      {"shoulder_lift", 2, 525, 2839, 1682.0, 0.001534355},
      {"elbow_flex", 3, 919, 3033, 1976.0, 0.001534355},
      {"wrist_flex", 4, 888, 3102, 1995.0, 0.001534355},
      {"wrist_roll", 5, 0, 4095, 2047.5, 0.001534355},
      {"gripper", 6, 2032, 3497, 2165.182, 0.001310479},
  }};
  return joints;
}

}  // namespace

std::string description_of_the_arm(const WhatToDescribe& wanted) {
  std::ostringstream text;
  text << std::boolalpha << R"(<?xml version="1.0"?><robot name="so101">)"
       << R"(<ros2_control name="arm" type="system"><hardware><plugin>so101_hardware/So101Arm</plugin>)"
       << "<param name=\"port\">" << wanted.port << "</param>"
       << "<param name=\"longest_wait_for_the_port_s\">0.5</param>"
       << "<param name=\"longest_wait_for_the_answers_ms\">20</param>"
       << "<param name=\"most_cycles_without_an_answer\">" << wanted.most_cycles_without_an_answer << "</param>"
       << "<param name=\"goes_limp_when_deactivated\">" << wanted.goes_limp_when_deactivated << "</param>"
       << "</hardware>";
  for (const JointToDescribe& joint : joints_of_the_follower()) {
    text << "<joint name=\"" << joint.name << "\">"
         << "<param name=\"id\">" << joint.id << "</param>"
         << "<param name=\"lowest_ticks\">" << joint.lowest_ticks << "</param>"
         << "<param name=\"highest_ticks\">" << joint.highest_ticks << "</param>"
         << "<param name=\"ticks_at_zero\">" << joint.ticks_at_zero << "</param>"
         << "<param name=\"radians_per_tick\">" << joint.radians_per_tick << "</param>"
         << R"(<command_interface name="position"/>)";
    for (const char* state : {"position", "velocity", "load", "voltage", "temperature", "alarms"}) {
      text << "<state_interface name=\"" << state << "\"/>";
    }
    text << "</joint>";
  }
  text << "</ros2_control>";
  text << R"(<link name="base"/>)";
  std::string parent = "base";
  for (const JointToDescribe& joint : joints_of_the_follower()) {
    const std::string child = joint.name + "_link";
    text << "<link name=\"" << child << "\"/><joint name=\"" << joint.name << R"(" type="revolute">)"
         << "<parent link=\"" << parent << "\"/><child link=\"" << child << R"("/><axis xyz="0 0 1"/>)"
         << R"(<limit lower="-3.2" upper="3.2" effort="3" velocity="5"/></joint>)";
    parent = child;
  }
  text << "</robot>";
  return text.str();
}

hardware_interface::HardwareInfo hardware_in(const std::string& description) {
  return hardware_interface::parse_control_resources_from_urdf(description).at(0);
}

}  // namespace so101
