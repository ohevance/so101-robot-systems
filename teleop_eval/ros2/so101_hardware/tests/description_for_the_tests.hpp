#pragma once

#include <map>
#include <string>

#include "hardware_interface/hardware_info.hpp"

namespace so101 {

// 시험에 쓰는 로봇의 설명. 관절의 값은 실제 팔(팔로워)의 보정 값이다.
struct WhatToDescribe {
  std::string port;
  int most_cycles_without_an_answer;
  bool goes_limp_when_deactivated;
};

std::string description_of_the_arm(const WhatToDescribe& wanted);

hardware_interface::HardwareInfo hardware_in(const std::string& description);

}  // namespace so101
