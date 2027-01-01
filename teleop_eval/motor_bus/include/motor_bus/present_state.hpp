#pragma once

#include <cstdint>
#include <optional>

#include "motor_bus/packet_reader.hpp"

namespace motor_bus {

// 모터 한 대가 알려 준 지금 상태.
struct PresentStateOfAMotor {
  int position_in_ticks;
  int speed_in_ticks_per_second;
  // 모터에 거는 전압의 비율. 1000이면 전부다. 부호는 도는 방향이다.
  int load_in_thousandths;
  double voltage_in_volts;
  int temperature_in_celsius;
  int current_in_milliamperes;
  // 켜진 비트가 하나라도 있으면 모터가 스스로를 지키는 중이다(전압, 각도 센서, 온도, 전류, 과부하).
  std::uint8_t alarms;
};

// 레지스터 하나의 값. 값의 수가 그 레지스터와 다르면 값이 없다.
std::optional<int> value_of_a_register(const ReceivedPacket& answer, const Register& which);

// kEveryPresentValue를 읽은 답을 푼다. 값의 수가 맞지 않으면 값이 없다.
std::optional<PresentStateOfAMotor> present_state_from(const ReceivedPacket& answer);

}  // namespace motor_bus
