#pragma once

#include <cstdint>

// STS3215의 표 가운데 이 라이브러리가 쓰는 자리.
//
// 모터는 87바이트의 표를 갖고 있다(번지 0~86). 읽기와 쓰기는 모두 이 표의 어느 자리를 읽고 쓰는 일이다. 2바이트 값은
// 낮은 바이트가 앞에 있다. 번지와 부호의 자리는 rustypot의 src/servo/feetech/sts3215.rs와 같다. 표가 86에서 끝나는
// 것은 실제 모터 열두 대에서 읽어 확인했다(results/2026-12-12/01_state_and_bus_reads.txt).
namespace motor_bus {

struct Register {
  std::uint8_t address;
  std::uint8_t number_of_bytes;
};

inline constexpr std::uint8_t kBytesOfTheTable = 87;

inline constexpr Register kModelNumber = {3, 2};
inline constexpr Register kIdOfTheMotor = {5, 1};
inline constexpr Register kLowestPositionLimit = {9, 2};
inline constexpr Register kHighestPositionLimit = {11, 2};
inline constexpr Register kOperatingMode = {33, 1};
inline constexpr Register kTorqueEnable = {40, 1};
inline constexpr Register kGoalPosition = {42, 2};

// 지금 상태는 이어진 15바이트에 모여 있다. 한 번에 읽는다.
inline constexpr Register kEveryPresentValue = {56, 15};
inline constexpr Register kPresentPosition = {56, 2};
inline constexpr Register kPresentSpeed = {58, 2};
inline constexpr Register kPresentLoad = {60, 2};
inline constexpr Register kPresentVoltage = {62, 1};
inline constexpr Register kPresentTemperature = {63, 1};
inline constexpr Register kAlarms = {65, 1};
inline constexpr Register kPresentCurrent = {69, 2};

// 부호는 따로 있는 비트 하나로 나타낸다(2의 보수가 아니다). 값은 그 비트의 번호다.
enum class SignBit : std::uint8_t {
  kOfALoad = 10,
  kOfAPositionOrASpeed = 15,
};

inline constexpr int kModelNumberOfTheSts3215 = 777;
inline constexpr int kOperatingModeForPositions = 0;

}  // namespace motor_bus
