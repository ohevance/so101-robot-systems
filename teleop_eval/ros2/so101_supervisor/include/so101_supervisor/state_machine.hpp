#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace so101 {

// 팔과 카메라와 정책을 합친 시스템 전체의 상태. 한 번에 하나다.
enum class StateOfTheSystem : std::uint8_t {
  // 부분들이 켜지기를 기다리고, 켤 것을 켠다.
  kStarting,
  // 모두 멀쩡하다. 정책은 쉬고 팔은 제자리에 있다.
  kReady,
  // 정책이 팔을 움직인다.
  kRunning,
  // 고장 난 부분을 되살리는 중이다. 팔은 움직이지 않는다.
  kRecovering,
  // 사람이 멈췄거나 되살리지 못했다. 사람이 풀 때까지 움직이지 않는다.
  kStopped,
};

enum class Event : std::uint8_t {
  kEveryPartIsWell,
  kAPartHasFailed,
  // 되살리기를 정한 횟수만큼 해도 되지 않았거나, 고장이 너무 자주 난다.
  kRecoveryGaveUp,
  kDrivingWasAsked,
  kRestWasAsked,
  kStopWasAsked,
  kResetWasAsked,
};

struct WayToChange {
  StateOfTheSystem from;
  Event event;
  StateOfTheSystem next;
};

// 상태가 바뀌는 길은 이것뿐이다. 여기에 없는 일은 그 상태에서 아무것도 바꾸지 않는다.
//
// 되살아난 뒤에는 kRunning이 아니라 kReady로 간다. 사람이 손을 넣어 고치고 있을 수 있으므로, 저절로 다시 움직이지
// 않는다. 다시 움직이라고 하는 것은 일의 차례를 아는 쪽이다.
inline constexpr std::array<WayToChange, 13> kWaysToChange = {{
    {StateOfTheSystem::kStarting, Event::kEveryPartIsWell, StateOfTheSystem::kReady},
    {StateOfTheSystem::kStarting, Event::kRecoveryGaveUp, StateOfTheSystem::kStopped},
    {StateOfTheSystem::kStarting, Event::kStopWasAsked, StateOfTheSystem::kStopped},
    {StateOfTheSystem::kReady, Event::kDrivingWasAsked, StateOfTheSystem::kRunning},
    {StateOfTheSystem::kReady, Event::kAPartHasFailed, StateOfTheSystem::kRecovering},
    {StateOfTheSystem::kReady, Event::kStopWasAsked, StateOfTheSystem::kStopped},
    {StateOfTheSystem::kRunning, Event::kRestWasAsked, StateOfTheSystem::kReady},
    {StateOfTheSystem::kRunning, Event::kAPartHasFailed, StateOfTheSystem::kRecovering},
    {StateOfTheSystem::kRunning, Event::kStopWasAsked, StateOfTheSystem::kStopped},
    {StateOfTheSystem::kRecovering, Event::kEveryPartIsWell, StateOfTheSystem::kReady},
    {StateOfTheSystem::kRecovering, Event::kRecoveryGaveUp, StateOfTheSystem::kStopped},
    {StateOfTheSystem::kRecovering, Event::kStopWasAsked, StateOfTheSystem::kStopped},
    {StateOfTheSystem::kStopped, Event::kResetWasAsked, StateOfTheSystem::kStarting},
}};

class StateMachine {
 public:
  [[nodiscard]] StateOfTheSystem state() const;
  // 상태가 바뀌었으면 새 상태를 돌려준다. 지금 상태에서 뜻이 없는 일이면 비어 있다.
  std::optional<StateOfTheSystem> take(Event event);

 private:
  StateOfTheSystem state_ = StateOfTheSystem::kStarting;
};

// 사람이 읽는 이름.
[[nodiscard]] std::string_view name_of(StateOfTheSystem state);

}  // namespace so101
