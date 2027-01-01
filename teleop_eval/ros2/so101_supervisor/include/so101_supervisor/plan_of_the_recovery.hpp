#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>

#include "so101_supervisor/state_machine.hpp"

namespace so101 {

// 드라이버(ros2_control의 하드웨어), 제어기, 추론 노드가 어디까지 켜져 있는가. 셋 다 생애가 있는 것(lifecycle)이다.
enum class StageOfLife : std::uint8_t {
  // 프로세스가 없거나 답하지 않는다. 제어기는 아직 불러오지 않은 것이다.
  kGone,
  kUnconfigured,
  kInactive,
  kActive,
};

struct WhatIsSeen {
  StageOfLife driver;
  // 제어기 둘 가운데 덜 켜진 쪽.
  StageOfLife controllers;
  StageOfLife policy;
};

// 한 번에 하나씩 하는 일.
enum class Step : std::uint8_t {
  kNothing,
  kLetThePolicyRest,
  kConfigureTheDriver,
  kActivateTheDriver,
  kActivateTheControllers,
  kConfigureThePolicy,
  kWakeThePolicy,
};

// 지금 상태에서 있어야 할 모습과 보이는 모습이 다르면, 그 차이를 줄이는 다음 일을 고른다.
//
// 고장마다 순서를 적어 두지 않는다. 무엇이 고장 났든 보이는 모습에서 시작해 한 걸음씩 있어야 할 모습으로 간다. 되살리는
// 도중에 다른 것이 고장 나도 같은 규칙으로 이어서 한다.
[[nodiscard]] Step next_step(const WhatIsSeen& seen, StateOfTheSystem state);

// 그 일이 되었을 때 보이게 되는 모습. 되었다는 답을 들었으면 다음에 볼 때까지 이 모습으로 여긴다. 그러지 않으면 아직
// 옛 모습을 보고 같은 일을 한 번 더 시킨다. rclpy의 노드는 이미 깨어 있을 때 깨우라고 하면 죽는다(판 7.1.12).
[[nodiscard]] WhatIsSeen after(Step step, WhatIsSeen seen);

// 고장이 정한 시간 안에 이보다 많이 나면 되살리기를 그만둔다. 되살아났다 곧 다시 고장 나는 팔은 사람이 봐야 한다.
class LimitOfTheRecoveries {
 public:
  LimitOfTheRecoveries(std::size_t most_recoveries, std::chrono::nanoseconds within);

  void count_one_at(std::chrono::nanoseconds now);
  [[nodiscard]] bool is_exceeded() const;
  void forget_all();

 private:
  std::size_t most_recoveries_;
  std::chrono::nanoseconds within_;
  std::deque<std::chrono::nanoseconds> times_;
};

}  // namespace so101
