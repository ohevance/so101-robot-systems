#pragma once

#include <chrono>
#include <cstdint>
#include <string>

namespace so101 {

// 부탁한 일이 어디까지 되었나.
enum class ProgressOfAnErrand : std::uint8_t {
  kUnderWay,
  kDone,
  kFailed,
};

// 감독이 알리는 시스템의 상태(so101_interfaces/msg/SupervisorState). 소식이 아직 없으면 kUnknown이다.
enum class ModeOfTheSystem : std::uint8_t {
  kUnknown,
  kStarting,
  kReady,
  kRunning,
  kRecovering,
  kStopped,
};

// 트리의 잎이 바깥에 부탁하고 묻는 것. 돌 때는 ROS의 서비스와 토픽이고(HelpersThroughRos), 시험할 때는 가짜다.
// 부탁은 곧바로 돌아오고, 되었는지는 나중에 묻는다. 트리는 기다리느라 멈추지 않는다.
class HelpersOfTheTask {
 public:
  HelpersOfTheTask() = default;
  virtual ~HelpersOfTheTask() = default;
  HelpersOfTheTask(const HelpersOfTheTask&) = delete;
  HelpersOfTheTask& operator=(const HelpersOfTheTask&) = delete;
  HelpersOfTheTask(HelpersOfTheTask&&) = delete;
  HelpersOfTheTask& operator=(HelpersOfTheTask&&) = delete;

  // 단조 시계.
  [[nodiscard]] virtual std::chrono::nanoseconds now() const = 0;
  [[nodiscard]] virtual ModeOfTheSystem mode_of_the_system() const = 0;

  // 블록을 새로 놓는다. 시뮬레이션에서는 서비스이고, 실제 책상에서는 사람이나 다른 로봇이 할 일이다.
  virtual void begin_to_put_a_new_block() = 0;
  [[nodiscard]] virtual ProgressOfAnErrand putting_the_block() const = 0;
  // 놓은 블록의 번호. 놓기를 마친 뒤에만 뜻이 있다.
  [[nodiscard]] virtual std::uint64_t number_of_the_block() const = 0;
  // 그 블록이 상자 안에 이어서 있은 시간.
  [[nodiscard]] virtual std::chrono::duration<double> time_in_the_box(std::uint64_t number_of_the_block) const = 0;

  virtual void begin_to_move_to_the_start_pose() = 0;
  [[nodiscard]] virtual ProgressOfAnErrand moving() const = 0;
  virtual void stop_moving() = 0;

  virtual void ask_to_let_the_policy_drive() = 0;
  [[nodiscard]] virtual ProgressOfAnErrand asking_to_drive() const = 0;
  virtual void let_the_policy_rest() = 0;

  // 이 잎이 일을 시작했다. 보는 쪽에 알린다.
  virtual void tell_who_works_now(const std::string& name_of_the_leaf) = 0;
};

}  // namespace so101
