#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace so101 {

inline constexpr std::size_t kNumberOfJoints = 6;
// 관절의 차례는 JointTargets와 같다. 맨 끝이 집게다.
inline constexpr std::size_t kGripper = 5;
using JointValues = std::array<double, kNumberOfJoints>;

// 정책이나 조종하는 쪽이 보낸 목표 하나.
struct ReceivedTargets {
  // 보내는 쪽이 팔을 넘겨받은 시각. 큰 쪽이 이긴다.
  std::uint64_t session;
  // 넘겨받은 뒤로 센 번호.
  std::uint64_t sequence;
  // 이 목표를 낼 때 본 것(카메라의 장면)의 시각. 계산한 시각이 아니다. 방금 계산했어도 옛 장면을 보고 냈으면 옛것이다.
  // 단조 시계의 시각이다. 벽시계는 도는 중에 고쳐질 수 있어 만료를 재는 데 쓰지 않는다.
  std::chrono::nanoseconds time_of_the_observation;
  // 같은 시각을 보낸 쪽이 적은 대로(ROS 시간). 판단에는 쓰지 않고 보고에 옮겨 적는다.
  std::chrono::nanoseconds stamp_of_the_observation;
  // rad.
  JointValues positions;
  // 참이면 positions로 가지 않고 지금 자리에 선다.
  bool stay_where_you_are;
};

enum class Verdict : std::uint8_t {
  kAccepted,
  // 도착했을 때 이미 오래된 것이다. 지금의 장면을 보고 낸 목표가 아니다.
  kTooOld,
  // 아직 오지 않은 시각의 것을 보았다고 한다. 보내는 쪽의 시계가 틀리면 오래된 것인지 알 수 없다.
  kFromTheFuture,
  // 이미 받은 번호이거나 그보다 앞선 번호다. 또는 팔을 이미 다른 쪽이 넘겨받았다.
  kNotNewer,
  // NaN이나 무한대가 들어 있다.
  kNotFinite,
};

enum class StateOfTheGate : std::uint8_t {
  // 아직 목표를 받지 않아, 시작할 때의 목표를 지킨다.
  kWaiting,
  kFollowing,
  // 목표가 끊겨 그 자리에 섰다.
  kHolding,
};

struct LimitsOfTheGate {
  // 도착했을 때 이보다 오래된 장면을 보고 낸 목표는 버린다. 꼭 이만큼 된 것은 받는다.
  std::chrono::nanoseconds longest_age_of_the_observation;
  // 보내는 쪽의 시계가 이보다 많이 앞서 있으면 버린다. 꼭 이만큼 앞선 것은 받는다.
  std::chrono::nanoseconds largest_lead_of_the_clock;
  // 새 목표가 이보다 오래 오지 않으면 멈춘다. 꼭 이만큼까지는 따른다.
  std::chrono::nanoseconds longest_silence;
  // 한 제어 주기에 목표를 옮길 수 있는 가장 큰 폭(rad).
  JointValues largest_steps_in_a_cycle;
};

struct CommandOfACycle {
  // 이번 주기에 모터에 보낼 목표(rad).
  JointValues targets;
  StateOfTheGate state;
  bool step_was_limited;
};

struct CountsOfTheGate {
  std::uint64_t accepted;
  std::uint64_t too_old;
  std::uint64_t from_the_future;
  std::uint64_t not_newer;
  std::uint64_t not_finite;
  std::uint64_t cycles_with_a_limited_step;
  std::uint64_t times_it_stopped_following;
};

// 받은 목표를 따를지, 이번 주기에 모터를 어디로 보낼지를 정한다. ROS도 장치도 모르고, 시각은 인자로 받는다.
//
// 추론은 1초에 30번, 제어는 1초에 100번 돌고 서로 기다리지 않는다. 추론이 늦거나 죽어도 제어는 제 주기로 돌아야 하고,
// 그때 팔은 가던 곳으로 계속 가지 않고 멈춰야 한다.
//
// 서는 방법: 팔의 관절은 그 순간에 잰 자리를 새 목표로 삼는다. 움직이던 팔은 보내던 목표보다 뒤에 있으므로, 보내던
// 목표에 서면 그만큼 더 가고, 무엇을 누르고 있었으면 계속 누른다. 집게만은 주던 목표를 지킨다. 물고 있던 것을 놓치지
// 않으려는 것이다. 한 번 서면 다시 움직일 때까지 그 목표를 바꾸지 않는다.
class JointTargetGate {
 public:
  // 모터가 지키고 있던 목표를 그대로 지키는 것으로 시작한다.
  JointTargetGate(const LimitsOfTheGate& limits, const JointValues& starting_targets);

  Verdict consider(const ReceivedTargets& received, std::chrono::nanoseconds now);
  // measured는 이번 주기에 잰 각도(rad)다.
  CommandOfACycle command_for_the_cycle_at(std::chrono::nanoseconds now, const JointValues& measured);

  // 마지막으로 받아들인 목표. 아직 없으면 session이 0이다.
  [[nodiscard]] const ReceivedTargets& last_accepted() const;
  // 지금 향해 가는 자리(rad). 멈추면 멈춘 자리다.
  [[nodiscard]] const JointValues& destination() const;
  [[nodiscard]] const CountsOfTheGate& counts() const;

 private:
  [[nodiscard]] Verdict verdict_on(const ReceivedTargets& received, std::chrono::nanoseconds now) const;
  [[nodiscard]] bool is_newer_than_the_last(const ReceivedTargets& received) const;
  void count(Verdict verdict);
  void stop_if_the_targets_have_ceased(std::chrono::nanoseconds now);
  void stand_at(const JointValues& measured);

  LimitsOfTheGate limits_;
  StateOfTheGate state_ = StateOfTheGate::kWaiting;
  // 모터에 보내고 있는 목표와, 거기서 향해 가는 목표.
  JointValues commanded_;
  JointValues destination_;
  // 서야 하는데 아직 서지 않았다.
  bool should_stand_ = false;
  // 서 있다. 시작할 때도 서 있는 것이다.
  bool is_standing_ = true;
  ReceivedTargets last_accepted_ = {};
  std::chrono::nanoseconds time_of_the_last_acceptance_ = std::chrono::nanoseconds(0);
  CountsOfTheGate counts_ = {};
};

}  // namespace so101
