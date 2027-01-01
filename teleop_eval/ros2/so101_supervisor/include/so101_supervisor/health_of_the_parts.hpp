#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

namespace so101 {

// 정한 시간 안에 되풀이해 오는 것(카메라의 그림, 팔의 보고)이 아직 오고 있는지 본다. 시각은 단조 시계의 것이다.
class Heartbeat {
 public:
  explicit Heartbeat(std::chrono::nanoseconds longest_silence);

  void beat(std::chrono::nanoseconds now);
  // 꼭 longest_silence만큼 조용한 것까지는 살아 있는 것이다. 한 번도 오지 않았으면 살아 있지 않다.
  [[nodiscard]] bool is_alive(std::chrono::nanoseconds now) const;

 private:
  std::chrono::nanoseconds longest_silence_;
  std::optional<std::chrono::nanoseconds> last_beat_;
};

// 어떤 것이 정한 시간 동안 줄곧 참이었는지 본다. 되살아났다 다시 끊기는 카메라를 멀쩡하다고 하지 않으려는 것이다.
class SteadyTruth {
 public:
  explicit SteadyTruth(std::chrono::nanoseconds time_to_hold);

  void observe(bool is_true, std::chrono::nanoseconds now);
  [[nodiscard]] bool has_held(std::chrono::nanoseconds now) const;

 private:
  std::chrono::nanoseconds time_to_hold_;
  std::optional<std::chrono::nanoseconds> true_since_;
};

struct ConditionOfAMotor {
  std::string joint;
  double temperature_in_celsius;
  double voltage_in_volts;
  // 모터가 스스로 알리는 경보의 비트. 0이면 없다.
  double alarms;
};

struct LimitsOfTheMotors {
  // 이보다 뜨거우면 멈춘다. 모터는 70도에서 스스로 힘을 빼고, 그러면 팔이 떨어진다. 그 전에 멈춰야 한다.
  double hottest_celsius;
  // 한 번 멈췄으면 이만큼 식을 때까지 다시 움직이지 않는다.
  double cool_enough_celsius;
  double lowest_volts;
};

// 모터 여섯 대가 움직여도 되는 상태인지 본다. 한 번 뜨거워지면 충분히 식을 때까지 기억한다.
class SafetyOfTheMotors {
 public:
  explicit SafetyOfTheMotors(const LimitsOfTheMotors& limits);

  void observe(const std::vector<ConditionOfAMotor>& motors);
  // 움직이면 안 되는 까닭. 괜찮으면 비어 있다.
  [[nodiscard]] const std::optional<std::string>& why_not() const;

 private:
  [[nodiscard]] std::optional<std::string> trouble_of(const ConditionOfAMotor& motor) const;

  LimitsOfTheMotors limits_;
  bool is_cooling_ = false;
  std::optional<std::string> why_not_;
};

}  // namespace so101
