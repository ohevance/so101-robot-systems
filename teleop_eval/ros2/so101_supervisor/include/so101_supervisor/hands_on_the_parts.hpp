#pragma once

#include <chrono>
#include <memory>
#include <optional>
#include <string>

#include "controller_manager_msgs/srv/set_hardware_component_state.hpp"
#include "controller_manager_msgs/srv/switch_controller.hpp"
#include "lifecycle_msgs/srv/change_state.hpp"
#include "rclcpp/rclcpp.hpp"
#include "so101_supervisor/plan_of_the_recovery.hpp"

namespace so101 {

struct OutcomeOfAStep {
  Step step;
  bool is_done;
};

// 되살리는 일을 하나씩 부탁하고 답을 받는다. 한 번에 하나만 한다.
class HandsOnTheParts {
 public:
  explicit HandsOnTheParts(rclcpp::Node& node);

  [[nodiscard]] bool is_busy() const;
  // 부탁할 상대가 아직 없으면 거짓이다.
  bool begin(Step step, std::chrono::nanoseconds now);
  // 끝난 것이 있으면 한 번 돌려준다. 정한 시간 안에 답이 없으면 하지 못한 것이다.
  std::optional<OutcomeOfAStep> take_the_outcome(std::chrono::nanoseconds now);

 private:
  using ChangeState = lifecycle_msgs::srv::ChangeState;
  using SetHardwareComponentState = controller_manager_msgs::srv::SetHardwareComponentState;
  using SwitchController = controller_manager_msgs::srv::SwitchController;
  // 답이 늦게 와도 쓸 곳이 남아 있게, 답을 적는 자리를 함께 갖는다.
  using PlaceForTheAnswer = std::shared_ptr<std::optional<bool>>;

  struct StepUnderWay {
    Step step;
    std::chrono::nanoseconds deadline;
    PlaceForTheAnswer answer;
  };

  [[nodiscard]] bool can_be_asked(Step step) const;
  void ask(Step step, const PlaceForTheAnswer& answer);
  void ask_the_policy_to_change(std::uint8_t transition, const PlaceForTheAnswer& answer);
  void ask_the_driver_to_become(std::uint8_t state, const PlaceForTheAnswer& answer);
  void ask_the_controllers_to_start(const PlaceForTheAnswer& answer);

  std::optional<StepUnderWay> under_way_;
  rclcpp::Client<ChangeState>::SharedPtr policy_;
  rclcpp::Client<SetHardwareComponentState>::SharedPtr driver_;
  rclcpp::Client<SwitchController>::SharedPtr controllers_;
};

[[nodiscard]] std::string words_about(Step step);

}  // namespace so101
