#include "so101_supervisor/hands_on_the_parts.hpp"

#include "lifecycle_msgs/msg/state.hpp"
#include "lifecycle_msgs/msg/transition.hpp"
#include "so101_supervisor/ask_a_service.hpp"

namespace so101 {

namespace {

using lifecycle_msgs::msg::State;
using lifecycle_msgs::msg::Transition;
using std::chrono::nanoseconds;
using std::chrono::seconds;

// 드라이버는 케이블을 다시 꽂을 때까지 60초를 기다린다(so101.urdf.xacro의 longest_wait_for_the_port_s).
constexpr seconds kLongestWaitForTheDriver(70);
// 정책 파일을 읽고 신경망을 한 번 돌려 보는 데 몇 초가 걸린다.
constexpr seconds kLongestWaitForThePolicyToLoad(60);
// 제어기 둘을 켜는 일. 제어 주기 몇 번이면 된다.
constexpr seconds kLongestWaitForTheControl(5);
// 정책을 깨우고 쉬게 하는 일. 판단 하나가 끝나면 답한다. 죽었거나 굳은 노드는 답하지 않으므로 오래 기다리지 않는다.
constexpr seconds kLongestWaitForThePolicyToTurn(1);

seconds longest_wait_for(Step step);

}  // namespace

HandsOnTheParts::HandsOnTheParts(rclcpp::Node& node)
    : policy_(node.create_client<ChangeState>("/inference_of_the_policy/change_state")),
      driver_(node.create_client<SetHardwareComponentState>("/controller_manager/set_hardware_component_state")),
      controllers_(node.create_client<SwitchController>("/controller_manager/switch_controller")) {
}

bool HandsOnTheParts::is_busy() const {
  return under_way_.has_value();
}

bool HandsOnTheParts::begin(Step step, nanoseconds now) {
  if (!can_be_asked(step)) {
    return false;
  }
  under_way_ = StepUnderWay{step, now + longest_wait_for(step), std::make_shared<std::optional<bool>>()};
  ask(step, under_way_->answer);
  return true;
}

std::optional<OutcomeOfAStep> HandsOnTheParts::take_the_outcome(nanoseconds now) {
  if (!under_way_.has_value()) {
    return std::nullopt;
  }
  const bool is_answered = under_way_->answer->has_value();
  if (!is_answered && now <= under_way_->deadline) {
    return std::nullopt;
  }
  const OutcomeOfAStep outcome = {under_way_->step, under_way_->answer->value_or(false)};
  under_way_.reset();
  return outcome;
}

bool HandsOnTheParts::can_be_asked(Step step) const {
  switch (step) {
    case Step::kNothing:
      return false;
    case Step::kConfigureTheDriver:
    case Step::kActivateTheDriver:
      return driver_->service_is_ready();
    case Step::kActivateTheControllers:
      return controllers_->service_is_ready();
    case Step::kLetThePolicyRest:
    case Step::kConfigureThePolicy:
    case Step::kWakeThePolicy:
      break;
  }
  return policy_->service_is_ready();
}

void HandsOnTheParts::ask(Step step, const PlaceForTheAnswer& answer) {
  switch (step) {
    case Step::kLetThePolicyRest:
      ask_the_policy_to_change(Transition::TRANSITION_DEACTIVATE, answer);
      break;
    case Step::kConfigureThePolicy:
      ask_the_policy_to_change(Transition::TRANSITION_CONFIGURE, answer);
      break;
    case Step::kWakeThePolicy:
      ask_the_policy_to_change(Transition::TRANSITION_ACTIVATE, answer);
      break;
    case Step::kConfigureTheDriver:
      ask_the_driver_to_become(State::PRIMARY_STATE_INACTIVE, answer);
      break;
    case Step::kActivateTheDriver:
      ask_the_driver_to_become(State::PRIMARY_STATE_ACTIVE, answer);
      break;
    case Step::kActivateTheControllers:
      ask_the_controllers_to_start(answer);
      break;
    case Step::kNothing:
      break;
  }
}

void HandsOnTheParts::ask_the_policy_to_change(std::uint8_t transition, const PlaceForTheAnswer& answer) {
  auto request = std::make_shared<ChangeState::Request>();
  request->transition.id = transition;
  so101::ask(*policy_, request, [answer](const ChangeState::Response& response) {
    *answer = response.success;
  });
}

void HandsOnTheParts::ask_the_driver_to_become(std::uint8_t state, const PlaceForTheAnswer& answer) {
  auto request = std::make_shared<SetHardwareComponentState::Request>();
  request->name = "so101_arm";
  request->target_state.id = state;
  so101::ask(*driver_, request, [answer](const SetHardwareComponentState::Response& response) {
    *answer = response.ok;
  });
}

void HandsOnTheParts::ask_the_controllers_to_start(const PlaceForTheAnswer& answer) {
  auto request = std::make_shared<SwitchController::Request>();
  request->activate_controllers = {"joint_state_broadcaster", "arm_controller"};
  // 하나가 이미 켜져 있어도 나머지를 켠다.
  request->strictness = SwitchController::Request::BEST_EFFORT;
  request->activate_asap = true;
  so101::ask(*controllers_, request, [answer](const SwitchController::Response& response) {
    *answer = response.ok;
  });
}

std::string words_about(Step step) {
  switch (step) {
    case Step::kLetThePolicyRest:
      return "정책을 쉬게 하기";
    case Step::kConfigureTheDriver:
      return "모터 버스를 다시 열기";
    case Step::kActivateTheDriver:
      return "모터에 힘을 주기";
    case Step::kActivateTheControllers:
      return "제어기를 켜기";
    case Step::kConfigureThePolicy:
      return "정책을 읽기";
    case Step::kWakeThePolicy:
      return "정책을 깨우기";
    case Step::kNothing:
      break;
  }
  return "아무것도 하지 않기";
}

namespace {

seconds longest_wait_for(Step step) {
  if (step == Step::kConfigureTheDriver) {
    return kLongestWaitForTheDriver;
  }
  if (step == Step::kConfigureThePolicy) {
    return kLongestWaitForThePolicyToLoad;
  }
  if (step == Step::kLetThePolicyRest || step == Step::kWakeThePolicy) {
    return kLongestWaitForThePolicyToTurn;
  }
  return kLongestWaitForTheControl;
}

}  // namespace

}  // namespace so101
