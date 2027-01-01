#include "so101_task/helpers_through_ros.hpp"

#include <stdexcept>
#include <utility>

namespace so101 {

namespace {

using std::chrono::duration;
using std::chrono::nanoseconds;
using std::chrono::seconds;
using std::chrono::steady_clock;

constexpr std::size_t kMessagesKept = 10;
constexpr seconds kLongestWaitForTheOthers(60);
constexpr seconds kLongestWaitForAnAnswer(5);
// 옮기는 노드는 60초가 지나면 스스로 그만둔다. 그보다 조금 더 기다린다.
constexpr seconds kLongestJourney(70);

// 부탁하고 기다리지 않는다. 답이 오면 what_to_do(답)을 부른다.
template <typename Service, typename WhatToDo>
void ask(rclcpp::Client<Service>& client,
         const std::shared_ptr<typename Service::Request>& request,
         WhatToDo what_to_do) {
  using Answer = typename rclcpp::Client<Service>::SharedFuture;
  // rclcpp는 답을 값으로 받는 함수만 받는다.
  // NOLINTNEXTLINE(performance-unnecessary-value-param)
  client.async_send_request(request, [what_to_do](Answer answer) {
    what_to_do(*answer.get());
  });
}

}  // namespace

HelpersThroughRos::HelpersThroughRos(rclcpp::Node& node, std::vector<PlaceOfABlock> places)
    : logger_(node.get_logger()),
      clock_(node.get_clock()),
      places_(std::move(places)),
      state_subscription_(node.create_subscription<SupervisorState>("/supervisor_of_the_arm/state",
                                                                    rclcpp::QoS(1).transient_local(),
                                                                    [this](const SupervisorState& state) {
                                                                      state_ = state;
                                                                    })),
      judgment_subscription_(node.create_subscription<BlockJudgment>("/simulation/judgment",
                                                                     rclcpp::QoS(kMessagesKept),
                                                                     [this](const BlockJudgment& judgment) {
                                                                       judgment_ = judgment;
                                                                     })),
      progress_publisher_(node.create_publisher<TaskProgress>("~/progress", rclcpp::QoS(kMessagesKept))),
      placing_client_(node.create_client<PlaceTheBlock>("/simulation/place_the_block")),
      driving_client_(node.create_client<SetBool>("/supervisor_of_the_arm/let_the_policy_drive")),
      moving_client_(
          rclcpp_action::create_client<MoveToTheStartPose>(&node, "/mover_of_the_arm/move_to_the_start_pose")) {
  if (places_.empty()) {
    throw std::invalid_argument("블록을 놓을 자리가 하나도 없다");
  }
}

void HelpersThroughRos::wait_for_the_others() {
  const bool all_are_there = placing_client_->wait_for_service(kLongestWaitForTheOthers) &&
                             driving_client_->wait_for_service(kLongestWaitForTheOthers) &&
                             moving_client_->wait_for_action_server(kLongestWaitForTheOthers);
  if (!all_are_there) {
    throw std::runtime_error("감독, 옮기는 노드, 시뮬레이션 가운데 없는 것이 있다");
  }
}

void HelpersThroughRos::begin_the_block(std::uint32_t number_of_the_block) {
  progress_.block = number_of_the_block;
  progress_.attempt = 0;
}

std::uint32_t HelpersThroughRos::attempts() const {
  return progress_.attempt;
}

nanoseconds HelpersThroughRos::now() const {
  return steady_clock::now().time_since_epoch();
}

ModeOfTheSystem HelpersThroughRos::mode_of_the_system() const {
  if (!state_.has_value()) {
    return ModeOfTheSystem::kUnknown;
  }
  switch (state_->state) {
    case SupervisorState::STARTING:
      return ModeOfTheSystem::kStarting;
    case SupervisorState::READY:
      return ModeOfTheSystem::kReady;
    case SupervisorState::RUNNING:
      return ModeOfTheSystem::kRunning;
    case SupervisorState::RECOVERING:
      return ModeOfTheSystem::kRecovering;
    default:
      return ModeOfTheSystem::kStopped;
  }
}

void HelpersThroughRos::begin_to_put_a_new_block() {
  const PlaceOfABlock& place = places_.at(blocks_put_ % places_.size());
  blocks_put_ += 1;
  auto request = std::make_shared<PlaceTheBlock::Request>();
  request->forward = place.forward;
  request->left = place.left;
  request->turn = place.turn;
  putting_ = new_errand(kLongestWaitForAnAnswer);
  ask<PlaceTheBlock>(*placing_client_, request, [this, errand = putting_](const PlaceTheBlock::Response& answer) {
    number_of_the_block_ = answer.number_of_the_placement;
    errand->is_done = answer.is_done;
  });
}

ProgressOfAnErrand HelpersThroughRos::putting_the_block() const {
  return progress_of(putting_);
}

std::uint64_t HelpersThroughRos::number_of_the_block() const {
  return number_of_the_block_;
}

duration<double> HelpersThroughRos::time_in_the_box(std::uint64_t number_of_the_block) const {
  // 놓기 전의 블록에 대한 판정이 늦게 올 수 있다.
  if (!judgment_.has_value() || judgment_->number_of_the_placement != number_of_the_block) {
    return duration<double>(0.0);
  }
  return duration<double>(judgment_->seconds_in_the_box);
}

void HelpersThroughRos::begin_to_move_to_the_start_pose() {
  moving_ = new_errand(kLongestJourney);
  journey_.reset();
  rclcpp_action::Client<MoveToTheStartPose>::SendGoalOptions options;
  options.goal_response_callback = [this, errand = moving_](const GoalHandle::SharedPtr& accepted) {
    if (accepted == nullptr) {
      errand->is_done = false;
    } else if (errand == moving_) {
      journey_ = accepted;
    }
  };
  options.result_callback = [this, errand = moving_](const GoalHandle::WrappedResult& outcome) {
    errand->is_done = outcome.code == rclcpp_action::ResultCode::SUCCEEDED;
    if (!errand->is_done.value()) {
      RCLCPP_WARN(logger_, "시작 자세로 가지 못했다: %s", outcome.result->why_not.c_str());
    } else if (outcome.result->put_something_down) {
      RCLCPP_INFO(logger_, "물고 있던 것을 내려놓고 왔다");
    }
  };
  moving_client_->async_send_goal(MoveToTheStartPose::Goal(), options);
}

ProgressOfAnErrand HelpersThroughRos::moving() const {
  return progress_of(moving_);
}

void HelpersThroughRos::stop_moving() {
  if (journey_ != nullptr) {
    moving_client_->async_cancel_goal(journey_);
    journey_.reset();
  }
}

void HelpersThroughRos::ask_to_let_the_policy_drive() {
  progress_.attempt += 1;
  auto request = std::make_shared<SetBool::Request>();
  request->data = true;
  asking_ = new_errand(kLongestWaitForAnAnswer);
  ask<SetBool>(*driving_client_, request, [this, errand = asking_](const SetBool::Response& answer) {
    errand->is_done = answer.success;
    if (!answer.success) {
      RCLCPP_WARN(logger_, "감독이 정책에게 팔을 맡기지 않는다: %s", answer.message.c_str());
    }
  });
}

ProgressOfAnErrand HelpersThroughRos::asking_to_drive() const {
  return progress_of(asking_);
}

void HelpersThroughRos::let_the_policy_rest() {
  auto request = std::make_shared<SetBool::Request>();
  request->data = false;
  driving_client_->async_send_request(request);
}

void HelpersThroughRos::tell_who_works_now(const std::string& name_of_the_leaf) {
  progress_.header.stamp = clock_->now();
  progress_.leaf = name_of_the_leaf;
  progress_publisher_->publish(progress_);
}

HelpersThroughRos::SharedErrand HelpersThroughRos::new_errand(nanoseconds longest) const {
  return std::make_shared<Errand>(Errand{now() + longest, std::nullopt});
}

ProgressOfAnErrand HelpersThroughRos::progress_of(const SharedErrand& errand) const {
  if (errand == nullptr || (!errand->is_done.has_value() && now() <= errand->deadline)) {
    return ProgressOfAnErrand::kUnderWay;
  }
  if (errand->is_done.value_or(false)) {
    return ProgressOfAnErrand::kDone;
  }
  return ProgressOfAnErrand::kFailed;
}

}  // namespace so101
