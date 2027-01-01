#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "so101_interfaces/action/move_to_the_start_pose.hpp"
#include "so101_interfaces/msg/block_judgment.hpp"
#include "so101_interfaces/msg/supervisor_state.hpp"
#include "so101_interfaces/msg/task_progress.hpp"
#include "so101_interfaces/srv/place_the_block.hpp"
#include "so101_task/helpers_of_the_task.hpp"
#include "std_srvs/srv/set_bool.hpp"

namespace so101 {

// 책상 위에 블록을 놓을 자리(m)와 방향(rad).
struct PlaceOfABlock {
  double forward;
  double left;
  double turn;
};

// 감독, 옮기는 노드, 시뮬레이션에 ROS로 부탁한다. 노드의 executor가 도는 스레드에서만 부른다.
class HelpersThroughRos : public HelpersOfTheTask {
 public:
  // places는 차례로 놓을 자리들이다. 다 놓으면 처음부터 다시 쓴다.
  HelpersThroughRos(rclcpp::Node& node, std::vector<PlaceOfABlock> places);

  // 부탁할 노드가 모두 있을 때까지 기다린다. 끝내 없으면 예외를 던진다.
  void wait_for_the_others();
  // 다음 블록으로 넘어간다. 시도를 0부터 다시 센다.
  void begin_the_block(std::uint32_t number_of_the_block);
  [[nodiscard]] std::uint32_t attempts() const;

  [[nodiscard]] std::chrono::nanoseconds now() const override;
  [[nodiscard]] ModeOfTheSystem mode_of_the_system() const override;
  void begin_to_put_a_new_block() override;
  [[nodiscard]] ProgressOfAnErrand putting_the_block() const override;
  [[nodiscard]] std::uint64_t number_of_the_block() const override;
  [[nodiscard]] std::chrono::duration<double> time_in_the_box(std::uint64_t number_of_the_block) const override;
  void begin_to_move_to_the_start_pose() override;
  [[nodiscard]] ProgressOfAnErrand moving() const override;
  void stop_moving() override;
  void ask_to_let_the_policy_drive() override;
  [[nodiscard]] ProgressOfAnErrand asking_to_drive() const override;
  void let_the_policy_rest() override;
  void tell_who_works_now(const std::string& name_of_the_leaf) override;

 private:
  using BlockJudgment = so101_interfaces::msg::BlockJudgment;
  using MoveToTheStartPose = so101_interfaces::action::MoveToTheStartPose;
  using GoalHandle = rclcpp_action::ClientGoalHandle<MoveToTheStartPose>;
  using PlaceTheBlock = so101_interfaces::srv::PlaceTheBlock;
  using SetBool = std_srvs::srv::SetBool;
  using SupervisorState = so101_interfaces::msg::SupervisorState;
  using TaskProgress = so101_interfaces::msg::TaskProgress;

  // 부탁 하나. 늦게 온 앞의 답이 뒤의 부탁을 끝낸 것으로 만들지 않게, 부탁마다 새로 만들어 답하는 쪽과 함께 갖는다.
  struct Errand {
    std::chrono::nanoseconds deadline;
    std::optional<bool> is_done;
  };

  using SharedErrand = std::shared_ptr<Errand>;

  [[nodiscard]] SharedErrand new_errand(std::chrono::nanoseconds longest) const;
  [[nodiscard]] ProgressOfAnErrand progress_of(const SharedErrand& errand) const;

  rclcpp::Logger logger_;
  rclcpp::Clock::SharedPtr clock_;
  std::vector<PlaceOfABlock> places_;
  std::size_t blocks_put_ = 0;
  std::optional<SupervisorState> state_;
  std::optional<BlockJudgment> judgment_;
  std::uint64_t number_of_the_block_ = 0;
  TaskProgress progress_;
  SharedErrand putting_;
  SharedErrand moving_;
  SharedErrand asking_;
  GoalHandle::SharedPtr journey_;

  rclcpp::Subscription<SupervisorState>::SharedPtr state_subscription_;
  rclcpp::Subscription<BlockJudgment>::SharedPtr judgment_subscription_;
  rclcpp::Publisher<TaskProgress>::SharedPtr progress_publisher_;
  rclcpp::Client<PlaceTheBlock>::SharedPtr placing_client_;
  rclcpp::Client<SetBool>::SharedPtr driving_client_;
  rclcpp_action::Client<MoveToTheStartPose>::SharedPtr moving_client_;
};

}  // namespace so101
