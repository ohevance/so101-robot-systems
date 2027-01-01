#include "so101_task/leaves_of_the_tree.hpp"

namespace so101 {

namespace {

using BT::NodeStatus;
using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::nanoseconds;

constexpr const char* kLongestSeconds = "longest_s";
constexpr const char* kBlock = "block";
// 이만큼 이어서 있어야 넣은 것이다. 과제 환경의 판정과 같다.
constexpr duration<double> kTimeToStayInTheBox(1.0);

nanoseconds deadline_from(const BT::TreeNode& leaf, nanoseconds now);
std::uint64_t block_given_to(const BT::TreeNode& leaf);
NodeStatus status_from(ProgressOfAnErrand progress);

}  // namespace

SystemIsReady::SystemIsReady(const std::string& name, const BT::NodeConfig& config, HelpersOfTheTask* helpers)
    : BT::StatefulActionNode(name, config), helpers_(helpers) {
}

NodeStatus SystemIsReady::onStart() {
  deadline_ = deadline_from(*this, helpers_->now());
  helpers_->tell_who_works_now(registrationName());
  return onRunning();
}

NodeStatus SystemIsReady::onRunning() {
  const ModeOfTheSystem mode = helpers_->mode_of_the_system();
  if (mode == ModeOfTheSystem::kReady) {
    return NodeStatus::SUCCESS;
  }
  if (mode == ModeOfTheSystem::kStopped || helpers_->now() > deadline_) {
    return NodeStatus::FAILURE;
  }
  return NodeStatus::RUNNING;
}

void SystemIsReady::onHalted() {
}

PutANewBlock::PutANewBlock(const std::string& name, const BT::NodeConfig& config, HelpersOfTheTask* helpers)
    : BT::StatefulActionNode(name, config), helpers_(helpers) {
}

NodeStatus PutANewBlock::onStart() {
  helpers_->tell_who_works_now(registrationName());
  helpers_->begin_to_put_a_new_block();
  return onRunning();
}

NodeStatus PutANewBlock::onRunning() {
  const NodeStatus status = status_from(helpers_->putting_the_block());
  if (status == NodeStatus::SUCCESS) {
    setOutput(kBlock, helpers_->number_of_the_block());
  }
  return status;
}

void PutANewBlock::onHalted() {
}

MoveToTheStartPose::MoveToTheStartPose(const std::string& name, const BT::NodeConfig& config, HelpersOfTheTask* helpers)
    : BT::StatefulActionNode(name, config), helpers_(helpers) {
}

NodeStatus MoveToTheStartPose::onStart() {
  helpers_->tell_who_works_now(registrationName());
  helpers_->begin_to_move_to_the_start_pose();
  return onRunning();
}

NodeStatus MoveToTheStartPose::onRunning() {
  return status_from(helpers_->moving());
}

void MoveToTheStartPose::onHalted() {
  helpers_->stop_moving();
}

BlockIsInTheBox::BlockIsInTheBox(const std::string& name, const BT::NodeConfig& config, HelpersOfTheTask* helpers)
    : BT::ConditionNode(name, config), helpers_(helpers) {
}

NodeStatus BlockIsInTheBox::tick() {
  if (helpers_->time_in_the_box(block_given_to(*this)) >= kTimeToStayInTheBox) {
    return NodeStatus::SUCCESS;
  }
  return NodeStatus::FAILURE;
}

PolicyPutsTheBlockIntoTheBox::PolicyPutsTheBlockIntoTheBox(const std::string& name,
                                                           const BT::NodeConfig& config,
                                                           HelpersOfTheTask* helpers)
    : BT::StatefulActionNode(name, config), helpers_(helpers) {
}

NodeStatus PolicyPutsTheBlockIntoTheBox::onStart() {
  number_of_the_block_ = block_given_to(*this);
  deadline_ = deadline_from(*this, helpers_->now());
  was_seen_driving_ = false;
  helpers_->ask_to_let_the_policy_drive();
  // 맡긴 뒤에 알린다. 소식에 적히는 시도의 번호가 이번 것이 되게 한다.
  helpers_->tell_who_works_now(registrationName());
  return NodeStatus::RUNNING;
}

NodeStatus PolicyPutsTheBlockIntoTheBox::onRunning() {
  const NodeStatus asked = status_from(helpers_->asking_to_drive());
  if (asked != NodeStatus::SUCCESS) {
    return asked;
  }
  if (helpers_->time_in_the_box(number_of_the_block_) >= kTimeToStayInTheBox) {
    helpers_->let_the_policy_rest();
    return NodeStatus::SUCCESS;
  }
  if (a_fault_has_ended_the_drive()) {
    return NodeStatus::FAILURE;
  }
  if (helpers_->now() > deadline_) {
    helpers_->let_the_policy_rest();
    return NodeStatus::FAILURE;
  }
  return NodeStatus::RUNNING;
}

void PolicyPutsTheBlockIntoTheBox::onHalted() {
  helpers_->let_the_policy_rest();
}

bool PolicyPutsTheBlockIntoTheBox::a_fault_has_ended_the_drive() {
  const ModeOfTheSystem mode = helpers_->mode_of_the_system();
  if (mode == ModeOfTheSystem::kRunning) {
    was_seen_driving_ = true;
    return false;
  }
  return was_seen_driving_ || mode != ModeOfTheSystem::kReady;
}

void register_the_leaves(BT::BehaviorTreeFactory& factory, HelpersOfTheTask& helpers) {
  const BT::PortsList no_ports = {};
  const BT::PortsList longest_wait = {
      BT::InputPort<double>(kLongestSeconds, "이만큼 기다려도 준비되지 않으면 그만둔다(초)")};
  const BT::PortsList block_that_was_put = {BT::OutputPort<std::uint64_t>(kBlock, "놓은 블록의 번호")};
  const BT::PortsList block_to_look_at = {BT::InputPort<std::uint64_t>(kBlock, "볼 블록의 번호")};
  const BT::PortsList block_and_longest_drive = {
      BT::InputPort<std::uint64_t>(kBlock, "넣을 블록의 번호"),
      BT::InputPort<double>(kLongestSeconds, "이만큼 해도 넣지 못하면 그만둔다(초)")};
  factory.registerNodeType<SystemIsReady>("SystemIsReady", longest_wait, &helpers);
  factory.registerNodeType<PutANewBlock>("PutANewBlock", block_that_was_put, &helpers);
  factory.registerNodeType<MoveToTheStartPose>("MoveToTheStartPose", no_ports, &helpers);
  factory.registerNodeType<BlockIsInTheBox>("BlockIsInTheBox", block_to_look_at, &helpers);
  factory.registerNodeType<PolicyPutsTheBlockIntoTheBox>(
      "PolicyPutsTheBlockIntoTheBox", block_and_longest_drive, &helpers);
}

namespace {

// 트리의 파일에 적지 않았으면 예외를 던진다. 끝없이 기다리는 잎을 만들지 않으려는 것이다.
nanoseconds deadline_from(const BT::TreeNode& leaf, nanoseconds now) {
  const double longest_seconds = leaf.getInput<double>(kLongestSeconds).value();
  return now + duration_cast<nanoseconds>(duration<double>(longest_seconds));
}

std::uint64_t block_given_to(const BT::TreeNode& leaf) {
  return leaf.getInput<std::uint64_t>(kBlock).value();
}

NodeStatus status_from(ProgressOfAnErrand progress) {
  switch (progress) {
    case ProgressOfAnErrand::kUnderWay:
      return NodeStatus::RUNNING;
    case ProgressOfAnErrand::kDone:
      return NodeStatus::SUCCESS;
    case ProgressOfAnErrand::kFailed:
      break;
  }
  return NodeStatus::FAILURE;
}

}  // namespace

}  // namespace so101
