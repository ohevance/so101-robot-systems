#pragma once

#include <chrono>
#include <cstdint>
#include <string>

#include "behaviortree_cpp/bt_factory.h"
#include "so101_task/helpers_of_the_task.hpp"

namespace so101 {

// 행동 트리의 잎들. 잎 하나는 한 가지 일만 하고, 되었는지(SUCCESS), 안 되었는지(FAILURE), 하는 중인지(RUNNING)만
// 말한다. 안 되었을 때 무엇을 할지는 잎이 아니라 트리(trees/*.xml)가 정한다.

// 모든 부분이 멀쩡해질 때까지 기다린다. 사람이 멈췄거나 시간이 다 되면 안 된 것이다.
class SystemIsReady : public BT::StatefulActionNode {
 public:
  SystemIsReady(const std::string& name, const BT::NodeConfig& config, HelpersOfTheTask* helpers);
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

 private:
  HelpersOfTheTask* helpers_;
  std::chrono::nanoseconds deadline_ = std::chrono::nanoseconds(0);
};

class PutANewBlock : public BT::StatefulActionNode {
 public:
  PutANewBlock(const std::string& name, const BT::NodeConfig& config, HelpersOfTheTask* helpers);
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

 private:
  HelpersOfTheTask* helpers_;
};

class MoveToTheStartPose : public BT::StatefulActionNode {
 public:
  MoveToTheStartPose(const std::string& name, const BT::NodeConfig& config, HelpersOfTheTask* helpers);
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

 private:
  HelpersOfTheTask* helpers_;
};

class BlockIsInTheBox : public BT::ConditionNode {
 public:
  BlockIsInTheBox(const std::string& name, const BT::NodeConfig& config, HelpersOfTheTask* helpers);
  BT::NodeStatus tick() override;

 private:
  HelpersOfTheTask* helpers_;
};

// 정책에게 팔을 맡기고, 블록이 상자 안에 1초 있을 때까지 기다린다. 고장이 나거나 시간이 다 되면 안 된 것이다.
// 어떻게 끝나든 정책을 쉬게 한다. 고장이 났으면 감독이 이미 쉬게 했다.
class PolicyPutsTheBlockIntoTheBox : public BT::StatefulActionNode {
 public:
  PolicyPutsTheBlockIntoTheBox(const std::string& name, const BT::NodeConfig& config, HelpersOfTheTask* helpers);
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

 private:
  [[nodiscard]] bool a_fault_has_ended_the_drive();

  HelpersOfTheTask* helpers_;
  std::uint64_t number_of_the_block_ = 0;
  std::chrono::nanoseconds deadline_ = std::chrono::nanoseconds(0);
  // 감독의 소식은 조금 늦게 온다. 맡긴 바로 뒤에 아직 '준비됨'인 것은 고장이 아니다.
  bool was_seen_driving_ = false;
};

// 트리에서 쓰는 이름으로 잎들을 등록한다. helpers는 트리보다 오래 살아야 한다.
void register_the_leaves(BT::BehaviorTreeFactory& factory, HelpersOfTheTask& helpers);

}  // namespace so101
