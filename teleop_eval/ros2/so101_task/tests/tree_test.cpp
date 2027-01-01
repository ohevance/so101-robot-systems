// 트리의 파일(trees/put_a_block_into_the_box.xml)을 그대로 읽어, 가짜 세계에서 돌려 본다.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <deque>
#include <string>
#include <vector>

#include "so101_task/leaves_of_the_tree.hpp"

namespace so101 {
namespace {

using std::chrono::duration;
using std::chrono::milliseconds;
using std::chrono::nanoseconds;
using std::chrono::seconds;
using testing::ElementsAre;

constexpr milliseconds kTimeBetweenTwoTicks(20);
constexpr std::uint64_t kBlock = 7;

enum class Turn : std::uint8_t {
  // 3초 만에 넣는다.
  kPutsItIn,
  // 끝내 넣지 못한다.
  kNeverPutsItIn,
  // 1초 만에 고장이 나고, 2초 뒤에 되살아난다.
  kBreaksDown,
  // 넣은 순간에 고장이 난다.
  kBreaksDownWithTheBlockInTheBox,
};

struct WhatHappened {
  // 일을 시작한 차례대로.
  std::vector<std::string> leaves;
  // 정책이 움직이기 시작한 때마다, 바로 앞에 일한 잎.
  std::vector<std::string> leaves_before_each_drive;
  // 정책이 움직인다는 소식을 낸 때마다, 그때까지 맡긴 횟수.
  std::vector<int> drives_told;
  int blocks_put = 0;
  int drives = 0;
  bool policy_is_resting = true;
};

// 대본대로 움직이는 세계. 시간은 tick마다 20ms씩 간다.
class WorldWithAScript : public HelpersOfTheTask {
 public:
  explicit WorldWithAScript(std::deque<Turn> script) : script_(std::move(script)) {
  }

  void let_the_time_pass() {
    now_ += kTimeBetweenTwoTicks;
  }

  void stop_the_system() {
    is_stopped_ = true;
  }

  void let_the_next_journey_fail() {
    next_journey_fails_ = true;
  }

  [[nodiscard]] const WhatHappened& what_happened() const {
    return happened_;
  }

  [[nodiscard]] nanoseconds now() const override {
    return now_;
  }

  [[nodiscard]] ModeOfTheSystem mode_of_the_system() const override {
    if (is_stopped_) {
      return ModeOfTheSystem::kStopped;
    }
    if (has_broken_down()) {
      if (now_ - time_of_the_drive_ < seconds(3)) {
        return ModeOfTheSystem::kRecovering;
      }
      return ModeOfTheSystem::kReady;
    }
    if (!happened_.policy_is_resting) {
      return ModeOfTheSystem::kRunning;
    }
    return ModeOfTheSystem::kReady;
  }

  void begin_to_put_a_new_block() override {
    happened_.blocks_put += 1;
  }

  [[nodiscard]] ProgressOfAnErrand putting_the_block() const override {
    return ProgressOfAnErrand::kDone;
  }

  [[nodiscard]] std::uint64_t number_of_the_block() const override {
    return kBlock;
  }

  [[nodiscard]] duration<double> time_in_the_box(std::uint64_t number_of_the_block) const override {
    EXPECT_EQ(number_of_the_block, kBlock);
    const nanoseconds time_since_the_drive = now_ - time_of_the_drive_;
    if (happened_.drives == 0) {
      return duration<double>(0.0);
    }
    if (turn_ == Turn::kPutsItIn && time_since_the_drive > seconds(3)) {
      return time_since_the_drive - seconds(3);
    }
    if (turn_ == Turn::kBreaksDownWithTheBlockInTheBox && time_since_the_drive > milliseconds(900)) {
      return time_since_the_drive - milliseconds(900);
    }
    return duration<double>(0.0);
  }

  void begin_to_move_to_the_start_pose() override {
    time_of_the_journey_ = now_;
    this_journey_fails_ = next_journey_fails_ || mode_of_the_system() != ModeOfTheSystem::kReady;
    next_journey_fails_ = false;
  }

  [[nodiscard]] ProgressOfAnErrand moving() const override {
    if (this_journey_fails_) {
      return ProgressOfAnErrand::kFailed;
    }
    if (now_ - time_of_the_journey_ < milliseconds(500)) {
      return ProgressOfAnErrand::kUnderWay;
    }
    return ProgressOfAnErrand::kDone;
  }

  void stop_moving() override {
  }

  void ask_to_let_the_policy_drive() override {
    EXPECT_EQ(mode_of_the_system(), ModeOfTheSystem::kReady);
    ASSERT_FALSE(script_.empty()) << "대본보다 많이 움직이려 한다";
    turn_ = script_.front();
    script_.pop_front();
    happened_.drives += 1;
    time_of_the_drive_ = now_;
    happened_.policy_is_resting = false;
  }

  [[nodiscard]] ProgressOfAnErrand asking_to_drive() const override {
    return ProgressOfAnErrand::kDone;
  }

  void let_the_policy_rest() override {
    happened_.policy_is_resting = true;
  }

  void tell_who_works_now(const std::string& name_of_the_leaf) override {
    if (name_of_the_leaf == "PolicyPutsTheBlockIntoTheBox" && !happened_.leaves.empty()) {
      happened_.leaves_before_each_drive.push_back(happened_.leaves.back());
      happened_.drives_told.push_back(happened_.drives);
    }
    happened_.leaves.push_back(name_of_the_leaf);
  }

 private:
  [[nodiscard]] bool has_broken_down() const {
    const bool is_a_turn_that_breaks = turn_ == Turn::kBreaksDown || turn_ == Turn::kBreaksDownWithTheBlockInTheBox;
    return happened_.drives > 0 && is_a_turn_that_breaks && now_ - time_of_the_drive_ >= seconds(1);
  }

  WhatHappened happened_;
  std::deque<Turn> script_;
  Turn turn_ = Turn::kNeverPutsItIn;
  nanoseconds now_ = nanoseconds(0);
  nanoseconds time_of_the_drive_ = nanoseconds(0);
  nanoseconds time_of_the_journey_ = nanoseconds(0);
  bool is_stopped_ = false;
  bool next_journey_fails_ = false;
  bool this_journey_fails_ = false;
};

BT::NodeStatus outcome_in(WorldWithAScript& world) {
  constexpr int kMostTicks = 20'000;
  BT::BehaviorTreeFactory factory;
  register_the_leaves(factory, world);
  factory.registerBehaviorTreeFromFile(PATH_OF_THE_TREE);
  BT::Tree tree = factory.createTree("PutABlockIntoTheBox");
  for (int i = 0; i < kMostTicks; i += 1) {
    const BT::NodeStatus status = tree.tickOnce();
    if (status != BT::NodeStatus::RUNNING) {
      return status;
    }
    world.let_the_time_pass();
  }
  ADD_FAILURE() << "끝나지 않는다";
  return BT::NodeStatus::IDLE;
}

TEST(TreeOfABlock, OneGoodTurnIsEnough) {
  WorldWithAScript world({Turn::kPutsItIn});
  EXPECT_EQ(outcome_in(world), BT::NodeStatus::SUCCESS);
  EXPECT_THAT(world.what_happened().leaves,
              ElementsAre("SystemIsReady",
                          "MoveToTheStartPose",
                          "PutANewBlock",
                          "SystemIsReady",
                          "MoveToTheStartPose",
                          "PolicyPutsTheBlockIntoTheBox"));
  EXPECT_TRUE(world.what_happened().policy_is_resting);
}

TEST(TreeOfABlock, ABlockThatWasNotPutInIsTriedAgainWhereItLies) {
  WorldWithAScript world({Turn::kNeverPutsItIn, Turn::kPutsItIn});
  EXPECT_EQ(outcome_in(world), BT::NodeStatus::SUCCESS);
  EXPECT_EQ(world.what_happened().drives, 2);
  EXPECT_EQ(world.what_happened().blocks_put, 1);
}

TEST(TreeOfABlock, ThreeBadTurnsAreTheEnd) {
  WorldWithAScript world({Turn::kNeverPutsItIn, Turn::kNeverPutsItIn, Turn::kNeverPutsItIn});
  EXPECT_EQ(outcome_in(world), BT::NodeStatus::FAILURE);
  EXPECT_EQ(world.what_happened().drives, 3);
  EXPECT_TRUE(world.what_happened().policy_is_resting);
}

TEST(TreeOfABlock, AFaultIsWaitedOutAndTheWorkGoesOn) {
  WorldWithAScript world({Turn::kBreaksDown, Turn::kPutsItIn});
  EXPECT_EQ(outcome_in(world), BT::NodeStatus::SUCCESS);
  EXPECT_EQ(world.what_happened().drives, 2);
}

TEST(TreeOfABlock, ABlockThatWentInJustBeforeTheFaultIsNotTriedAgain) {
  WorldWithAScript world({Turn::kBreaksDownWithTheBlockInTheBox});
  EXPECT_EQ(outcome_in(world), BT::NodeStatus::SUCCESS);
  EXPECT_EQ(world.what_happened().drives, 1);
}

TEST(TreeOfABlock, NothingMovesAfterAStop) {
  WorldWithAScript world({});
  world.stop_the_system();
  EXPECT_EQ(outcome_in(world), BT::NodeStatus::FAILURE);
  EXPECT_EQ(world.what_happened().drives, 0);
  EXPECT_EQ(world.what_happened().blocks_put, 0);
}

TEST(TreeOfABlock, AJourneyThatFailedIsMadeAgain) {
  WorldWithAScript world({Turn::kPutsItIn});
  world.let_the_next_journey_fail();
  EXPECT_EQ(outcome_in(world), BT::NodeStatus::SUCCESS);
  EXPECT_EQ(world.what_happened().drives, 1);
}

TEST(TreeOfABlock, TheNewsOfADriveCarriesItsOwnNumber) {
  WorldWithAScript world({Turn::kNeverPutsItIn, Turn::kBreaksDown, Turn::kPutsItIn});
  EXPECT_EQ(outcome_in(world), BT::NodeStatus::SUCCESS);
  EXPECT_THAT(world.what_happened().drives_told, ElementsAre(1, 2, 3));
}

TEST(TreeOfABlock, ThePolicyAlwaysBeginsAtTheStartPose) {
  WorldWithAScript world({Turn::kNeverPutsItIn, Turn::kBreaksDown, Turn::kPutsItIn});
  EXPECT_EQ(outcome_in(world), BT::NodeStatus::SUCCESS);
  EXPECT_THAT(world.what_happened().leaves_before_each_drive,
              ElementsAre("MoveToTheStartPose", "MoveToTheStartPose", "MoveToTheStartPose"));
}

}  // namespace
}  // namespace so101
