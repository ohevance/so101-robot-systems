// 블록을 하나씩 놓고, 행동 트리의 차례대로 상자에 넣는 노드. 블록마다 한 줄을 표로 남긴다.
//
//   ros2 run so101_task put_the_blocks_into_the_box --ros-args -p blocks:=10 -p places:=<자리.csv> -p table:=<표.csv>
//
// 자리의 표는 forward,left,turn(m, m, rad)의 세 칸이고 첫 줄은 이름이다. 트리의 파일은 tree로 바꿀 수 있다.

#include <chrono>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "behaviortree_cpp/bt_factory.h"
#include "rclcpp/rclcpp.hpp"
#include "so101_task/helpers_through_ros.hpp"
#include "so101_task/leaves_of_the_tree.hpp"

namespace so101 {

namespace {

using std::chrono::duration;
using std::chrono::steady_clock;

constexpr double kTicksInASecond = 50.0;

struct OutcomeOfABlock {
  int number;
  bool is_in_the_box;
  std::uint32_t attempts;
  double seconds;
};

std::vector<PlaceOfABlock> places_in(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    throw std::invalid_argument("자리의 표를 열 수 없다: " + path);
  }
  std::vector<PlaceOfABlock> places;
  std::string line;
  std::getline(file, line);
  while (std::getline(file, line)) {
    std::istringstream words(line);
    PlaceOfABlock place = {};
    char comma = '\0';
    if (!(words >> place.forward >> comma >> place.left >> comma >> place.turn)) {
      throw std::invalid_argument("자리의 표에 읽을 수 없는 줄이 있다: " + line);
    }
    places.push_back(place);
  }
  return places;
}

void write_the_table(const std::string& path, const std::vector<OutcomeOfABlock>& outcomes) {
  std::ofstream file(path);
  file << "block,is_in_the_box,attempts,seconds\n";
  for (const OutcomeOfABlock& outcome : outcomes) {
    file << outcome.number << ',' << outcome.is_in_the_box << ',' << outcome.attempts << ',' << outcome.seconds << '\n';
  }
  if (!file) {
    throw std::runtime_error("표를 쓰지 못했다: " + path);
  }
}

// 트리가 끝날 때까지, ROS의 소식을 받고 트리를 한 번 짚는 것을 되풀이한다. Ctrl+C를 누르면 하던 일을 멈춘다.
BT::NodeStatus tick_until_the_end(BT::Tree& tree, rclcpp::Executor& executor) {
  rclcpp::WallRate rate(kTicksInASecond);
  while (rclcpp::ok()) {
    executor.spin_some();
    const BT::NodeStatus status = tree.tickOnce();
    if (status != BT::NodeStatus::RUNNING) {
      return status;
    }
    rate.sleep();
  }
  tree.haltTree();
  return BT::NodeStatus::FAILURE;
}

int put_the_blocks(const std::shared_ptr<rclcpp::Node>& node) {
  const std::string usual_tree =
      ament_index_cpp::get_package_share_directory("so101_task") + "/trees/put_a_block_into_the_box.xml";
  const std::string path_of_the_tree = node->declare_parameter<std::string>("tree", usual_tree);
  const int blocks = static_cast<int>(node->declare_parameter<int>("blocks"));
  const std::string path_of_the_table = node->declare_parameter<std::string>("table");
  HelpersThroughRos helpers(*node, places_in(node->declare_parameter<std::string>("places")));
  helpers.wait_for_the_others();
  BT::BehaviorTreeFactory factory;
  register_the_leaves(factory, helpers);
  factory.registerBehaviorTreeFromFile(path_of_the_tree);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  std::vector<OutcomeOfABlock> outcomes;
  for (int number = 1; number <= blocks && rclcpp::ok(); number += 1) {
    helpers.begin_the_block(static_cast<std::uint32_t>(number));
    BT::Tree tree = factory.createTree("PutABlockIntoTheBox");
    const steady_clock::time_point started_at = steady_clock::now();
    const bool is_in_the_box = tick_until_the_end(tree, executor) == BT::NodeStatus::SUCCESS;
    const double seconds = duration<double>(steady_clock::now() - started_at).count();
    outcomes.push_back({number, is_in_the_box, helpers.attempts(), seconds});
    write_the_table(path_of_the_table, outcomes);
    std::string outcome = "넣지 못함";
    if (is_in_the_box) {
      outcome = "넣음";
    }
    RCLCPP_INFO(node->get_logger(),
                "블록 %d/%d: %s, 정책이 %u번 움직임, %.1f초",
                number,
                blocks,
                outcome.c_str(),
                helpers.attempts(),
                seconds);
    if (helpers.mode_of_the_system() == ModeOfTheSystem::kStopped) {
      RCLCPP_ERROR(node->get_logger(), "시스템이 멈춰 있다. 사람이 풀어야 한다.");
      return 1;
    }
  }
  return 0;
}

}  // namespace

}  // namespace so101

int main(int number_of_arguments, char** arguments) {
  rclcpp::init(number_of_arguments, arguments);
  const auto node = std::make_shared<rclcpp::Node>("task_of_the_arm");
  int exit_code = 1;
  try {
    exit_code = so101::put_the_blocks(node);
  } catch (const std::exception& failure) {
    RCLCPP_ERROR(node->get_logger(), "멈춤: %s", failure.what());
  }
  rclcpp::shutdown();
  return exit_code;
}
