#include "so101_hardware/so101_arm.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "description_for_the_tests.hpp"
#include "hardware_interface/hardware_component.hpp"
#include "lifecycle_msgs/msg/state.hpp"
#include "motor_bus_stand_in/stand_in_bus.hpp"
#include "rclcpp/rclcpp.hpp"

// 드라이버를 가짜 모터에 이어, controller_manager가 부르는 차례대로 불러 본다.
namespace so101 {
namespace {

using hardware_interface::return_type;
using lifecycle_msgs::msg::State;
using motor_bus::OrderToAMotor;
using motor_bus::PresentStateOfAMotor;
using testing::DoubleNear;

constexpr int kMostCyclesWithoutAnAnswer = 3;
// 눈금 하나의 반(0.044도)보다 조금 크다.
constexpr double kHalfATick = 0.0008;

std::vector<int> places_inside_the_calibration() {
  return {1983, 592, 3020, 2755, 2012, 2052};
}

class ArmForATest {
 public:
  ArmForATest() : port_(testing::TempDir() + "so101_arm_" + name_of_the_test() + "_" + std::to_string(getpid())) {
    motors_ = std::make_unique<motor_bus::StandInBus>(port_, std::vector<std::uint8_t>{1, 2, 3, 4, 5, 6});
    put_the_motors_at(places_inside_the_calibration());
  }

  hardware_interface::HardwareComponent& start_with(bool goes_limp_when_deactivated) {
    WhatToDescribe wanted = {};
    wanted.port = port_;
    wanted.most_cycles_without_an_answer = kMostCyclesWithoutAnAnswer;
    wanted.goes_limp_when_deactivated = goes_limp_when_deactivated;
    hardware_interface::HardwareComponentParams params;
    params.hardware_info = hardware_in(description_of_the_arm(wanted));
    params.clock = std::make_shared<rclcpp::Clock>();
    params.executor = executor_;
    driver_ = std::make_unique<hardware_interface::HardwareComponent>(std::make_unique<So101Arm>());
    driver_->initialize(params);
    states_ = driver_->export_state_interfaces();
    commands_ = driver_->export_command_interfaces();
    return *driver_;
  }

  motor_bus::StandInBus& motors() {
    return *motors_;
  }

  void put_the_motors_at(const std::vector<int>& places) {
    std::vector<PresentStateOfAMotor> states;
    for (const int place : places) {
      PresentStateOfAMotor state = {};
      state.position_in_ticks = place;
      state.voltage_in_volts = 12.4;
      state.temperature_in_celsius = 31;
      states.push_back(state);
    }
    motors_->show(states);
  }

  [[nodiscard]] double state(const std::string& name) const {
    for (const auto& interface : states_) {
      if (interface->get_name() == name) {
        return interface->get_optional().value();
      }
    }
    throw std::out_of_range(name);
  }

  void command(const std::string& joint, double angle) {
    for (const auto& interface : commands_) {
      if (interface->get_name() == joint + "/position") {
        ASSERT_TRUE(interface->set_value(angle));
        return;
      }
    }
    throw std::out_of_range(joint);
  }

  [[nodiscard]] double commanded(const std::string& joint) const {
    for (const auto& interface : commands_) {
      if (interface->get_name() == joint + "/position") {
        return interface->get_optional().value();
      }
    }
    throw std::out_of_range(joint);
  }

  return_type read() {
    return driver_->read(rclcpp::Clock().now(), rclcpp::Duration::from_seconds(0.01));
  }

  return_type write() {
    return driver_->write(rclcpp::Clock().now(), rclcpp::Duration::from_seconds(0.01));
  }

  // 여럿에게 쓰는 요청에는 답이 없다. 뒤에 상태를 물어 답을 받으면 앞의 것은 닿은 것이다.
  std::vector<OrderToAMotor> orders_after_a_write() {
    EXPECT_EQ(write(), return_type::OK);
    EXPECT_EQ(read(), return_type::OK);
    return motors_->orders();
  }

 private:
  static std::string name_of_the_test() {
    return testing::UnitTest::GetInstance()->current_test_info()->name();
  }

  std::string port_;
  std::unique_ptr<motor_bus::StandInBus> motors_;
  std::shared_ptr<rclcpp::Executor> executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  std::unique_ptr<hardware_interface::HardwareComponent> driver_;
  std::vector<hardware_interface::StateInterface::ConstSharedPtr> states_;
  std::vector<hardware_interface::CommandInterface::SharedPtr> commands_;
};

class So101ArmTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    rclcpp::init(0, nullptr);
  }

  static void TearDownTestSuite() {
    rclcpp::shutdown();
  }
};

bool every_motor_holds(const std::vector<OrderToAMotor>& orders) {
  return std::all_of(orders.begin(), orders.end(), [](const OrderToAMotor& order) {
    return order.holds_its_place;
  });
}

bool no_motor_holds(const std::vector<OrderToAMotor>& orders) {
  return std::none_of(orders.begin(), orders.end(), [](const OrderToAMotor& order) {
    return order.holds_its_place;
  });
}

TEST_F(So101ArmTest, FindsTheMotorsWithoutGivingThemForce) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  EXPECT_EQ(driver.configure().id(), State::PRIMARY_STATE_INACTIVE);
  EXPECT_TRUE(no_motor_holds(arm.motors().orders()));
  // 1983 눈금은 -5.05도다.
  EXPECT_THAT(arm.state("shoulder_pan/position"), DoubleNear(-0.08823, 1e-5));
  EXPECT_THAT(arm.state("gripper/voltage"), DoubleNear(12.4, 1e-9));
  EXPECT_THAT(arm.state("gripper/temperature"), DoubleNear(31.0, 1e-9));
}

TEST_F(So101ArmTest, DoesNotStartWhenAMotorIsMissing) {
  ArmForATest arm;
  arm.motors().silence(4);
  EXPECT_EQ(arm.start_with(false).configure().id(), State::PRIMARY_STATE_UNCONFIGURED);
}

// 시험에서는 포트를 0.5초까지 기다린다.
TEST_F(So101ArmTest, DoesNotStartWithoutAPort) {
  ArmForATest arm;
  arm.motors().unplug();
  EXPECT_EQ(arm.start_with(false).configure().id(), State::PRIMARY_STATE_UNCONFIGURED);
}

TEST_F(So101ArmTest, WaitsForAPortThatAppearsLater) {
  ArmForATest arm;
  arm.motors().unplug();
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  std::thread hand_that_plugs_it_in([&arm]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    arm.motors().plug_in();
  });
  EXPECT_EQ(driver.configure().id(), State::PRIMARY_STATE_INACTIVE);
  hand_that_plugs_it_in.join();
}

// 켜는 순간에 팔이 움직이면 안 된다. 힘을 줄 때 모터의 목표가 지금 자리여야 한다.
TEST_F(So101ArmTest, HoldsThePresentPlaceWhenItIsActivated) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();
  ASSERT_EQ(driver.activate().id(), State::PRIMARY_STATE_ACTIVE);
  const std::vector<OrderToAMotor> orders = arm.motors().orders();
  EXPECT_TRUE(every_motor_holds(orders));
  const std::vector<int> places = places_inside_the_calibration();
  for (std::size_t i = 0; i < places.size(); i += 1) {
    EXPECT_EQ(orders.at(i).goal_in_ticks, places.at(i)) << "모터 " << i + 1;
  }
  EXPECT_THAT(arm.commanded("shoulder_pan"), DoubleNear(arm.state("shoulder_pan/position"), 1e-12));
}

// 보정한 범위에서 50눈금까지 벗어난 것은 켜고, 51눈금이면 켜지 않는다. 다른 팔의 보정 값일 수 있다.
TEST_F(So101ArmTest, DoesNotActivateFarOutsideTheCalibration) {
  constexpr int kLowestTicksOfTheShoulder = 765;
  std::vector<int> places = places_inside_the_calibration();
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();

  places.at(0) = kLowestTicksOfTheShoulder - 51;
  arm.put_the_motors_at(places);
  EXPECT_NE(driver.activate().id(), State::PRIMARY_STATE_ACTIVE);
  EXPECT_TRUE(no_motor_holds(arm.motors().orders()));

  places.at(0) = kLowestTicksOfTheShoulder - 50;
  arm.put_the_motors_at(places);
  driver.configure();
  EXPECT_EQ(driver.activate().id(), State::PRIMARY_STATE_ACTIVE);
}

TEST_F(So101ArmTest, SendsTheCommandsAsTicks) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();
  driver.activate();
  arm.command("shoulder_pan", 0.5);
  arm.command("gripper", 100.0);
  const std::vector<OrderToAMotor> orders = arm.orders_after_a_write();
  // 0.5rad ÷ (2π/4095) = 325.9 눈금. 2040.5에서 그만큼 위다.
  EXPECT_EQ(orders.at(0).goal_in_ticks, 2366);
  // 범위를 넘는 명령은 끝에서 멈춘다.
  EXPECT_EQ(orders.at(5).goal_in_ticks, 3497);
}

TEST_F(So101ArmTest, KeepsTheLastGoalWhenTheCommandIsNotANumber) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();
  driver.activate();
  arm.command("elbow_flex", std::numeric_limits<double>::quiet_NaN());
  EXPECT_EQ(arm.orders_after_a_write().at(2).goal_in_ticks, places_inside_the_calibration().at(2));
}

TEST_F(So101ArmTest, ShowsWhereTheMotorsAre) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();
  driver.activate();
  std::vector<int> places = places_inside_the_calibration();
  places.at(5) = 3497;
  arm.put_the_motors_at(places);
  ASSERT_EQ(arm.read(), return_type::OK);
  // 다 벌린 집게는 100도(1.7453rad)다.
  EXPECT_THAT(arm.state("gripper/position"), DoubleNear(1.7453, kHalfATick));
}

// 모터 하나가 잠깐 답하지 않는 것은 넘어간다. 정한 주기(여기서는 3)를 넘기면 고장이다.
TEST_F(So101ArmTest, TellsAFaultWhenAMotorIsSilentForTooLong) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();
  driver.activate();
  arm.motors().silence(2);
  for (int i = 0; i < kMostCyclesWithoutAnAnswer; i += 1) {
    EXPECT_EQ(arm.read(), return_type::OK) << i + 1 << "번째 주기";
  }
  EXPECT_EQ(arm.read(), return_type::ERROR);
}

TEST_F(So101ArmTest, ForgetsTheSilenceWhenTheMotorAnswersAgain) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();
  driver.activate();
  for (int i = 0; i < 3; i += 1) {
    arm.motors().silence(2);
    EXPECT_EQ(arm.read(), return_type::OK);
    EXPECT_EQ(arm.read(), return_type::OK);
    arm.motors().let_it_answer_again(2);
    EXPECT_EQ(arm.read(), return_type::OK);
  }
}

// 케이블이 빠지면 기다리지 않고 고장이라고 한다. 다시 꽂으면 처음부터 다시 켤 수 있어야 한다.
TEST_F(So101ArmTest, WorksAgainAfterTheCableWasPulled) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();
  driver.activate();
  arm.motors().unplug();
  EXPECT_EQ(arm.read(), return_type::ERROR);
  EXPECT_EQ(driver.error().id(), State::PRIMARY_STATE_UNCONFIGURED);

  arm.motors().plug_in();

  EXPECT_EQ(driver.configure().id(), State::PRIMARY_STATE_INACTIVE);
  EXPECT_EQ(driver.activate().id(), State::PRIMARY_STATE_ACTIVE);
  EXPECT_EQ(arm.read(), return_type::OK);
}

// 블록을 문 집게는 목표만큼 다물리지 못한다. 케이블이 돌아왔을 때 잰 자리를 목표로 주면 무는 힘이 없어져 블록을 놓친다.
TEST_F(So101ArmTest, DoesNotLetGoOfABlockWhenTheCableComesBack) {
  constexpr std::size_t kGripper = 5;
  constexpr int kTicksOfTheGripperOnABlock = 2400;
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();
  driver.activate();
  arm.command("gripper", -0.17);
  const int goal_that_squeezes = arm.orders_after_a_write().at(kGripper).goal_in_ticks;
  std::vector<int> places = places_inside_the_calibration();
  places.at(kGripper) = kTicksOfTheGripperOnABlock;
  arm.put_the_motors_at(places);
  arm.motors().unplug();
  ASSERT_EQ(arm.read(), return_type::ERROR);
  driver.error();

  arm.motors().plug_in();
  driver.configure();
  ASSERT_EQ(driver.activate().id(), State::PRIMARY_STATE_ACTIVE);

  EXPECT_EQ(arm.motors().orders().at(kGripper).goal_in_ticks, goal_that_squeezes);
  EXPECT_LT(goal_that_squeezes, kTicksOfTheGripperOnABlock);
  // 제어기도 이 값에서 이어 간다. 눈금으로 바꾸었다가 되돌린 값이라 눈금 하나의 반만큼은 다를 수 있다.
  EXPECT_THAT(arm.commanded("gripper"), DoubleNear(-0.17, kHalfATick));
}

TEST_F(So101ArmTest, KeepsHoldingWhenItIsDeactivated) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(false);
  driver.configure();
  driver.activate();
  driver.deactivate();
  EXPECT_TRUE(every_motor_holds(arm.motors().orders()));
}

TEST_F(So101ArmTest, GoesLimpWhenItIsDeactivatedIfItWasToldTo) {
  ArmForATest arm;
  hardware_interface::HardwareComponent& driver = arm.start_with(true);
  driver.configure();
  driver.activate();
  driver.deactivate();
  EXPECT_TRUE(no_motor_holds(arm.motors().orders()));
}

}  // namespace
}  // namespace so101
