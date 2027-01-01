#include "motor_bus/motor_bus.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <chrono>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "motor_bus_stand_in/stand_in_bus.hpp"
#include "recorded_on_the_real_motors.hpp"

// 드라이버와 가짜 모터를 가짜 포트로 이어 놓고, 실제 팔에서와 같은 길로 말하게 한다.
namespace motor_bus {
namespace {

using std::chrono::microseconds;
using std::chrono::steady_clock;

const std::vector<std::uint8_t> kSixIds = {1, 2, 3, 4, 5, 6};
// 답은 2ms 안에 온다. 바쁜 PC에서 시험이 흔들리지 않게 넉넉히 기다린다.
constexpr microseconds kAGenerousWait = microseconds(200000);

std::string path_for_this_test() {
  const std::string name = testing::UnitTest::GetInstance()->current_test_info()->name();
  return testing::TempDir() + "motor_bus_" + name + "_" + std::to_string(getpid());
}

PlanOfTheBus plan_for(const std::string& path, microseconds longest_wait) {
  PlanOfTheBus plan = {};
  plan.path_of_the_port = path;
  plan.ids_of_the_motors = kSixIds;
  plan.longest_wait_for_the_answers = longest_wait;
  return plan;
}

std::vector<PresentStateOfAMotor> states_at_the_recorded_positions() {
  std::vector<PresentStateOfAMotor> states;
  for (const int position : recorded::positions_of_the_six_motors()) {
    PresentStateOfAMotor state = {};
    state.position_in_ticks = position;
    state.voltage_in_volts = 12.4;
    state.temperature_in_celsius = 30;
    states.push_back(state);
  }
  return states;
}

// 가짜 모터 여섯 대와, 거기에 이어진 드라이버.
class ArmOnALine {
 public:
  explicit ArmOnALine(microseconds longest_wait)
      : path_(path_for_this_test()), motors_(path_, kSixIds), bus_(plan_for(path_, longest_wait)) {
    motors_.show(states_at_the_recorded_positions());
  }

  [[nodiscard]] const std::string& path() const {
    return path_;
  }

  StandInBus& motors() {
    return motors_;
  }

  MotorBus& bus() {
    return bus_;
  }

 private:
  std::string path_;
  StandInBus motors_;
  MotorBus bus_;
};

// 누가 이 포트를 혼자 쓰고 있는가. 보통 사용자는 그런 포트를 열지 못하고, 관리자는 열 수 있으므로 표시까지 본다.
bool is_used_by_someone_alone(const std::string& path) {
  constexpr int kHowToOpen = O_RDWR | O_NOCTTY | O_CLOEXEC;
  // open은 인자의 수가 달라지는 C 함수라 가변 인자로 부를 수밖에 없다.
  const int descriptor = open(path.c_str(), kHowToOpen);  // NOLINT(cppcoreguidelines-pro-type-vararg)
  if (descriptor < 0) {
    return true;
  }
  int is_marked = 0;
  // 위와 같은 까닭으로 가변 인자로 부른다.
  const int outcome = ioctl(descriptor, TIOCGEXCL, &is_marked);  // NOLINT(cppcoreguidelines-pro-type-vararg)
  close(descriptor);
  return outcome != 0 || is_marked != 0;
}

std::vector<bool> which_answered(const PresentStates& states) {
  std::vector<bool> answered;
  for (const std::optional<PresentStateOfAMotor>& state : states) {
    answered.push_back(state.has_value());
  }
  return answered;
}

TEST(MotorBusTest, FindsTheMotorsThatAreThere) {
  ArmOnALine arm(kAGenerousWait);
  EXPECT_TRUE(arm.bus().has_a_sign_of_life_from(1));
  EXPECT_TRUE(arm.bus().has_a_sign_of_life_from(6));
  EXPECT_EQ(arm.bus().read_a_register(4, kModelNumber), kModelNumberOfTheSts3215);
}

TEST(MotorBusTest, ReadsTheStateOfEveryMotorInOneRequest) {
  ArmOnALine arm(kAGenerousWait);
  PresentStates states(kSixIds.size());
  ASSERT_EQ(arm.bus().read_the_present_states(states), OutcomeOfATransfer::kDone);
  EXPECT_EQ(arm.motors().number_of_requests(), 1U);
  const std::vector<int> expected = recorded::positions_of_the_six_motors();
  for (std::size_t i = 0; i < expected.size(); i += 1) {
    ASSERT_TRUE(states.at(i).has_value()) << "모터 " << i + 1;
    EXPECT_EQ(states.at(i)->position_in_ticks, expected.at(i)) << "모터 " << i + 1;
  }
}

TEST(MotorBusTest, SendsTheGoalsAndTheTorque) {
  ArmOnALine arm(kAGenerousWait);
  ASSERT_TRUE(arm.bus().write_a_register({2, 1}, kTorqueEnable));
  ASSERT_EQ(arm.bus().write_the_goal_positions({{1, 2000}, {2, 600}, {6, 3497}}), OutcomeOfATransfer::kDone);
  // 여럿에게 쓰는 요청에는 답이 없다. 뒤에 다른 것을 물어 답을 받으면, 앞의 것은 이미 닿은 것이다.
  ASSERT_TRUE(arm.bus().has_a_sign_of_life_from(1));
  const std::vector<OrderToAMotor> orders = arm.motors().orders();
  EXPECT_EQ(orders.at(0).goal_in_ticks, 2000);
  EXPECT_FALSE(orders.at(0).holds_its_place);
  EXPECT_EQ(orders.at(1).goal_in_ticks, 600);
  EXPECT_TRUE(orders.at(1).holds_its_place);
  EXPECT_EQ(orders.at(5).goal_in_ticks, 3497);
}

// 모터 하나가 답하지 않아도 나머지 다섯의 값은 쓸 수 있어야 하고, 정한 시간보다 오래 기다리지 않아야 한다.
TEST(MotorBusTest, ReadsTheOthersWhenOneMotorIsSilent) {
  constexpr microseconds kLongestWait = microseconds(50000);
  ArmOnALine arm(kLongestWait);
  PresentStates states(kSixIds.size());
  arm.motors().silence(3);

  const steady_clock::time_point start = steady_clock::now();
  EXPECT_EQ(arm.bus().read_the_present_states(states), OutcomeOfATransfer::kSomeMotorsDidNotAnswer);
  const steady_clock::duration time_taken = steady_clock::now() - start;

  EXPECT_EQ(which_answered(states), std::vector<bool>({true, true, false, true, true, true}));
  EXPECT_GE(time_taken, kLongestWait);
  EXPECT_LT(time_taken, 4 * kLongestWait);
  EXPECT_EQ(arm.bus().counts().requests_without_every_answer, 1U);

  arm.motors().let_it_answer_again(3);
  EXPECT_EQ(arm.bus().read_the_present_states(states), OutcomeOfATransfer::kDone);
}

TEST(MotorBusTest, DoesNotBelieveASpoiledAnswer) {
  constexpr microseconds kLongestWait = microseconds(50000);
  ArmOnALine arm(kLongestWait);
  PresentStates states(kSixIds.size());
  arm.motors().spoil_one_answer_in(4);
  EXPECT_EQ(arm.bus().read_the_present_states(states), OutcomeOfATransfer::kSomeMotorsDidNotAnswer);
  EXPECT_EQ(which_answered(states), std::vector<bool>({true, true, true, false, true, true}));
  EXPECT_GT(arm.bus().counts().bytes_thrown_away, 0U);
}

TEST(MotorBusTest, AsksOneMotorAgainWhenItsAnswerIsSpoiled) {
  constexpr microseconds kLongestWait = microseconds(50000);
  ArmOnALine arm(kLongestWait);
  arm.motors().spoil_one_answer_in(2);
  // 첫 물음의 답은 온전하고, 둘째 물음의 답은 깨진다. 다시 물어 셋째 답을 받는다.
  EXPECT_TRUE(arm.bus().has_a_sign_of_life_from(1));
  EXPECT_TRUE(arm.bus().has_a_sign_of_life_from(1));
  EXPECT_EQ(arm.motors().number_of_requests(), 3U);
}

TEST(MotorBusTest, GivesUpAfterThreeQuestionsWithoutAnAnswer) {
  constexpr microseconds kLongestWait = microseconds(5000);
  ArmOnALine arm(kLongestWait);
  arm.motors().silence(1);
  EXPECT_FALSE(arm.bus().has_a_sign_of_life_from(1));
  EXPECT_FALSE(arm.bus().read_a_register(1, kModelNumber).has_value());
  EXPECT_EQ(arm.motors().number_of_requests(), 6U);
}

// 케이블이 빠진 것은 모터가 답하지 않는 것과 다르다. 기다리지 않고 바로 알아야 하고, 다시 꽂으면 새로 열 수 있어야
// 한다.
TEST(MotorBusTest, TellsThatThePortIsGoneAndOpensItAgain) {
  ArmOnALine arm(kAGenerousWait);
  PresentStates states(kSixIds.size());
  ASSERT_EQ(arm.bus().read_the_present_states(states), OutcomeOfATransfer::kDone);

  arm.motors().unplug();
  const steady_clock::time_point start = steady_clock::now();
  EXPECT_EQ(arm.bus().read_the_present_states(states), OutcomeOfATransfer::kPortIsGone);
  EXPECT_LT(steady_clock::now() - start, kAGenerousWait);
  EXPECT_THROW(MotorBus(plan_for(arm.path(), kAGenerousWait)), std::system_error);

  arm.motors().plug_in();
  MotorBus opened_again(plan_for(arm.path(), kAGenerousWait));
  EXPECT_EQ(opened_again.read_the_present_states(states), OutcomeOfATransfer::kDone);
}

// 쓰는 동안에는 다른 프로그램이 이 포트를 열지 못한다. 닫은 뒤에는 바로 다시 열 수 있어야 한다. 모터 하나가 답하지 않아
// 드라이버가 포트를 닫았다가 다시 여는 때가 그렇다. 가짜 모터가 포트를 열어 둔 채라, 표시를 지우지 않으면 남는다.
TEST(MotorBusTest, LetsOthersUseThePortAfterItIsClosed) {
  const std::string path = path_for_this_test();
  const StandInBus motors(path, kSixIds);
  {
    const MotorBus bus(plan_for(path, kAGenerousWait));
    EXPECT_TRUE(is_used_by_someone_alone(path));
  }
  EXPECT_FALSE(is_used_by_someone_alone(path));
  MotorBus opened_again(plan_for(path, kAGenerousWait));
  EXPECT_TRUE(opened_again.has_a_sign_of_life_from(1));
}

// 시간이 지난 뒤에 온 답은 다음 물음의 답이 아니다.
TEST(MotorBusTest, DoesNotTakeALateAnswerForTheNextQuestion) {
  // 답 여섯 개가 오는 데 1.7ms가 걸린다. 그보다 먼저 포기하면 남은 답은 늦게 도착한다.
  constexpr microseconds kTooShort = microseconds(700);
  // 바쁜 PC에서는 이 시험이 늦게 깨어 답을 다 듣기도 하고, 한 답도 못 듣기도 한다. 바라던 일이 될 때까지 다시 묻는다.
  constexpr int kMostQuestions = 50;
  ArmOnALine arm(kTooShort);
  PresentStates states(kSixIds.size());
  OutcomeOfATransfer outcome = OutcomeOfATransfer::kDone;
  for (int i = 0; i < kMostQuestions && outcome == OutcomeOfATransfer::kDone; i += 1) {
    outcome = arm.bus().read_the_present_states(states);
  }
  ASSERT_EQ(outcome, OutcomeOfATransfer::kSomeMotorsDidNotAnswer);
  constexpr microseconds kUntilEveryAnswerCame = microseconds(20000);
  std::this_thread::sleep_for(kUntilEveryAnswerCame);
  // 늦게 온 답(값 15바이트)이 남아 있어도, 2바이트를 물은 답만 받아들인다. 틀린 값을 받으면 거기서 멈추고 실패한다.
  std::optional<int> model;
  for (int i = 0; i < kMostQuestions && !model.has_value(); i += 1) {
    model = arm.bus().read_a_register(6, kModelNumber);
  }
  EXPECT_EQ(model, kModelNumberOfTheSts3215);
}

// 번호를 잘못 적은 고장 시험은 아무 고장도 내지 않고 통과해 버린다.
TEST(StandInBusTest, RefusesToSilenceAMotorThatIsNotThere) {
  ArmOnALine arm(kAGenerousWait);
  EXPECT_THROW(arm.motors().silence(9), std::invalid_argument);
  EXPECT_THROW(arm.motors().let_it_answer_again(0), std::invalid_argument);
}

TEST(PlanOfTheBusTest, RefusesIdsThatCannotBeRight) {
  PlanOfTheBus plan = plan_for("/dev/null", kAGenerousWait);
  plan.ids_of_the_motors = {};
  EXPECT_THROW(MotorBus{plan}, std::invalid_argument);
  plan.ids_of_the_motors = {1, 2, 1};
  EXPECT_THROW(MotorBus{plan}, std::invalid_argument);
  plan.ids_of_the_motors = {1, kEveryMotor};
  EXPECT_THROW(MotorBus{plan}, std::invalid_argument);
}

TEST(PlanOfTheBusTest, RefusesAFileThatIsNotASerialPort) {
  EXPECT_THROW(MotorBus(plan_for("/dev/null", kAGenerousWait)), std::system_error);
  EXPECT_THROW(MotorBus(plan_for("/dev/there_is_no_such_port", kAGenerousWait)), std::system_error);
}

}  // namespace
}  // namespace motor_bus
