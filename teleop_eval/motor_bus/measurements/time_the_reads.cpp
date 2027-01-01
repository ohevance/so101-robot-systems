// 모터 여섯 대의 지금 상태를 한 주기에 한 번씩 읽고, 한 번 읽는 데 걸린 시간을 표로 남긴다.
//
//   time_the_reads <포트> <1초에 몇 번> <몇 번> > 시간.csv      실제 팔 또는 이미 있는 가짜 포트
//   time_the_reads stand-in <1초에 몇 번> <몇 번> > 시간.csv    이 프로그램 안에 만든 가짜 모터
//
// 읽는 요청만 보낸다. 모터의 설정이나 목표는 바뀌지 않는다.
#include <unistd.h>

#include <chrono>
#include <exception>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "motor_bus/motor_bus.hpp"
#include "motor_bus_stand_in/stand_in_bus.hpp"

namespace {

using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::microseconds;
using std::chrono::nanoseconds;
using std::chrono::steady_clock;

constexpr std::size_t kPlaceOfThePort = 1;
constexpr std::size_t kPlaceOfTheRate = 2;
constexpr std::size_t kPlaceOfTheNumber = 3;
constexpr std::size_t kNumberOfWords = 4;
constexpr microseconds kLongestWait = microseconds(5000);

const std::vector<std::uint8_t>& ids_of_the_arm() {
  static const std::vector<std::uint8_t> ids = {1, 2, 3, 4, 5, 6};
  return ids;
}

void read_and_write_the_times(motor_bus::MotorBus& bus, nanoseconds period, int number_of_reads) {
  motor_bus::PresentStates states(ids_of_the_arm().size());
  steady_clock::time_point start_of_the_cycle = steady_clock::now();
  std::cout << "read,late_to_start_ms,time_of_the_read_ms,every_motor_answered\n";
  for (int i = 0; i < number_of_reads; i += 1) {
    std::this_thread::sleep_until(start_of_the_cycle);
    const steady_clock::time_point before = steady_clock::now();
    const motor_bus::OutcomeOfATransfer outcome = bus.read_the_present_states(states);
    const steady_clock::time_point after = steady_clock::now();
    const duration<double, std::milli> late_to_start = before - start_of_the_cycle;
    const duration<double, std::milli> time_of_the_read = after - before;
    const bool every_motor_answered = outcome == motor_bus::OutcomeOfATransfer::kDone;
    std::cout << i << ',' << late_to_start.count() << ',' << time_of_the_read.count() << ',' << every_motor_answered
              << '\n';
    start_of_the_cycle += period;
  }
}

void measure(const std::vector<std::string>& words) {
  std::string port = words.at(kPlaceOfThePort);
  std::unique_ptr<motor_bus::StandInBus> stand_in;
  if (port == "stand-in") {
    port = "/tmp/motors_for_the_measurement_" + std::to_string(getpid());
    stand_in = std::make_unique<motor_bus::StandInBus>(port, ids_of_the_arm());
  }
  motor_bus::PlanOfTheBus plan = {};
  plan.path_of_the_port = port;
  plan.ids_of_the_motors = ids_of_the_arm();
  plan.longest_wait_for_the_answers = kLongestWait;
  motor_bus::MotorBus bus(plan);
  const duration<double> period(1.0 / std::stod(words.at(kPlaceOfTheRate)));
  read_and_write_the_times(bus, duration_cast<nanoseconds>(period), std::stoi(words.at(kPlaceOfTheNumber)));
}

}  // namespace

int main(int number_of_words, char** words_of_the_command) {
  const std::vector<std::string> words(words_of_the_command, std::next(words_of_the_command, number_of_words));
  if (words.size() != kNumberOfWords) {
    std::cerr << "사용: time_the_reads <포트 또는 stand-in> <1초에 몇 번> <몇 번>\n";
    return 1;
  }
  try {
    measure(words);
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
  return 0;
}
