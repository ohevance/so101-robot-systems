#include "so101_hardware/plan_of_the_arm.hpp"

#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace so101 {

namespace {

using Parameters = std::unordered_map<std::string, std::string>;

constexpr double kMicrosecondsInAMillisecond = 1000.0;
constexpr double kMillisecondsInASecond = 1000.0;

const std::string& text_of(const Parameters& parameters, const std::string& name);
double number_of(const Parameters& parameters, const std::string& name);
int whole_number_of(const Parameters& parameters, const std::string& name);
bool truth_of(const Parameters& parameters, const std::string& name);
JointOnTheBus joint_from(const hardware_interface::ComponentInfo& description);

}  // namespace

PlanOfTheArm plan_from(const hardware_interface::HardwareInfo& description) {
  const Parameters& parameters = description.hardware_parameters;
  PlanOfTheArm plan;
  plan.port = text_of(parameters, "port");
  const double longest_wait_for_the_port_in_seconds = number_of(parameters, "longest_wait_for_the_port_s");
  if (longest_wait_for_the_port_in_seconds < 0.0) {
    throw std::invalid_argument("longest_wait_for_the_port_s는 0이거나 그보다 커야 한다");
  }
  plan.longest_wait_for_the_port = std::chrono::milliseconds(
      static_cast<std::int64_t>(longest_wait_for_the_port_in_seconds * kMillisecondsInASecond));
  const double longest_wait_in_ms = number_of(parameters, "longest_wait_for_the_answers_ms");
  if (longest_wait_in_ms <= 0.0) {
    throw std::invalid_argument("longest_wait_for_the_answers_ms는 0보다 커야 한다");
  }
  plan.longest_wait_for_the_answers =
      std::chrono::microseconds(static_cast<std::int64_t>(longest_wait_in_ms * kMicrosecondsInAMillisecond));
  plan.most_cycles_without_an_answer = whole_number_of(parameters, "most_cycles_without_an_answer");
  plan.goes_limp_when_deactivated = truth_of(parameters, "goes_limp_when_deactivated");
  for (const hardware_interface::ComponentInfo& joint : description.joints) {
    plan.joints.push_back(joint_from(joint));
  }
  if (plan.joints.empty()) {
    throw std::invalid_argument("로봇의 설명에 관절이 하나도 없다");
  }
  return plan;
}

namespace {

const std::string& text_of(const Parameters& parameters, const std::string& name) {
  const auto found = parameters.find(name);
  if (found == parameters.end() || found->second.empty()) {
    throw std::invalid_argument("로봇의 설명에 " + name + "이(가) 없다");
  }
  return found->second;
}

double number_of(const Parameters& parameters, const std::string& name) {
  const std::string& text = text_of(parameters, name);
  std::size_t characters_read = 0;
  double number = 0.0;
  try {
    number = std::stod(text, &characters_read);
  } catch (const std::logic_error&) {
    characters_read = 0;
  }
  if (characters_read != text.size()) {
    throw std::invalid_argument(name + "이(가) 숫자가 아니다: " + text);
  }
  return number;
}

int whole_number_of(const Parameters& parameters, const std::string& name) {
  const double number = number_of(parameters, name);
  const bool fits = number >= 0.0 && number <= std::numeric_limits<int>::max();
  if (!fits || number != static_cast<double>(static_cast<int>(number))) {
    throw std::invalid_argument(name + "은(는) 0이거나 그보다 큰 정수여야 한다: " + text_of(parameters, name));
  }
  return static_cast<int>(number);
}

bool truth_of(const Parameters& parameters, const std::string& name) {
  const std::string& text = text_of(parameters, name);
  if (text == "true" || text == "True") {
    return true;
  }
  if (text == "false" || text == "False") {
    return false;
  }
  throw std::invalid_argument(name + "은(는) true나 false여야 한다: " + text);
}

JointOnTheBus joint_from(const hardware_interface::ComponentInfo& description) {
  const Parameters& parameters = description.parameters;
  try {
    motor_bus::ValuesOfACalibration values = {};
    values.lowest_ticks = whole_number_of(parameters, "lowest_ticks");
    values.highest_ticks = whole_number_of(parameters, "highest_ticks");
    values.ticks_at_zero = number_of(parameters, "ticks_at_zero");
    values.radians_per_tick = number_of(parameters, "radians_per_tick");
    const int id = whole_number_of(parameters, "id");
    if (id > motor_bus::kHighestIdOfAMotor) {
      throw std::invalid_argument("모터의 번호가 될 수 없다: " + std::to_string(id));
    }
    return JointOnTheBus{description.name, static_cast<std::uint8_t>(id), motor_bus::CalibrationOfAMotor(values)};
  } catch (const std::invalid_argument& failure) {
    throw std::invalid_argument("관절 " + description.name + ": " + failure.what());
  }
}

}  // namespace

}  // namespace so101
