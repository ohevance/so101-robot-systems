#include "motor_bus_stand_in/c_interface.h"

#include <exception>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "motor_bus_stand_in/stand_in_bus.hpp"

struct StandInBusHandle {
  StandInBusHandle(const std::string& path_of_the_link, const std::vector<std::uint8_t>& ids)
      : number_of_motors(ids.size()), bus(path_of_the_link, ids) {
  }

  std::size_t number_of_motors;
  motor_bus::StandInBus bus;
};

namespace {

std::string& last_failure();
StandInBusOutcome remember_the_failure(const std::exception& failure);
void check_the_length(const StandInBusHandle& handle, std::size_t length);
motor_bus::PresentStateOfAMotor state_from(const StandInBusState& state);

// 하는 일은 달라도 실패를 다루는 방법은 같다.
template <typename Work>
StandInBusOutcome done_or_failed(Work work) {
  try {
    work();
    return STAND_IN_BUS_DONE;
  } catch (const std::exception& failure) {
    return remember_the_failure(failure);
  }
}

}  // namespace

const char* stand_in_bus_last_failure(void) {
  return last_failure().c_str();
}

StandInBusOutcome stand_in_bus_open(const char* path_of_the_link,
                                    const uint8_t* ids,
                                    size_t number_of_ids,
                                    StandInBusHandle** bus) {
  return done_or_failed([&]() {
    const std::vector<std::uint8_t> ids_of_the_motors(ids, std::next(ids, static_cast<std::ptrdiff_t>(number_of_ids)));
    *bus = std::make_unique<StandInBusHandle>(path_of_the_link, ids_of_the_motors).release();
  });
}

void stand_in_bus_close(StandInBusHandle* bus) {
  // C에는 소멸자가 없어 부르는 쪽이 닫는다. 여기서 소유권을 되찾아 없앤다.
  const std::unique_ptr<StandInBusHandle> closing(bus);
}

StandInBusOutcome stand_in_bus_show(StandInBusHandle* bus, const StandInBusState* states, size_t number_of_states) {
  return done_or_failed([&]() {
    check_the_length(*bus, number_of_states);
    std::vector<motor_bus::PresentStateOfAMotor> shown;
    shown.reserve(number_of_states);
    const StandInBusState* end = std::next(states, static_cast<std::ptrdiff_t>(number_of_states));
    for (const StandInBusState* state = states; state != end; state = std::next(state)) {
      shown.push_back(state_from(*state));
    }
    bus->bus.show(shown);
  });
}

StandInBusOutcome stand_in_bus_orders(const StandInBusHandle* bus, StandInBusOrder* orders, size_t number_of_orders) {
  return done_or_failed([&]() {
    check_the_length(*bus, number_of_orders);
    StandInBusOrder* place = orders;
    for (const motor_bus::OrderToAMotor& order : bus->bus.orders()) {
      place->goal_in_ticks = order.goal_in_ticks;
      place->holds_its_place = static_cast<uint8_t>(order.holds_its_place);
      place = std::next(place);
    }
  });
}

StandInBusOutcome stand_in_bus_silence(StandInBusHandle* bus, uint8_t id) {
  return done_or_failed([&]() {
    bus->bus.silence(id);
  });
}

StandInBusOutcome stand_in_bus_let_it_answer_again(StandInBusHandle* bus, uint8_t id) {
  return done_or_failed([&]() {
    bus->bus.let_it_answer_again(id);
  });
}

StandInBusOutcome stand_in_bus_spoil_one_answer_in(StandInBusHandle* bus, uint32_t number_of_answers) {
  return done_or_failed([&]() {
    bus->bus.spoil_one_answer_in(number_of_answers);
  });
}

StandInBusOutcome stand_in_bus_unplug(StandInBusHandle* bus) {
  return done_or_failed([&]() {
    bus->bus.unplug();
  });
}

StandInBusOutcome stand_in_bus_plug_in(StandInBusHandle* bus) {
  return done_or_failed([&]() {
    bus->bus.plug_in();
  });
}

namespace {

std::string& last_failure() {
  thread_local std::string failure;
  return failure;
}

StandInBusOutcome remember_the_failure(const std::exception& failure) {
  last_failure() = failure.what();
  return STAND_IN_BUS_FAILED;
}

void check_the_length(const StandInBusHandle& handle, std::size_t length) {
  if (length != handle.number_of_motors) {
    throw std::invalid_argument("모터는 " + std::to_string(handle.number_of_motors) + "대인데 값은 " +
                                std::to_string(length) + "개다");
  }
}

motor_bus::PresentStateOfAMotor state_from(const StandInBusState& state) {
  motor_bus::PresentStateOfAMotor result = {};
  result.position_in_ticks = state.position_in_ticks;
  result.speed_in_ticks_per_second = state.speed_in_ticks_per_second;
  result.load_in_thousandths = state.load_in_thousandths;
  result.voltage_in_volts = state.voltage_in_volts;
  result.temperature_in_celsius = state.temperature_in_celsius;
  result.current_in_milliamperes = state.current_in_milliamperes;
  result.alarms = state.alarms;
  return result;
}

}  // namespace
