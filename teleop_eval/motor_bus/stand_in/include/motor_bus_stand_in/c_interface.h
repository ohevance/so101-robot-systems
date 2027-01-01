#pragma once

/* 다른 언어에서 가짜 모터를 쓰는 C 함수들. 시뮬레이션(Python)이 이것을 부른다.
 *
 * C++의 예외는 이 경계를 넘지 않는다. 실패하면 STAND_IN_BUS_FAILED를 돌려주고, 까닭은 stand_in_bus_last_failure로
 * 읽는다. */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct StandInBusHandle StandInBusHandle;

typedef enum StandInBusOutcome {
  STAND_IN_BUS_FAILED = -1,
  STAND_IN_BUS_DONE = 0
} StandInBusOutcome;

/* 모터 한 대의 지금 상태. 뜻과 단위는 motor_bus/present_state.hpp의 것과 같다. */
typedef struct StandInBusState {
  int32_t position_in_ticks;
  int32_t speed_in_ticks_per_second;
  int32_t load_in_thousandths;
  double voltage_in_volts;
  int32_t temperature_in_celsius;
  int32_t current_in_milliamperes;
  uint8_t alarms;
} StandInBusState;

/* 드라이버가 모터 한 대에게 시킨 것. */
typedef struct StandInBusOrder {
  int32_t goal_in_ticks;
  uint8_t holds_its_place;
} StandInBusOrder;

/* 이 스레드에서 마지막으로 실패한 까닭. 다음에 실패할 때까지 읽을 수 있다. */
const char* stand_in_bus_last_failure(void);

StandInBusOutcome stand_in_bus_open(const char* path_of_the_link,
                                    const uint8_t* ids,
                                    size_t number_of_ids,
                                    StandInBusHandle** bus);
void stand_in_bus_close(StandInBusHandle* bus);

/* 배열의 길이는 모터의 수와 같아야 한다. */
StandInBusOutcome stand_in_bus_show(StandInBusHandle* bus, const StandInBusState* states, size_t number_of_states);
StandInBusOutcome stand_in_bus_orders(const StandInBusHandle* bus, StandInBusOrder* orders, size_t number_of_orders);

/* 고장. */
StandInBusOutcome stand_in_bus_silence(StandInBusHandle* bus, uint8_t id);
StandInBusOutcome stand_in_bus_let_it_answer_again(StandInBusHandle* bus, uint8_t id);
StandInBusOutcome stand_in_bus_spoil_one_answer_in(StandInBusHandle* bus, uint32_t number_of_answers);
StandInBusOutcome stand_in_bus_unplug(StandInBusHandle* bus);
StandInBusOutcome stand_in_bus_plug_in(StandInBusHandle* bus);

#ifdef __cplusplus
}
#endif
