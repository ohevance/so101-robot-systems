#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "motor_bus/packet.hpp"
#include "motor_bus/packet_reader.hpp"
#include "motor_bus/present_state.hpp"
#include "motor_bus_stand_in/pseudo_terminal.hpp"
#include "motor_bus_stand_in/stand_in_motor.hpp"

namespace motor_bus {

// 드라이버가 모터에게 시킨 것.
struct OrderToAMotor {
  int goal_in_ticks;
  // 거짓이면 모터가 힘을 빼고 있다.
  bool holds_its_place;
};

// 실제 팔 대신, 가짜 모터 여럿을 가짜 포트에 이어 둔 것. 스레드 하나가 요청을 듣고 답한다.
//
// 답은 실제 선에서 걸리는 만큼 늦게 보낸다. 2026-12-12에 실제 팔에서 잰 시간(1바이트 읽기 0.314ms, 15바이트 0.476ms,
// 여섯 대의 위치를 한 번에 0.944ms)에 맞춘 것이다. 시뮬레이션과 드라이버의 시험이 함께 쓴다.
class StandInBus {
 public:
  // path_of_the_link는 드라이버가 열 포트의 이름이 된다. 만들지 못하면 std::system_error를 던진다.
  StandInBus(const std::string& path_of_the_link, const std::vector<std::uint8_t>& ids);
  ~StandInBus();

  StandInBus(const StandInBus&) = delete;
  StandInBus& operator=(const StandInBus&) = delete;
  StandInBus(StandInBus&&) = delete;
  StandInBus& operator=(StandInBus&&) = delete;

  // 모터의 지금 상태를 바꾼다. 시뮬레이션이 물리를 계산할 때마다 부른다. 모터의 순서는 ids의 순서다.
  void show(const std::vector<PresentStateOfAMotor>& states);
  [[nodiscard]] std::vector<OrderToAMotor> orders() const;

  // 고장. 드라이버가 고장을 알아채고 되살아나는지 볼 때 쓴다. 이 버스에 없는 번호를 주면 std::invalid_argument를
  // 던진다.
  void silence(std::uint8_t id);
  void let_it_answer_again(std::uint8_t id);
  // 답을 이만큼 보낼 때마다 하나를 깨뜨린다. 0이면 깨뜨리지 않는다.
  void spoil_one_answer_in(std::uint32_t number_of_answers);
  // 케이블을 뺀다. 드라이버가 연 포트는 끊기고, 다시 꽂을 때까지 그 이름의 포트가 없다.
  void unplug();
  void plug_in();

  [[nodiscard]] std::uint64_t number_of_requests() const;

 private:
  void listen_and_answer();
  void wait_for_bytes_or_news();
  void follow_the_state_of_the_plug();
  void answer_what_came();
  void answer_the_request(const ReceivedPacket& request);
  std::vector<Packet> answers_to_send(const ReceivedPacket& request);
  void refuse_a_motor_that_is_not_here(std::uint8_t id) const;
  void set_the_plug(bool is_plugged_in);
  void tell_the_thread_the_news() const;

  std::string path_of_the_link_;
  int descriptor_of_the_news_;

  // 아래는 잠금 아래에서만 읽고 쓴다. 모터의 표를 시뮬레이션의 스레드와 답하는 스레드가 함께 쓰기 때문이다.
  mutable std::mutex mutex_;
  std::condition_variable plug_has_changed_;
  std::vector<StandInMotor> motors_;
  std::set<std::uint8_t> silent_ids_;
  std::uint32_t answers_between_spoiled_ones_ = 0;
  std::uint32_t answers_since_a_spoiled_one_ = 0;
  std::uint64_t number_of_requests_ = 0;
  bool should_be_plugged_in_ = true;
  bool is_plugged_in_ = true;
  bool should_stop_ = false;

  // 아래는 답하는 스레드만 쓴다(만들 때는 빼고).
  std::unique_ptr<PseudoTerminal> terminal_;
  PacketReader reader_;

  std::thread thread_;
};

}  // namespace motor_bus
