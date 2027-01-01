#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// 2026-12-12에 실제 팔(SO-101 팔로워)의 모터와 주고받은 바이트. results/2026-12-12/01_state_and_bus_reads.txt에 찍힌
// 그대로다. 패킷을 만드는 쪽, 읽는 쪽, 가짜 모터가 모두 이 기록과 같아야 한다.
namespace motor_bus::recorded {

struct Exchange {
  std::string what_was_asked;
  std::vector<std::uint8_t> sent;
  // 모터가 답하지 않았으면 비어 있다.
  std::vector<std::uint8_t> received;
};

// 1번 모터에게 하나씩 물은 것.
std::vector<Exchange> questions_to_one_motor();

// 여섯 대의 위치를 한 번에 물은 것.
Exchange question_about_every_position();

// 여섯 대의 위치(눈금). 위의 답에 들어 있는 값이다.
std::vector<int> positions_of_the_six_motors();

std::vector<std::uint8_t> bytes_from(const std::string& hexadecimal_text);

}  // namespace motor_bus::recorded
