#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "ways_of_passing.hpp"

namespace picture_ring {

enum class Role : std::uint8_t {
  kSending,
  kReceiving,
};

// 이 프로세스가 할 일. 명령줄에서 읽는다.
struct Assignment {
  Role role;
  Passage passage;
  std::uint64_t number_of_pictures;
  // 0이면 쉬지 않고 보낸다(처리량을 잴 때).
  std::uint32_t pictures_per_second;
  // 받는 쪽이 장면 하나를 다 읽은 뒤에도 쥐고 있는 시간(느린 읽는 쪽을 흉내 낸다).
  std::chrono::milliseconds time_the_receiver_holds_a_picture;
  std::string report_file;
};

// 모르는 이름이거나, 빠졌거나, 숫자가 아니면 std::invalid_argument를 던진다.
Assignment assignment_from(const std::vector<std::string>& words);

}  // namespace picture_ring
