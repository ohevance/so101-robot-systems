#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

#include "borrowing_a_slot.hpp"
#include "layout_of_the_ring.hpp"
#include "picture_ring/picture_reader.hpp"

namespace picture_ring {

// 읽는 쪽 하나가 앞부분의 칸들로 하는 일. 칸들이 공유 메모리에 있는지는 모른다.
class SideOfAReader {
 public:
  // own_place는 읽는 쪽의 자리들 가운데 이 읽는 쪽의 것이다. 다른 읽는 쪽과 겹치지 않는 것은 부르는 쪽이 지킨다(조건
  // 2).
  SideOfAReader(const CellsOfTheRing& cells, std::uint32_t own_place);

  // 두 함수의 뜻은 PictureReader의 것과 같다. 값이 없으면 last_sequence보다 새 장면이 없거나, 쓰는 쪽과 계속 겹쳐 정한
  // 횟수 안에 빌리지 못한 것이다. 어느 쪽이든 다음에 다시 부르면 된다.
  std::optional<SlotWithAPicture> borrow_the_newest_after(std::uint64_t last_sequence);
  std::optional<SlotWithAPicture> borrow_the_next_after(std::uint64_t last_sequence);
  void give_back_the_picture();

  OutcomeOfWaiting wait_for_a_picture_after(std::uint64_t last_sequence, std::chrono::nanoseconds longest_wait);

  [[nodiscard]] std::chrono::nanoseconds time_of_the_capture_in(std::uint32_t slot) const;

 private:
  using WayOfChoosing = std::optional<SlotWithAPicture> (*)(const SequencesOfTheSlots&, std::uint64_t);

  std::optional<SlotWithAPicture> borrow(WayOfChoosing choose, std::uint64_t last_sequence);
  [[nodiscard]] bool has_a_picture_after(std::uint64_t last_sequence) const;

  CellsOfTheRing cells_;
  std::uint32_t own_place_;
  bool holds_a_picture_ = false;
};

}  // namespace picture_ring
