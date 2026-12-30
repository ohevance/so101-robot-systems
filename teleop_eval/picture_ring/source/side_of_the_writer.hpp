#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

#include "layout_of_the_ring.hpp"

namespace picture_ring {

// 쓰는 쪽이 앞부분의 칸들로 하는 일. 칸들이 공유 메모리에 있는지는 모른다.
//
// 링이 가득 차도 기다리지 않고 가장 오래된 장면부터 덮는다(최신 우선. 규칙 4-5). 다만 읽는 쪽이 빌려 간 장면과 가장 새
// 장면은 덮지 않는다. 가장 새것을 남겨 두므로 늦게 온 읽는 쪽도 언제나 한 장은 읽을 수 있다.
class SideOfTheWriter {
 public:
  explicit SideOfTheWriter(const CellsOfTheRing& cells);

  // 쓸 슬롯을 거두어 그 번호를 돌려준다. 읽는 쪽들과 계속 겹쳐 정한 횟수 안에 거두지 못하면 값이 없다.
  // 앞서 거둔 슬롯을 공개하거나 내려놓지 않고 다시 부르면 std::logic_error를 던진다.
  std::optional<std::uint32_t> take_a_slot();

  // 거둔 슬롯의 장면을 공개하고 그 순번을 돌려준다. 화소를 다 쓴 뒤에 부른다. 거둔 슬롯이 없으면 std::logic_error를
  // 던진다.
  std::uint64_t publish(std::chrono::nanoseconds time_of_the_capture);

  // 거둔 슬롯을 공개하지 않고 내려놓는다. 그 슬롯은 빈 채로 남는다.
  void put_down_the_slot();

  // 기다리는 읽는 쪽을 모두 깨우고, 더 나올 장면이 없다고 알린다.
  void close();

 private:
  CellsOfTheRing cells_;
  std::uint64_t sequence_of_the_newest_picture_ = kSequenceOfAnEmptySlot;
  std::optional<std::uint32_t> slot_in_hand_;
};

}  // namespace picture_ring
