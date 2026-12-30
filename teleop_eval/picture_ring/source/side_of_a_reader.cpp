#include "side_of_a_reader.hpp"

#include <atomic>
#include <stdexcept>

#include "waiting_for_a_change.hpp"

namespace picture_ring {

SideOfAReader::SideOfAReader(const CellsOfTheRing& cells, std::uint32_t own_place)
    : cells_(cells), own_place_(own_place) {
  // 앞의 주인이 빌린 채 죽었으면 그 표시가 남아 있다. 새 주인이 지운다.
  give_back_what_it_borrowed(cells_.readers.at(own_place_));
}

std::optional<SlotWithAPicture> SideOfAReader::borrow_the_newest_after(std::uint64_t last_sequence) {
  return borrow(choose_the_newest_after, last_sequence);
}

std::optional<SlotWithAPicture> SideOfAReader::borrow_the_next_after(std::uint64_t last_sequence) {
  return borrow(choose_the_next_after, last_sequence);
}

void SideOfAReader::give_back_the_picture() {
  give_back_what_it_borrowed(cells_.readers.at(own_place_));
  holds_a_picture_ = false;
}

OutcomeOfWaiting SideOfAReader::wait_for_a_picture_after(std::uint64_t last_sequence,
                                                         std::chrono::nanoseconds longest_wait) {
  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  while (true) {
    // 셈을 먼저 읽고 조건을 본다. 조건을 본 뒤에 새 장면이 나오면 셈이 이 값과 달라져 있어 잠들지 않는다.
    const std::uint32_t changes_seen = cells_.header->number_of_changes.load(std::memory_order_seq_cst);
    // 닫혔는지를 장면보다 먼저 읽는다. 쓰는 쪽은 마지막 장면을 공개한 뒤에 닫으므로, 닫힌 것을 보았으면 그 장면도
    // 보인다.
    const bool has_closed = cells_.header->is_closed.load(std::memory_order_acquire) == kRingIsClosed;
    if (has_a_picture_after(last_sequence)) {
      return OutcomeOfWaiting::kNewPicture;
    }
    if (has_closed) {
      return OutcomeOfWaiting::kWriterHasClosed;
    }
    const std::chrono::nanoseconds time_left = longest_wait - (std::chrono::steady_clock::now() - start);
    if (time_left <= std::chrono::nanoseconds::zero()) {
      return OutcomeOfWaiting::kTimeIsUp;
    }
    sleep_while_it_stays(cells_.header->number_of_changes, changes_seen, time_left);
  }
}

std::chrono::nanoseconds SideOfAReader::time_of_the_capture_in(std::uint32_t slot) const {
  return std::chrono::nanoseconds(cells_.slots.at(slot).nanoseconds_of_the_capture);
}

std::optional<SlotWithAPicture> SideOfAReader::borrow(WayOfChoosing choose, std::uint64_t last_sequence) {
  if (holds_a_picture_) {
    throw std::logic_error("앞서 빌린 장면을 돌려주기 전에는 다른 장면을 빌릴 수 없다");
  }
  // 고른 장면을 빌리지 못했다면 그 사이에 쓰는 쪽이 그 슬롯을 거둔 것이다. 가장 새 장면은 거두지 않으므로 더 새 장면이
  // 이미 나와 있고, 다시 고르면 된다.
  for (std::uint32_t i = 0; i < kLargestNumberOfTries; ++i) {
    if (!has_a_picture_after(last_sequence)) {
      return std::nullopt;
    }
    const std::optional<SlotWithAPicture> chosen = choose(look_at_the_sequences_of(cells_.slots), last_sequence);
    if (!chosen.has_value()) {
      continue;
    }
    if (try_to_borrow(chosen.value(), cells_.readers.at(own_place_), cells_.slots)) {
      holds_a_picture_ = true;
      return chosen;
    }
  }
  return std::nullopt;
}

bool SideOfAReader::has_a_picture_after(std::uint64_t last_sequence) const {
  return cells_.header->sequence_of_the_newest_picture.load(std::memory_order_acquire) > last_sequence;
}

}  // namespace picture_ring
