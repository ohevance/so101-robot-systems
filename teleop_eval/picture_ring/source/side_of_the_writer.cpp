#include "side_of_the_writer.hpp"

#include <atomic>
#include <stdexcept>

#include "borrowing_a_slot.hpp"
#include "waiting_for_a_change.hpp"

namespace picture_ring {

namespace {

std::optional<std::uint32_t> take_an_empty_slot(const CellsOfTheRing& cells);
std::optional<std::uint32_t> take_the_oldest_picture_away(const CellsOfTheRing& cells,
                                                          std::uint64_t sequence_of_the_newest);
void tell_the_readers_that_something_changed(HeaderOfTheRing& header);

}  // namespace

SideOfTheWriter::SideOfTheWriter(const CellsOfTheRing& cells) : cells_(cells) {
}

std::optional<std::uint32_t> SideOfTheWriter::take_a_slot() {
  if (slot_in_hand_.has_value()) {
    throw std::logic_error("앞서 거둔 슬롯을 공개하거나 내려놓기 전에는 다른 슬롯을 거둘 수 없다");
  }
  for (std::uint32_t i = 0; i < kLargestNumberOfTries; ++i) {
    slot_in_hand_ = take_an_empty_slot(cells_);
    if (!slot_in_hand_.has_value()) {
      slot_in_hand_ = take_the_oldest_picture_away(cells_, sequence_of_the_newest_picture_);
    }
    if (slot_in_hand_.has_value()) {
      return slot_in_hand_;
    }
  }
  return std::nullopt;
}

std::uint64_t SideOfTheWriter::publish(std::chrono::nanoseconds time_of_the_capture) {
  if (!slot_in_hand_.has_value()) {
    throw std::logic_error("거둔 슬롯이 없는데 공개하려 했다");
  }
  StateOfASlot& state = cells_.slots.at(slot_in_hand_.value());
  sequence_of_the_newest_picture_ += 1;
  state.nanoseconds_of_the_capture = time_of_the_capture.count();
  // 이 저장이 장면을 읽는 쪽에 보이게 한다. 화소와 시각을 쓴 뒤여야 한다(조건 6).
  state.sequence.store(sequence_of_the_newest_picture_, std::memory_order_seq_cst);
  cells_.header->sequence_of_the_newest_picture.store(sequence_of_the_newest_picture_, std::memory_order_release);
  tell_the_readers_that_something_changed(*cells_.header);
  slot_in_hand_.reset();
  return sequence_of_the_newest_picture_;
}

void SideOfTheWriter::put_down_the_slot() {
  slot_in_hand_.reset();
}

// 링을 바꾸는 일이라 const로 선언하지 않는다. 바뀌는 것이 가리키는 메모리뿐이라 검사기는 const를 권한다.
// NOLINTNEXTLINE(readability-make-member-function-const)
void SideOfTheWriter::close() {
  cells_.header->is_closed.store(kRingIsClosed, std::memory_order_release);
  tell_the_readers_that_something_changed(*cells_.header);
}

namespace {

std::optional<std::uint32_t> take_an_empty_slot(const CellsOfTheRing& cells) {
  for (std::uint32_t i = 0; i < cells.slots.size(); ++i) {
    // 순번을 바꾸는 것은 쓰는 쪽뿐이라 여기서 읽은 값은 그대로다. 빈 슬롯도 자리에 적은 읽는 쪽이 있으면 거두지 않는다.
    const bool is_empty = cells.slots.at(i).sequence.load(std::memory_order_relaxed) == kSequenceOfAnEmptySlot;
    if (is_empty && try_to_take_away(i, cells.slots, cells.readers)) {
      return i;
    }
  }
  return std::nullopt;
}

std::optional<std::uint32_t> take_the_oldest_picture_away(const CellsOfTheRing& cells,
                                                          std::uint64_t sequence_of_the_newest) {
  const SequencesOfTheSlots seen = look_at_the_sequences_of(cells.slots);
  std::optional<SlotWithAPicture> oldest = choose_the_next_after(seen, kSequenceOfAnEmptySlot);
  while (oldest.has_value()) {
    const bool is_the_newest_too = oldest->sequence == sequence_of_the_newest;
    if (is_the_newest_too) {
      return std::nullopt;
    }
    if (try_to_take_away(oldest->slot, cells.slots, cells.readers)) {
      return oldest->slot;
    }
    oldest = choose_the_next_after(seen, oldest->sequence);
  }
  return std::nullopt;
}

void tell_the_readers_that_something_changed(HeaderOfTheRing& header) {
  header.number_of_changes.fetch_add(1, std::memory_order_seq_cst);
  wake_everyone_who_waits_on(header.number_of_changes);
}

}  // namespace

}  // namespace picture_ring
