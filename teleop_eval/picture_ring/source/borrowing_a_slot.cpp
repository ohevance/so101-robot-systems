#include "borrowing_a_slot.hpp"

namespace picture_ring {

namespace {

SlotWithAPicture what_was_seen_in(std::uint32_t slot, const SequencesOfTheSlots& seen);

}  // namespace

SequencesOfTheSlots look_at_the_sequences_of(const RowOfSlots& slots) {
  SequencesOfTheSlots seen = {};
  seen.number_of_slots = slots.size();
  for (std::uint32_t i = 0; i < slots.size(); ++i) {
    seen.sequences.at(i) = slots.at(i).sequence.load(std::memory_order_acquire);
  }
  return seen;
}

std::optional<SlotWithAPicture> choose_the_newest_after(const SequencesOfTheSlots& seen, std::uint64_t last_sequence) {
  std::optional<SlotWithAPicture> newest;
  std::uint64_t sequence_to_beat = last_sequence;
  for (std::uint32_t i = 0; i < seen.number_of_slots; ++i) {
    const SlotWithAPicture candidate = what_was_seen_in(i, seen);
    if (candidate.sequence > sequence_to_beat) {
      sequence_to_beat = candidate.sequence;
      newest = candidate;
    }
  }
  return newest;
}

std::optional<SlotWithAPicture> choose_the_next_after(const SequencesOfTheSlots& seen, std::uint64_t last_sequence) {
  std::optional<SlotWithAPicture> next;
  for (std::uint32_t i = 0; i < seen.number_of_slots; ++i) {
    const SlotWithAPicture candidate = what_was_seen_in(i, seen);
    const bool is_newer_than_the_last = candidate.sequence > last_sequence;
    const bool is_older_than_the_choice = !next.has_value() || candidate.sequence < next->sequence;
    if (is_newer_than_the_last && is_older_than_the_choice) {
      next = candidate;
    }
  }
  return next;
}

bool try_to_borrow(const SlotWithAPicture& chosen, StateOfAReader& reader, const RowOfSlots& slots) {
  // 적은 뒤에 본다. 차례를 바꾸면, 본 뒤에 쓰는 쪽이 거두어 가고 그것을 모른 채 읽게 된다.
  announce_that_it_will_read(chosen.slot, reader);
  if (still_holds(chosen, slots)) {
    return true;
  }
  give_back_what_it_borrowed(reader);
  return false;
}

void give_back_what_it_borrowed(StateOfAReader& reader) {
  reader.slot_in_use.store(kNoSlot, std::memory_order_release);
}

bool try_to_take_away(std::uint32_t slot, const RowOfSlots& slots, const RowOfReaders& readers) {
  if (is_borrowed(slot, readers)) {
    return false;
  }
  // 위에서 보았어도 지운 뒤에 다시 본다. 그 사이에 빌려 간 쪽이 있을 수 있다.
  const std::uint64_t sequence_before = erase_the_sequence_of(slot, slots);
  if (is_borrowed(slot, readers)) {
    slots.at(slot).sequence.store(sequence_before, std::memory_order_seq_cst);
    return false;
  }
  return true;
}

void announce_that_it_will_read(std::uint32_t slot, StateOfAReader& reader) {
  reader.slot_in_use.store(slot, std::memory_order_seq_cst);
}

bool still_holds(const SlotWithAPicture& chosen, const RowOfSlots& slots) {
  return slots.at(chosen.slot).sequence.load(std::memory_order_seq_cst) == chosen.sequence;
}

std::uint64_t erase_the_sequence_of(std::uint32_t slot, const RowOfSlots& slots) {
  return slots.at(slot).sequence.exchange(kSequenceOfAnEmptySlot, std::memory_order_seq_cst);
}

bool is_borrowed(std::uint32_t slot, const RowOfReaders& readers) {
  for (std::uint32_t i = 0; i < readers.size(); ++i) {
    if (readers.at(i).slot_in_use.load(std::memory_order_seq_cst) == slot) {
      return true;
    }
  }
  return false;
}

namespace {

SlotWithAPicture what_was_seen_in(std::uint32_t slot, const SequencesOfTheSlots& seen) {
  SlotWithAPicture picture = {};
  picture.slot = slot;
  picture.sequence = seen.sequences.at(slot);
  return picture;
}

}  // namespace

}  // namespace picture_ring
