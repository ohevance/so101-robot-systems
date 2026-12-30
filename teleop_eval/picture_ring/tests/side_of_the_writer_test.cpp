#include "side_of_the_writer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "borrowing_a_slot.hpp"
#include "ring_in_ordinary_memory.hpp"

namespace picture_ring {
namespace {

constexpr std::chrono::nanoseconds kSomeTime = std::chrono::nanoseconds(1);

std::uint32_t slot_of_the_next_picture(SideOfTheWriter& writer) {
  const std::uint32_t slot = writer.take_a_slot().value();
  writer.publish(kSomeTime);
  return slot;
}

void let_the_reader_hold(std::uint32_t slot, StateOfAReader& reader) {
  reader.slot_in_use.store(slot);
}

TEST(SideOfTheWriter, CountsThePicturesFromOne) {
  const RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{1}, Slots{3}));
  SideOfTheWriter writer(ring.cells());
  writer.take_a_slot();
  EXPECT_EQ(writer.publish(kSomeTime), 1U);
  writer.take_a_slot();
  EXPECT_EQ(writer.publish(kSomeTime), 2U);
}

std::vector<std::uint32_t> slots_of_the_next_pictures(int how_many, SideOfTheWriter& writer) {
  std::vector<std::uint32_t> slots(static_cast<std::size_t>(how_many));
  std::generate(slots.begin(), slots.end(), [&writer]() {
    return slot_of_the_next_picture(writer);
  });
  return slots;
}

TEST(SideOfTheWriter, GoesRoundTheRing) {
  const RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{1}, Slots{3}));
  SideOfTheWriter writer(ring.cells());
  EXPECT_EQ(slots_of_the_next_pictures(7, writer), std::vector<std::uint32_t>({0, 1, 2, 0, 1, 2, 0}));
}

TEST(SideOfTheWriter, GoesPastASlotThatIsBorrowed) {
  const RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{1}, Slots{3}));
  SideOfTheWriter writer(ring.cells());
  const std::uint32_t slot_borrowed = slot_of_the_next_picture(writer);
  let_the_reader_hold(slot_borrowed, ring.cells().readers.at(0));
  EXPECT_EQ(slots_of_the_next_pictures(6, writer), std::vector<std::uint32_t>({1, 2, 1, 2, 1, 2}));
  EXPECT_EQ(ring.cells().slots.at(slot_borrowed).sequence.load(), 1U);
}

TEST(SideOfTheWriter, OverwritesTheOldestPictureFirst) {
  const RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{1}, Slots{4}));
  SideOfTheWriter writer(ring.cells());
  StateOfAReader& reader = ring.cells().readers.at(0);
  const std::uint32_t slot_borrowed = slot_of_the_next_picture(writer);
  let_the_reader_hold(slot_borrowed, reader);
  slots_of_the_next_pictures(4, writer);
  // 빌려 간 동안 링은 3, 4, 5까지 나아갔다. 돌려받은 순번 1이 이제 가장 오래된 것이므로 3보다 먼저 덮는다.
  give_back_what_it_borrowed(reader);
  EXPECT_EQ(slot_of_the_next_picture(writer), slot_borrowed);
}

TEST(SideOfTheWriter, FindsASlotWhileEveryReaderHoldsAPicture) {
  const RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{3}, Slots{5}));
  SideOfTheWriter writer(ring.cells());
  for (std::uint32_t i = 0; i < 3; ++i) {
    let_the_reader_hold(slot_of_the_next_picture(writer), ring.cells().readers.at(i));
  }
  for (int i = 0; i < 20; ++i) {
    EXPECT_GE(slot_of_the_next_picture(writer), 3U);
  }
}

TEST(SideOfTheWriter, GivesUpRatherThanTakeTheNewestPicture) {
  // 자리가 하나뿐인 링에서는 생기지 않는 일이다. 읽는 쪽을 하나 더 만들어 조건 3을 깨고, 가장 새 장면만 남긴다.
  const RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{1}, Slots{3}));
  std::vector<StateOfAReader> two_readers(2);
  CellsOfTheRing cells = ring.cells();
  cells.readers = RowOfReaders(two_readers.data(), 2);
  let_the_reader_hold(kNoSlot, two_readers.at(0));
  let_the_reader_hold(kNoSlot, two_readers.at(1));
  SideOfTheWriter writer(cells);
  const std::vector<std::uint32_t> slots = slots_of_the_next_pictures(3, writer);
  let_the_reader_hold(slots.at(0), two_readers.at(0));
  EXPECT_EQ(writer.take_a_slot(), slots.at(1));
  writer.put_down_the_slot();
  let_the_reader_hold(slots.at(1), two_readers.at(1));
  EXPECT_EQ(writer.take_a_slot(), std::nullopt);
  EXPECT_EQ(cells.slots.at(slots.at(2)).sequence.load(), 3U);
}

TEST(SideOfTheWriter, RefusesASecondSlotAtOnce) {
  const RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{1}, Slots{3}));
  SideOfTheWriter writer(ring.cells());
  ASSERT_TRUE(writer.take_a_slot().has_value());
  EXPECT_THROW(static_cast<void>(writer.take_a_slot()), std::logic_error);
  writer.put_down_the_slot();
  EXPECT_TRUE(writer.take_a_slot().has_value());
}

TEST(SideOfTheWriter, RefusesToPublishWithoutASlot) {
  const RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{1}, Slots{3}));
  SideOfTheWriter writer(ring.cells());
  EXPECT_THROW(writer.publish(kSomeTime), std::logic_error);
}

TEST(SideOfTheWriter, ShowsNothingOfAPictureThatWasNotPublished) {
  const RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{1}, Slots{3}));
  SideOfTheWriter writer(ring.cells());
  slot_of_the_next_picture(writer);
  const std::uint32_t slot_put_down = writer.take_a_slot().value();
  writer.put_down_the_slot();
  EXPECT_EQ(ring.cells().slots.at(slot_put_down).sequence.load(), kSequenceOfAnEmptySlot);
  EXPECT_EQ(ring.cells().header->sequence_of_the_newest_picture.load(), 1U);
}

}  // namespace
}  // namespace picture_ring
