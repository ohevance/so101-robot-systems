#include "borrowing_a_slot.hpp"

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

#include "ring_in_ordinary_memory.hpp"

namespace picture_ring {
namespace {

constexpr std::uint32_t kSlot = 1;
constexpr std::uint64_t kSequence = 5;

SlotWithAPicture the_picture() {
  SlotWithAPicture picture = {};
  picture.slot = kSlot;
  picture.sequence = kSequence;
  return picture;
}

// 읽는 쪽 둘과 슬롯 넷. 슬롯 1에 순번 5의 장면이 있다.
class BorrowingASlot : public testing::Test {
 protected:
  BorrowingASlot() : ring_(ring_of_small_pictures(Readers{2}, Slots{4})) {
    sequence_in_the_slot().store(kSequence);
  }

  std::atomic<std::uint64_t>& sequence_in_the_slot() {
    return slots().at(kSlot).sequence;
  }

  const RowOfSlots& slots() {
    return ring_.cells().slots;
  }

  const RowOfReaders& readers() {
    return ring_.cells().readers;
  }

  StateOfAReader& first_reader() {
    return readers().at(0);
  }

  StateOfAReader& second_reader() {
    return readers().at(1);
  }

 private:
  RingInOrdinaryMemory ring_;
};

TEST_F(BorrowingASlot, ABorrowedSlotIsNotTakenAway) {
  EXPECT_TRUE(try_to_borrow(the_picture(), first_reader(), slots()));
  EXPECT_FALSE(try_to_take_away(kSlot, slots(), readers()));
  EXPECT_EQ(sequence_in_the_slot().load(), kSequence);
}

TEST_F(BorrowingASlot, ASlotThatWasGivenBackIsTakenAway) {
  ASSERT_TRUE(try_to_borrow(the_picture(), first_reader(), slots()));
  give_back_what_it_borrowed(first_reader());
  EXPECT_TRUE(try_to_take_away(kSlot, slots(), readers()));
  EXPECT_EQ(sequence_in_the_slot().load(), kSequenceOfAnEmptySlot);
}

TEST_F(BorrowingASlot, ASlotStaysUntilTheLastReaderGivesItBack) {
  ASSERT_TRUE(try_to_borrow(the_picture(), first_reader(), slots()));
  ASSERT_TRUE(try_to_borrow(the_picture(), second_reader(), slots()));
  give_back_what_it_borrowed(first_reader());
  EXPECT_FALSE(try_to_take_away(kSlot, slots(), readers()));
  give_back_what_it_borrowed(second_reader());
  EXPECT_TRUE(try_to_take_away(kSlot, slots(), readers()));
}

TEST_F(BorrowingASlot, APictureThatWasReplacedIsNotBorrowed) {
  sequence_in_the_slot().store(kSequence + 1);
  EXPECT_FALSE(try_to_borrow(the_picture(), first_reader(), slots()));
  EXPECT_EQ(first_reader().slot_in_use.load(), kNoSlot);
}

TEST_F(BorrowingASlot, APictureThatWasTakenAwayIsNotBorrowed) {
  ASSERT_TRUE(try_to_take_away(kSlot, slots(), readers()));
  EXPECT_FALSE(try_to_borrow(the_picture(), first_reader(), slots()));
  EXPECT_EQ(first_reader().slot_in_use.load(), kNoSlot);
}

// 읽는 쪽의 두 걸음과 쓰는 쪽의 두 걸음이 섞이는 차례는 여섯 가지뿐이다. 하나씩 모두 돌려, 둘이 함께 슬롯을 갖는 차례가
// 없는지 본다. 걸음마다 seq_cst이므로 실제로 일어나는 일은 이 여섯 가지 가운데 하나다.
enum class Step : std::uint8_t {
  kReaderAnnounces,
  kReaderLooks,
  kWriterErases,
  kWriterLooks,
};

using NameAndSteps = std::pair<std::string, std::vector<Step>>;

class EveryOrderOfTheSteps : public BorrowingASlot, public testing::WithParamInterface<NameAndSteps> {
 protected:
  void take(Step step) {
    switch (step) {
      case Step::kReaderAnnounces:
        announce_that_it_will_read(kSlot, first_reader());
        break;
      case Step::kReaderLooks:
        reader_has_the_slot_ = still_holds(the_picture(), slots());
        break;
      case Step::kWriterErases:
        erase_the_sequence_of(kSlot, slots());
        break;
      case Step::kWriterLooks:
        writer_has_the_slot_ = !is_borrowed(kSlot, readers());
        break;
    }
  }

  [[nodiscard]] bool both_have_the_slot() const {
    return reader_has_the_slot_ && writer_has_the_slot_;
  }

 private:
  bool reader_has_the_slot_ = false;
  bool writer_has_the_slot_ = false;
};

TEST_P(EveryOrderOfTheSteps, NeverGivesTheSlotToBoth) {
  for (const Step step : GetParam().second) {
    take(step);
  }
  EXPECT_FALSE(both_have_the_slot());
}

std::vector<NameAndSteps> every_order_of_the_steps() {
  const Step announces = Step::kReaderAnnounces;
  const Step reader_looks = Step::kReaderLooks;
  const Step erases = Step::kWriterErases;
  const Step writer_looks = Step::kWriterLooks;
  return {
      {"ReaderThenWriter", {announces, reader_looks, erases, writer_looks}},
      {"WriterErasesBetween", {announces, erases, reader_looks, writer_looks}},
      {"WriterDoesBothBetween", {announces, erases, writer_looks, reader_looks}},
      {"ReaderDoesBothBetween", {erases, announces, reader_looks, writer_looks}},
      {"ReaderAnnouncesBetween", {erases, announces, writer_looks, reader_looks}},
      {"WriterThenReader", {erases, writer_looks, announces, reader_looks}},
  };
}

INSTANTIATE_TEST_SUITE_P(Orders,
                         EveryOrderOfTheSteps,
                         testing::ValuesIn(every_order_of_the_steps()),
                         [](const testing::TestParamInfo<NameAndSteps>& order) {
                           return order.param.first;
                         });

}  // namespace
}  // namespace picture_ring
