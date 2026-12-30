#include "side_of_a_reader.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <iterator>
#include <stdexcept>

#include "ring_in_ordinary_memory.hpp"
#include "side_of_the_writer.hpp"

namespace picture_ring {
namespace {

// 읽는 쪽 둘과 슬롯 넷. 쓰는 쪽은 순번과 같은 값으로 장면을 채운다.
class SideOfAReaderTest : public testing::Test {
 protected:
  SideOfAReaderTest()
      : ring_(ring_of_small_pictures(Readers{2}, Slots{4})), writer_(ring_.cells()), reader_(ring_.cells(), 0) {
  }

  void publish_pictures(int how_many) {
    for (int i = 0; i < how_many; ++i) {
      const std::uint32_t slot = writer_.take_a_slot().value();
      last_published_ += 1;
      std::fill_n(ring_.pixels_in(slot), ring_.bytes_of_a_picture(), static_cast<std::uint8_t>(last_published_));
      writer_.publish(std::chrono::microseconds(last_published_));
    }
  }

  bool every_pixel_is(std::uint8_t value, const SlotWithAPicture& borrowed) {
    const std::uint8_t* const pixels = ring_.pixels_in(borrowed.slot);
    const auto how_many = static_cast<std::ptrdiff_t>(ring_.bytes_of_a_picture());
    return std::count(pixels, std::next(pixels, how_many), value) == how_many;
  }

  const CellsOfTheRing& cells() {
    return ring_.cells();
  }

  SideOfAReader& reader() {
    return reader_;
  }

 private:
  RingInOrdinaryMemory ring_;
  SideOfTheWriter writer_;
  SideOfAReader reader_;
  std::uint64_t last_published_ = 0;
};

TEST_F(SideOfAReaderTest, BorrowsTheNewestAndSkipsTheOnesBetween) {
  publish_pictures(3);
  EXPECT_EQ(reader().borrow_the_newest_after(0)->sequence, 3U);
}

TEST_F(SideOfAReaderTest, BorrowsTheNextOneByOne) {
  publish_pictures(3);
  EXPECT_EQ(reader().borrow_the_next_after(0)->sequence, 1U);
  reader().give_back_the_picture();
  EXPECT_EQ(reader().borrow_the_next_after(1)->sequence, 2U);
}

TEST_F(SideOfAReaderTest, BorrowsTheOldestThatIsLeftAfterFallingBehind) {
  // 슬롯이 넷이라 열 장을 쓰면 7, 8, 9, 10만 남는다. 1 다음을 달라고 하면 7을 받고, 잃은 것은 2에서 6까지 다섯 장이다.
  publish_pictures(10);
  EXPECT_EQ(reader().borrow_the_next_after(1)->sequence, 7U);
}

TEST_F(SideOfAReaderTest, BorrowsNothingWhenNothingIsNew) {
  EXPECT_EQ(reader().borrow_the_newest_after(0), std::nullopt);
  publish_pictures(2);
  EXPECT_EQ(reader().borrow_the_newest_after(2), std::nullopt);
  EXPECT_EQ(reader().borrow_the_next_after(2), std::nullopt);
  EXPECT_EQ(reader().borrow_the_newest_after(1)->sequence, 2U);
}

TEST_F(SideOfAReaderTest, KeepsTheBorrowedPictureWhileTheWriterGoesRoundTheRing) {
  publish_pictures(1);
  const SlotWithAPicture borrowed = reader().borrow_the_newest_after(0).value();
  publish_pictures(100);
  EXPECT_TRUE(every_pixel_is(1, borrowed));
  EXPECT_EQ(reader().time_of_the_capture_in(borrowed.slot), std::chrono::microseconds(1));
}

TEST_F(SideOfAReaderTest, RefusesASecondPictureAtOnce) {
  publish_pictures(1);
  ASSERT_TRUE(reader().borrow_the_newest_after(0).has_value());
  EXPECT_THROW(static_cast<void>(reader().borrow_the_newest_after(0)), std::logic_error);
  EXPECT_THROW(static_cast<void>(reader().borrow_the_next_after(0)), std::logic_error);
  reader().give_back_the_picture();
  EXPECT_TRUE(reader().borrow_the_newest_after(0).has_value());
}

TEST_F(SideOfAReaderTest, GivesUpInARingWhoseNewestPictureIsNowhere) {
  // 머리는 순번 9의 장면이 있다고 하는데 어느 슬롯에도 없다. 깨진 링에서도 끝없이 찾지 않고 돌아와야 한다.
  cells().header->sequence_of_the_newest_picture.store(9);
  EXPECT_EQ(reader().borrow_the_newest_after(0), std::nullopt);
}

TEST_F(SideOfAReaderTest, ClearsWhatTheOwnerBeforeItLeftBehind) {
  cells().readers.at(1).slot_in_use.store(2);
  const SideOfAReader new_owner(cells(), 1);
  EXPECT_EQ(cells().readers.at(1).slot_in_use.load(), kNoSlot);
}

}  // namespace
}  // namespace picture_ring
