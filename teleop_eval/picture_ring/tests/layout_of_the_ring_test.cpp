#include "layout_of_the_ring.hpp"

#include <gtest/gtest.h>

#include "ring_in_ordinary_memory.hpp"

namespace picture_ring {
namespace {

constexpr std::size_t kBytesOfAPage = 4096;

NumbersOfTheRing numbers_with(Readers readers, Slots slots) {
  NumbersOfTheRing numbers = {};
  numbers.shape.height_in_pixels = 480;
  numbers.shape.width_in_pixels = 640;
  numbers.shape.bytes_per_pixel = 3;
  numbers.largest_number_of_readers = readers.how_many;
  numbers.number_of_slots = slots.how_many;
  return numbers;
}

bool has_places(Readers readers, Slots slots) {
  return places_in_the_file_for(numbers_with(readers, slots), kBytesOfAPage).has_value();
}

TEST(PlacesInTheFile, PutThePixelsOnAPageOfTheirOwn) {
  const std::optional<PlacesInTheFile> places =
      places_in_the_file_for(numbers_with(Readers{3}, Slots{5}), kBytesOfAPage);
  ASSERT_TRUE(places.has_value());
  // 머리 128, 슬롯 5개 320, 읽는 쪽 3개 192를 더하면 640바이트다. 화소는 다음 쪽(4096)에서 시작한다.
  EXPECT_EQ(places->offset_of_the_slots, 128U);
  EXPECT_EQ(places->offset_of_the_readers, 448U);
  EXPECT_EQ(places->offset_of_the_pixels, 4'096U);
  EXPECT_EQ(places->bytes_of_a_picture, 921'600U);
  EXPECT_EQ(places->bytes_from_slot_to_slot, 921'600U);
  EXPECT_EQ(places->number_of_bytes, 4'612'096U);
}

TEST(PlacesInTheFile, RoundTheDistanceBetweenSlotsUpToACacheLine) {
  NumbersOfTheRing numbers = numbers_with(Readers{1}, Slots{3});
  numbers.shape.height_in_pixels = 1;
  numbers.shape.width_in_pixels = 64;
  numbers.shape.bytes_per_pixel = 1;
  EXPECT_EQ(places_in_the_file_for(numbers, kBytesOfAPage)->bytes_from_slot_to_slot, 64U);
  numbers.shape.width_in_pixels = 65;
  EXPECT_EQ(places_in_the_file_for(numbers, kBytesOfAPage)->bytes_from_slot_to_slot, 128U);
}

TEST(PlacesInTheFile, NeedTwoMoreSlotsThanReaders) {
  EXPECT_TRUE(has_places(Readers{1}, Slots{3}));
  EXPECT_FALSE(has_places(Readers{1}, Slots{2}));
  EXPECT_TRUE(has_places(Readers{4}, Slots{6}));
  EXPECT_FALSE(has_places(Readers{4}, Slots{5}));
}

TEST(PlacesInTheFile, NeedAtLeastOneReader) {
  EXPECT_FALSE(has_places(Readers{0}, Slots{3}));
}

TEST(PlacesInTheFile, StopAtSixtyFourSlots) {
  EXPECT_TRUE(has_places(Readers{1}, Slots{64}));
  EXPECT_FALSE(has_places(Readers{1}, Slots{65}));
}

TEST(PlacesInTheFile, AreMissingWhenANumberOfReadersWouldWrapAround) {
  // 4294967295 + 2는 32비트에서 1이 된다. 더하기 전에 상한을 보아야 거절한다.
  EXPECT_FALSE(has_places(Readers{4'294'967'295U}, Slots{3}));
}

TEST(PlacesInTheFile, AreMissingForAPictureWithoutPixels) {
  NumbersOfTheRing numbers = numbers_with(Readers{1}, Slots{3});
  numbers.shape.width_in_pixels = 0;
  EXPECT_EQ(places_in_the_file_for(numbers, kBytesOfAPage), std::nullopt);
}

TEST(CellsOfTheRing, StandOnCacheLinesOfTheirOwn) {
  EXPECT_EQ(sizeof(HeaderOfTheRing), 128U);
  EXPECT_EQ(sizeof(StateOfASlot), 64U);
  EXPECT_EQ(sizeof(StateOfAReader), 64U);
}

TEST(RowOfCells, RefusesTheCellAfterTheLast) {
  StateOfAReader reader = {};
  const RowOfReaders readers(&reader, 1);
  EXPECT_EQ(&readers.at(0), &reader);
  EXPECT_THROW(static_cast<void>(readers.at(1)), std::out_of_range);
}

}  // namespace
}  // namespace picture_ring
