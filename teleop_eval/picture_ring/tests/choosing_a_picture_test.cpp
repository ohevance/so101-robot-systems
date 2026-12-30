#include <gtest/gtest.h>

#include <initializer_list>
#include <string>

#include "borrowing_a_slot.hpp"

namespace picture_ring {
namespace {

SequencesOfTheSlots slots_with(std::initializer_list<std::uint64_t> sequences) {
  SequencesOfTheSlots seen = {};
  for (const std::uint64_t sequence : sequences) {
    seen.sequences.at(seen.number_of_slots) = sequence;
    seen.number_of_slots += 1;
  }
  return seen;
}

// 무엇을 골랐는지 읽히는 글로. 예: "슬롯 1의 순번 7"
std::string in_words(const std::optional<SlotWithAPicture>& choice) {
  if (!choice.has_value()) {
    return "없음";
  }
  return "슬롯 " + std::to_string(choice->slot) + "의 순번 " + std::to_string(choice->sequence);
}

TEST(ChoosingTheNewest, TakesTheLargestSequence) {
  EXPECT_EQ(in_words(choose_the_newest_after(slots_with({6, 7, 3, 4, 5}), 4)), "슬롯 1의 순번 7");
}

TEST(ChoosingTheNewest, TakesNothingThatWasSeenAlready) {
  EXPECT_EQ(in_words(choose_the_newest_after(slots_with({6, 7, 3}), 6)), "슬롯 1의 순번 7");
  EXPECT_EQ(in_words(choose_the_newest_after(slots_with({6, 7, 3}), 7)), "없음");
  EXPECT_EQ(in_words(choose_the_newest_after(slots_with({6, 7, 3}), 8)), "없음");
}

TEST(ChoosingTheNewest, TakesNothingFromEmptySlots) {
  EXPECT_EQ(in_words(choose_the_newest_after(slots_with({0, 0, 0}), 0)), "없음");
  EXPECT_EQ(in_words(choose_the_newest_after(slots_with({0, 1, 0}), 0)), "슬롯 1의 순번 1");
}

TEST(ChoosingTheNext, TakesTheOneRightAfterTheLast) {
  EXPECT_EQ(in_words(choose_the_next_after(slots_with({6, 7, 3, 4, 5}), 4)), "슬롯 4의 순번 5");
}

TEST(ChoosingTheNext, TakesTheOldestThatIsLeftWhenPicturesWereLost) {
  EXPECT_EQ(in_words(choose_the_next_after(slots_with({6, 7, 8, 4, 5}), 1)), "슬롯 3의 순번 4");
}

TEST(ChoosingTheNext, TakesNothingThatWasSeenAlready) {
  EXPECT_EQ(in_words(choose_the_next_after(slots_with({6, 7, 3}), 6)), "슬롯 1의 순번 7");
  EXPECT_EQ(in_words(choose_the_next_after(slots_with({6, 7, 3}), 7)), "없음");
}

TEST(ChoosingTheNext, SkipsEmptySlots) {
  EXPECT_EQ(in_words(choose_the_next_after(slots_with({0, 2, 1}), 0)), "슬롯 2의 순번 1");
  EXPECT_EQ(in_words(choose_the_next_after(slots_with({0, 0, 0}), 0)), "없음");
}

}  // namespace
}  // namespace picture_ring
