#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "borrowing_a_slot.hpp"
#include "ring_in_ordinary_memory.hpp"
#include "side_of_a_reader.hpp"
#include "side_of_the_writer.hpp"

// 쓰는 스레드 하나와 읽는 스레드 여럿이 쉬지 않고 돈다(규칙 4-6의 부하 시험). TSan으로 빌드하면 같은 화소를 함께 쓴
// 일이 한 번이라도 있으면 알려 준다. TSan 없이도 찢어진 장면(두 장면의 화소가 섞인 장면)이 있는지 센다.
namespace picture_ring {
namespace {

using std::chrono::microseconds;
using std::chrono::nanoseconds;
using std::chrono::seconds;

// 장면의 모든 화소는 그 순번에서 나온 값 하나다. 다른 값이 섞여 있으면 찢어진 것이다.
std::uint8_t color_of(std::uint64_t sequence) {
  return static_cast<std::uint8_t>(sequence % 251);
}

std::ptrdiff_t pixels_of_another_color(const std::uint8_t* first, std::ptrdiff_t how_many, std::uint8_t color) {
  return how_many - std::count(first, std::next(first, how_many), color);
}

struct ReportOfAReader {
  std::uint64_t pictures = 0;
  std::uint64_t torn_pictures = 0;
  std::uint64_t pictures_with_another_time = 0;
  std::uint64_t pictures_out_of_order = 0;
};

using WayOfBorrowing = std::optional<SlotWithAPicture> (SideOfAReader::*)(std::uint64_t);

struct HabitOfAReader {
  WayOfBorrowing borrow = &SideOfAReader::borrow_the_newest_after;
  microseconds time_to_hold_a_picture = microseconds::zero();
};

HabitOfAReader reads_the_newest() {
  return HabitOfAReader();
}

HabitOfAReader reads_one_after_another() {
  HabitOfAReader habit;
  habit.borrow = &SideOfAReader::borrow_the_next_after;
  return habit;
}

HabitOfAReader reads_the_newest_slowly() {
  HabitOfAReader habit;
  habit.time_to_hold_a_picture = microseconds(200);
  return habit;
}

class ReadingThread {
 public:
  ReadingThread(RingInOrdinaryMemory& ring, std::uint32_t own_place, HabitOfAReader habit)
      : ring_(&ring), side_(ring.cells(), own_place), habit_(habit) {
  }

  void read_until_the_writer_closes() {
    while (side_.wait_for_a_picture_after(last_sequence_, seconds(20)) == OutcomeOfWaiting::kNewPicture) {
      const std::optional<SlotWithAPicture> borrowed = (side_.*habit_.borrow)(last_sequence_);
      if (borrowed.has_value()) {
        look_at(borrowed.value());
        side_.give_back_the_picture();
      }
    }
  }

  [[nodiscard]] const ReportOfAReader& report() const {
    return report_;
  }

 private:
  // 장면을 두 번에 나눠 본다. 그 사이에 오래 쥐고 있어도 화소가 바뀌면 안 된다.
  void look_at(const SlotWithAPicture& borrowed) {
    const std::uint8_t color = color_of(borrowed.sequence);
    const std::uint8_t* const first = ring_->pixels_in(borrowed.slot);
    const std::ptrdiff_t half = static_cast<std::ptrdiff_t>(ring_->bytes_of_a_picture()) / 2;
    std::ptrdiff_t wrong_pixels = pixels_of_another_color(first, half, color);
    if (habit_.time_to_hold_a_picture > microseconds::zero()) {
      std::this_thread::sleep_for(habit_.time_to_hold_a_picture);
    }
    wrong_pixels += pixels_of_another_color(std::next(first, half), half, color);

    report_.pictures += 1;
    if (wrong_pixels > 0) {
      report_.torn_pictures += 1;
    }
    if (side_.time_of_the_capture_in(borrowed.slot) != nanoseconds(borrowed.sequence)) {
      report_.pictures_with_another_time += 1;
    }
    if (borrowed.sequence <= last_sequence_) {
      report_.pictures_out_of_order += 1;
    }
    last_sequence_ = borrowed.sequence;
  }

  RingInOrdinaryMemory* ring_;
  SideOfAReader side_;
  HabitOfAReader habit_;
  std::uint64_t last_sequence_ = 0;
  ReportOfAReader report_;
};

// 버린 장면의 수를 돌려준다.
int write_pictures(int how_many, RingInOrdinaryMemory& ring) {
  SideOfTheWriter writer(ring.cells());
  std::uint64_t next_sequence = 1;
  int pictures_dropped = 0;
  for (int i = 0; i < how_many; ++i) {
    const std::optional<std::uint32_t> slot = writer.take_a_slot();
    if (slot.has_value()) {
      std::fill_n(ring.pixels_in(slot.value()), ring.bytes_of_a_picture(), color_of(next_sequence));
      writer.publish(nanoseconds(next_sequence));
      next_sequence += 1;
    } else {
      pictures_dropped += 1;
    }
  }
  writer.close();
  return pictures_dropped;
}

TEST(ManyThreadsOnOneRing, NeverSeeATornPicture) {
  constexpr int kNumberOfPictures = 300'000;
  RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{3}, Slots{5}));
  const std::vector<HabitOfAReader> habits = {reads_the_newest(), reads_one_after_another(), reads_the_newest_slowly()};
  std::vector<ReadingThread> readers;
  readers.reserve(habits.size());
  for (std::uint32_t i = 0; i < habits.size(); ++i) {
    readers.emplace_back(ring, i, habits.at(i));
  }
  std::vector<std::thread> threads;
  threads.reserve(readers.size());
  for (ReadingThread& reader : readers) {
    threads.emplace_back([&reader]() {
      reader.read_until_the_writer_closes();
    });
  }
  const int pictures_dropped = write_pictures(kNumberOfPictures, ring);
  for (std::thread& thread : threads) {
    thread.join();
  }

  EXPECT_LT(pictures_dropped, kNumberOfPictures / 100);
  for (const ReadingThread& reader : readers) {
    EXPECT_GT(reader.report().pictures, 0U);
    EXPECT_EQ(reader.report().torn_pictures, 0U);
    EXPECT_EQ(reader.report().pictures_with_another_time, 0U);
    EXPECT_EQ(reader.report().pictures_out_of_order, 0U);
  }
}

struct OutcomeOfTheContest {
  std::uint64_t times_it_had_the_slot = 0;
  std::uint64_t times_it_backed_off = 0;
  std::uint64_t torn_pictures = 0;
  std::uint64_t pictures_lost = 0;
};

// 같은 장면은 한 번만 빌린다. 그래야 쓰는 쪽에도 차례가 오고, 새 장면이 나올 때마다 셋이 한꺼번에 달려든다.
void borrow_every_new_picture_in_the_slot(RingInOrdinaryMemory& ring,
                                          std::uint32_t own_place,
                                          const std::atomic<bool>& contest_is_over,
                                          OutcomeOfTheContest& outcome) {
  const RowOfSlots& slots = ring.cells().slots;
  StateOfAReader& own_state = ring.cells().readers.at(own_place);
  std::uint64_t last_sequence = 0;
  SlotWithAPicture seen = {};
  while (!contest_is_over.load()) {
    seen.sequence = slots.at(seen.slot).sequence.load();
    if (seen.sequence == kSequenceOfAnEmptySlot || seen.sequence == last_sequence) {
      continue;
    }
    if (try_to_borrow(seen, own_state, slots)) {
      const auto how_many = static_cast<std::ptrdiff_t>(ring.bytes_of_a_picture());
      outcome.times_it_had_the_slot += 1;
      last_sequence = seen.sequence;
      if (pixels_of_another_color(ring.pixels_in(seen.slot), how_many, color_of(seen.sequence)) > 0) {
        outcome.torn_pictures += 1;
      }
      give_back_what_it_borrowed(own_state);
    } else {
      outcome.times_it_backed_off += 1;
    }
  }
}

OutcomeOfTheContest write_into_the_slot_for(std::chrono::milliseconds length, RingInOrdinaryMemory& ring) {
  constexpr std::uint32_t kTheSlot = 0;
  const CellsOfTheRing& cells = ring.cells();
  const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now() + length;
  OutcomeOfTheContest outcome = {};
  while (std::chrono::steady_clock::now() < end) {
    if (try_to_take_away(kTheSlot, cells.slots, cells.readers)) {
      outcome.times_it_had_the_slot += 1;
      const std::uint64_t sequence = outcome.times_it_had_the_slot;
      std::fill_n(ring.pixels_in(kTheSlot), ring.bytes_of_a_picture(), color_of(sequence));
      cells.slots.at(kTheSlot).sequence.store(sequence);
    } else {
      outcome.times_it_backed_off += 1;
      // 물러났으면 장면은 그대로 있어야 한다. 순번을 바꾸는 것은 이 스레드뿐이라 여기서 읽은 값은 바뀌지 않는다.
      if (cells.slots.at(kTheSlot).sequence.load() != outcome.times_it_had_the_slot) {
        outcome.pictures_lost += 1;
      }
    }
  }
  return outcome;
}

void print_the_outcome(const std::string& who, const OutcomeOfTheContest& outcome) {
  std::cout << "    " << who << ": 슬롯을 가진 것 " << outcome.times_it_had_the_slot << "번, 물러난 것 "
            << outcome.times_it_backed_off << "번\n";
}

TEST(ManyThreadsOnOneSlot, NeverHaveItTogether) {
  // 링에서는 드물게 겹치는 걸음이, 슬롯 하나를 두고 다투면 자주 겹친다. 횟수가 아니라 시간을 정한다. 읽는 쪽 둘이
  // 번갈아 쥐고 있으면 쓰는 쪽이 차례를 얻는 데 얼마나 걸릴지 PC마다 다르기 때문이다.
  RingInOrdinaryMemory ring(ring_of_small_pictures(Readers{2}, Slots{4}));
  std::atomic<bool> contest_is_over = false;
  std::vector<OutcomeOfTheContest> outcomes(2);
  std::vector<std::thread> threads;
  threads.reserve(outcomes.size());
  for (std::uint32_t i = 0; i < outcomes.size(); ++i) {
    threads.emplace_back([&ring, i, &contest_is_over, &outcomes]() {
      borrow_every_new_picture_in_the_slot(ring, i, contest_is_over, outcomes.at(i));
    });
  }
  const OutcomeOfTheContest outcome_of_the_writer = write_into_the_slot_for(std::chrono::milliseconds(1000), ring);
  contest_is_over.store(true);
  for (std::thread& thread : threads) {
    thread.join();
  }

  print_the_outcome("쓰는 쪽", outcome_of_the_writer);
  EXPECT_GT(outcome_of_the_writer.times_it_had_the_slot, 0U);
  EXPECT_EQ(outcome_of_the_writer.pictures_lost, 0U);
  for (const OutcomeOfTheContest& outcome : outcomes) {
    print_the_outcome("읽는 쪽", outcome);
    EXPECT_GT(outcome.times_it_had_the_slot, 0U);
    EXPECT_EQ(outcome.torn_pictures, 0U);
  }
}

}  // namespace
}  // namespace picture_ring
