#include "opening_a_ring.hpp"

#include <gtest/gtest.h>

#include <cerrno>
#include <stdexcept>
#include <system_error>

#include "name_of_a_ring_for_a_test.hpp"
#include "picture_ring/picture_reader.hpp"
#include "picture_ring/picture_writer.hpp"

namespace picture_ring {
namespace {

// 손으로 만든 공유 메모리. 머리의 값을 하나씩 틀리게 적어 볼 수 있다. 처음에는 모두 맞는 값이다.
class RingMadeByHand {
 public:
  explicit RingMadeByHand(std::size_t bytes_missing_at_the_end)
      : name_(name_of_a_ring_for_a_test()),
        file_(SharedMemoryFile::create(name_, places_of_a_right_ring().number_of_bytes - bytes_missing_at_the_end)),
        header_memory_(file_, part_between(0, sizeof(HeaderOfTheRing)), AccessToTheMemory::kReadAndWrite) {
    header().version_of_the_layout = kVersionOfTheLayout;
    header().bytes_of_a_page = static_cast<std::uint32_t>(bytes_of_a_memory_page());
    header().numbers = numbers_of_a_right_ring();
    header().mark.store(kMarkOfAFinishedRing);
  }

  ~RingMadeByHand() {
    remove_the_name_of_the_shared_memory(name_);
  }

  RingMadeByHand(const RingMadeByHand&) = delete;
  RingMadeByHand& operator=(const RingMadeByHand&) = delete;
  RingMadeByHand(RingMadeByHand&&) = delete;
  RingMadeByHand& operator=(RingMadeByHand&&) = delete;

  [[nodiscard]] HeaderOfTheRing& header() const {
    return *static_cast<HeaderOfTheRing*>(header_memory_.start());
  }

  [[nodiscard]] const std::string& name() const {
    return name_;
  }

 private:
  static NumbersOfTheRing numbers_of_a_right_ring() {
    NumbersOfTheRing numbers = {};
    numbers.shape.height_in_pixels = 16;
    numbers.shape.width_in_pixels = 64;
    numbers.shape.bytes_per_pixel = 1;
    numbers.largest_number_of_readers = 1;
    numbers.number_of_slots = 3;
    return numbers;
  }

  static PlacesInTheFile places_of_a_right_ring() {
    return places_in_the_file_for(numbers_of_a_right_ring(), bytes_of_a_memory_page()).value();
  }

  std::string name_;
  SharedMemoryFile file_;
  MappedMemory header_memory_;
};

TEST(OpeningARing, WorksWhenEveryValueIsRight) {
  const RingMadeByHand ring(0);
  EXPECT_NO_THROW(PictureReader(ring.name()));
}

TEST(OpeningARing, SaysThatThereIsNoSuchName) {
  try {
    const PictureReader reader(name_of_a_ring_for_a_test());
    FAIL() << "없는 이름을 열었다";
  } catch (const std::system_error& error) {
    EXPECT_EQ(error.code().value(), ENOENT);
  }
}

TEST(OpeningARing, RefusesAFileOneByteShorterThanTheRing) {
  const RingMadeByHand ring(1);
  EXPECT_THROW(PictureReader(ring.name()), std::runtime_error);
}

TEST(OpeningARing, RefusesARingThatIsNotFinished) {
  const RingMadeByHand ring(0);
  ring.header().mark.store(0);
  EXPECT_THROW(PictureReader(ring.name()), std::runtime_error);
}

TEST(OpeningARing, RefusesAnotherVersionOfTheLayout) {
  const RingMadeByHand ring(0);
  ring.header().version_of_the_layout = kVersionOfTheLayout + 1;
  EXPECT_THROW(PictureReader(ring.name()), std::runtime_error);
}

TEST(OpeningARing, RefusesAnotherSizeOfAPage) {
  const RingMadeByHand ring(0);
  ring.header().bytes_of_a_page *= 2;
  EXPECT_THROW(PictureReader(ring.name()), std::runtime_error);
}

TEST(OpeningARing, RefusesNumbersThatCannotBe) {
  const RingMadeByHand ring(0);
  ring.header().numbers.number_of_slots = 2;
  EXPECT_THROW(PictureReader(ring.name()), std::runtime_error);
}

TEST(OpeningARing, RefusesAFileShorterThanTheHeader) {
  const std::string name = name_of_a_ring_for_a_test();
  const SharedMemoryFile file = SharedMemoryFile::create(name, sizeof(HeaderOfTheRing) - 1);
  EXPECT_FALSE(is_a_finished_ring(file));
  EXPECT_THROW(PictureReader{name}, std::runtime_error);
  remove_the_name_of_the_shared_memory(name);
}

TEST(OpeningARing, LeavesTheSharedMemoryOfAnotherProgramAlone) {
  const std::string name = name_of_a_ring_for_a_test();
  const SharedMemoryFile file_of_another_program = SharedMemoryFile::create(name, bytes_of_a_memory_page());
  RingPlan plan = {};
  plan.name = name;
  plan.shape.height_in_pixels = 16;
  plan.shape.width_in_pixels = 64;
  plan.shape.bytes_per_pixel = 1;
  plan.largest_number_of_readers = 1;
  plan.number_of_slots = 3;
  EXPECT_THROW(PictureWriter{plan}, std::runtime_error);
  EXPECT_TRUE(file_of_another_program.still_has_the_name(name));
  remove_the_name_of_the_shared_memory(name);
}

}  // namespace
}  // namespace picture_ring
