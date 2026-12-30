#include <gtest/gtest.h>
#include <sys/statvfs.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "name_of_a_ring_for_a_test.hpp"
#include "picture_ring/picture_reader.hpp"
#include "picture_ring/picture_writer.hpp"

namespace picture_ring {
namespace {

using std::chrono::nanoseconds;

constexpr std::ptrdiff_t kBytesOfAPicture = 1024;

RingPlan plan_named(const std::string& name) {
  RingPlan plan = {};
  plan.name = name;
  plan.shape.height_in_pixels = 16;
  plan.shape.width_in_pixels = 64;
  plan.shape.bytes_per_pixel = 1;
  plan.largest_number_of_readers = 2;
  plan.number_of_slots = 4;
  return plan;
}

void write_a_picture_of(std::uint8_t value, PictureWriter& writer) {
  PictureBeingWritten picture = writer.take_a_slot_to_write().value();
  std::fill_n(picture.pixels(), picture.number_of_bytes(), value);
  picture.publish(nanoseconds(value));
}

bool every_pixel_is(std::uint8_t value, const BorrowedPicture& picture) {
  return std::count(picture.pixels(), std::next(picture.pixels(), kBytesOfAPicture), value) == kBytesOfAPicture;
}

class WriterAndReader : public testing::Test {
 protected:
  WriterAndReader() : name_(name_of_a_ring_for_a_test()), writer_(std::make_unique<PictureWriter>(plan_named(name_))) {
  }

  [[nodiscard]] const std::string& name() const {
    return name_;
  }

  PictureWriter& writer() {
    return *writer_;
  }

  void close_the_writer() {
    writer_.reset();
  }

 private:
  std::string name_;
  std::unique_ptr<PictureWriter> writer_;
};

TEST_F(WriterAndReader, PassAPictureOn) {
  write_a_picture_of(7, writer());
  PictureReader reader(name());
  EXPECT_EQ(reader.shape().height_in_pixels, 16U);
  EXPECT_EQ(reader.shape().width_in_pixels, 64U);
  EXPECT_EQ(reader.shape().bytes_per_pixel, 1U);
  const std::optional<BorrowedPicture> picture = reader.borrow_the_newest_after(kNoPictureYet);
  ASSERT_TRUE(picture.has_value());
  EXPECT_EQ(picture->number_of_bytes(), 1'024U);
  EXPECT_EQ(picture->sequence(), 1U);
  EXPECT_EQ(picture->time_of_the_capture(), nanoseconds(7));
  EXPECT_TRUE(every_pixel_is(7, picture.value()));
}

TEST_F(WriterAndReader, UseTheVerySameMemory) {
  // 복사하지 않는다는 것을 본다. 공개한 뒤에 쓰는 쪽의 주소로 한 바이트를 바꾸면(쓰는 쪽이 해서는 안 되는 일이다), 읽는
  // 쪽이 이미 빌린 장면에서 그 바이트가 바뀌어 보인다.
  PictureBeingWritten being_written = writer().take_a_slot_to_write().value();
  std::uint8_t* const pixels_of_the_writer = being_written.pixels();
  std::fill_n(pixels_of_the_writer, being_written.number_of_bytes(), std::uint8_t{1});
  being_written.publish(nanoseconds(1));
  PictureReader reader(name());
  const std::optional<BorrowedPicture> picture = reader.borrow_the_newest_after(kNoPictureYet);
  EXPECT_NE(picture->pixels(), pixels_of_the_writer);
  EXPECT_EQ(*picture->pixels(), 1);
  *pixels_of_the_writer = 2;
  EXPECT_EQ(*picture->pixels(), 2);
}

TEST_F(WriterAndReader, KeepTheReaderFromWritingIntoAPicture) {
  write_a_picture_of(1, writer());
  PictureReader reader(name());
  const std::optional<BorrowedPicture> picture = reader.borrow_the_newest_after(kNoPictureYet);
  // 형을 속여 써도 운영체제가 막는다(읽기만 하게 붙였다). 죽는 것은 이 시험이 잠시 만든 다른 프로세스다.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  EXPECT_DEATH(*const_cast<std::uint8_t*>(picture->pixels()) = 2, "");
}

TEST_F(WriterAndReader, ServeTwoReadersAtTheSameTime) {
  PictureReader first_reader(name());
  PictureReader second_reader(name());
  write_a_picture_of(1, writer());
  const std::optional<BorrowedPicture> older = first_reader.borrow_the_newest_after(kNoPictureYet);
  write_a_picture_of(2, writer());
  const std::optional<BorrowedPicture> newer = second_reader.borrow_the_newest_after(kNoPictureYet);
  EXPECT_TRUE(every_pixel_is(1, older.value()));
  EXPECT_TRUE(every_pixel_is(2, newer.value()));
}

TEST_F(WriterAndReader, HaveAPlaceForEveryReaderOfThePlanAndNoMore) {
  const PictureReader first_reader(name());
  std::unique_ptr<PictureReader> second_reader = std::make_unique<PictureReader>(name());
  EXPECT_THROW(PictureReader{name()}, std::runtime_error);
  second_reader.reset();
  EXPECT_NO_THROW(PictureReader{name()});
}

TEST_F(WriterAndReader, GiveThePictureBackWhenTheBorrowedOneIsGone) {
  write_a_picture_of(1, writer());
  PictureReader reader(name());
  {
    const std::optional<BorrowedPicture> picture = reader.borrow_the_newest_after(kNoPictureYet);
    EXPECT_THROW(static_cast<void>(reader.borrow_the_newest_after(kNoPictureYet)), std::logic_error);
  }
  EXPECT_TRUE(reader.borrow_the_newest_after(kNoPictureYet).has_value());
}

TEST_F(WriterAndReader, KeepAPictureBorrowedWhenItIsHandedOn) {
  write_a_picture_of(1, writer());
  PictureReader reader(name());
  std::optional<BorrowedPicture> picture = reader.borrow_the_newest_after(kNoPictureYet);
  const BorrowedPicture handed_on = std::move(picture.value());
  picture.reset();
  EXPECT_THROW(static_cast<void>(reader.borrow_the_newest_after(kNoPictureYet)), std::logic_error);
  EXPECT_TRUE(every_pixel_is(1, handed_on));
}

TEST_F(WriterAndReader, ShowNothingOfAPictureThatWasNotPublished) {
  PictureReader reader(name());
  {
    const PictureBeingWritten given_up = writer().take_a_slot_to_write().value();
    EXPECT_THROW(static_cast<void>(writer().take_a_slot_to_write()), std::logic_error);
  }
  EXPECT_FALSE(reader.borrow_the_newest_after(kNoPictureYet).has_value());
  EXPECT_TRUE(writer().take_a_slot_to_write().has_value());
}

TEST_F(WriterAndReader, KeepTheWriterAwayFromAPublishedPicture) {
  PictureBeingWritten picture = writer().take_a_slot_to_write().value();
  EXPECT_EQ(picture.publish(nanoseconds(1)), 1U);
  EXPECT_THROW(static_cast<void>(picture.pixels()), std::logic_error);
  EXPECT_THROW(picture.publish(nanoseconds(2)), std::logic_error);
}

TEST_F(WriterAndReader, KeepTheLastPictureAfterTheWriterHasClosed) {
  write_a_picture_of(3, writer());
  PictureReader reader(name());
  EXPECT_TRUE(reader.has_a_living_writer());
  close_the_writer();
  EXPECT_FALSE(reader.has_a_living_writer());
  EXPECT_EQ(reader.wait_for_a_picture_after(kNoPictureYet, nanoseconds::zero()), OutcomeOfWaiting::kNewPicture);
  EXPECT_TRUE(every_pixel_is(3, reader.borrow_the_newest_after(kNoPictureYet).value()));
  EXPECT_EQ(reader.wait_for_a_picture_after(1, nanoseconds::zero()), OutcomeOfWaiting::kWriterHasClosed);
}

TEST_F(WriterAndReader, AllowOneWriterForAName) {
  EXPECT_THROW(PictureWriter{plan_named(name())}, std::runtime_error);
  close_the_writer();
  EXPECT_NO_THROW(PictureWriter{plan_named(name())});
}

TEST(MakingARing, RefusesANameTheSystemWouldNotTake) {
  EXPECT_THROW(PictureWriter{plan_named("")}, std::invalid_argument);
  EXPECT_THROW(PictureWriter{plan_named("/")}, std::invalid_argument);
  EXPECT_THROW(PictureWriter{plan_named("no_slash")}, std::invalid_argument);
  EXPECT_THROW(PictureWriter{plan_named("/two/slashes")}, std::invalid_argument);
}

TEST(MakingARing, RefusesANameLongerThanTwoHundredLetters) {
  std::string name = name_of_a_ring_for_a_test();
  name.resize(200, 'a');
  EXPECT_NO_THROW(PictureWriter{plan_named(name)});
  EXPECT_THROW(PictureWriter{plan_named(name + "a")}, std::invalid_argument);
}

TEST(MakingARing, RefusesOneSlotTooFew) {
  RingPlan plan = plan_named(name_of_a_ring_for_a_test());
  plan.number_of_slots = 3;
  EXPECT_THROW(PictureWriter{plan}, std::invalid_argument);
}

TEST(MakingARing, SaysSoWhenTheSharedMemoryIsTooSmall) {
  RingPlan plan = plan_named(name_of_a_ring_for_a_test());
  plan.shape.height_in_pixels = 8192;
  plan.shape.width_in_pixels = 8192;
  plan.shape.bytes_per_pixel = 8;
  plan.number_of_slots = 64;
  constexpr std::uint64_t kBytesAskedFor = std::uint64_t{64} * 536'870'912;
  struct statvfs shared_memory = {};
  ASSERT_EQ(statvfs("/dev/shm", &shared_memory), 0);
  const std::uint64_t bytes_of_the_shared_memory = std::uint64_t{shared_memory.f_blocks} * shared_memory.f_frsize;
  const bool has_no_limit = bytes_of_the_shared_memory == 0;
  if (has_no_limit || bytes_of_the_shared_memory >= kBytesAskedFor) {
    GTEST_SKIP() << "이 PC의 /dev/shm이 32GiB보다 크거나 한도가 없어, 모자라는 때를 만들 수 없다";
  }
  try {
    const PictureWriter writer(plan);
    FAIL() << "모자라는데 만들었다";
  } catch (const std::system_error& error) {
    EXPECT_EQ(error.code().value(), ENOSPC);
  }
  EXPECT_THROW(PictureReader{plan.name}, std::system_error);
}

}  // namespace
}  // namespace picture_ring
