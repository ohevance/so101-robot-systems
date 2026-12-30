#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <iterator>
#include <optional>
#include <string>

#include "name_of_a_ring_for_a_test.hpp"
#include "picture_ring/picture_reader.hpp"
#include "picture_ring/picture_writer.hpp"

// 프로세스가 갑자기 죽는 때. 프로세스를 하나 더 만들어, 장면을 빌린 채로 또는 링을 연 채로 SIGKILL로 죽인다.
// SIGKILL을 받은 프로세스는 아무것도 치우지 못한다(소멸자도 돌지 않는다).
namespace picture_ring {
namespace {

using std::chrono::milliseconds;
using std::chrono::nanoseconds;

constexpr std::ptrdiff_t kBytesOfAPicture = 1024;

RingPlan plan_for_one_reader(const std::string& name) {
  RingPlan plan = {};
  plan.name = name;
  plan.shape.height_in_pixels = 16;
  plan.shape.width_in_pixels = 64;
  plan.shape.bytes_per_pixel = 1;
  plan.largest_number_of_readers = 1;
  plan.number_of_slots = 3;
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

// 다른 프로세스에서 하는 일 하나. 준비가 되면 알리고, 죽을 때까지 그대로 있는다.
class ProcessThatWillBeKilled {
 public:
  template <typename Work>
  explicit ProcessThatWillBeKilled(Work work) {
    if (pipe(ends_of_the_pipe_.data()) != 0) {
      throw std::runtime_error("파이프를 만들지 못했다");
    }
    process_ = fork();
    if (process_ == 0) {
      work([this]() {
        tell_that_it_is_ready();
      });
      _exit(1);  // 여기까지 오면 죽기 전에 일이 끝난 것이라 잘못이다.
    }
    wait_until_it_is_ready();
  }

  ~ProcessThatWillBeKilled() {
    close(ends_of_the_pipe_.at(0));
    close(ends_of_the_pipe_.at(1));
  }

  ProcessThatWillBeKilled(const ProcessThatWillBeKilled&) = delete;
  ProcessThatWillBeKilled& operator=(const ProcessThatWillBeKilled&) = delete;
  ProcessThatWillBeKilled(ProcessThatWillBeKilled&&) = delete;
  ProcessThatWillBeKilled& operator=(ProcessThatWillBeKilled&&) = delete;

  // 죽이고, 정말 SIGKILL로 죽었는지 돌려준다.
  [[nodiscard]] bool kill_it() const {
    kill(process_, SIGKILL);
    int status = 0;
    waitpid(process_, &status, 0);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL;
  }

 private:
  void tell_that_it_is_ready() const {
    const char letter = 'r';
    if (write(ends_of_the_pipe_.at(1), &letter, 1) != 1) {
      _exit(1);
    }
    while (true) {
      pause();
    }
  }

  void wait_until_it_is_ready() const {
    char letter = 0;
    if (read(ends_of_the_pipe_.at(0), &letter, 1) != 1) {
      throw std::runtime_error("다른 프로세스가 준비를 알리지 않았다");
    }
  }

  std::array<int, 2> ends_of_the_pipe_ = {};
  pid_t process_ = 0;
};

TEST(AReaderThatDies, LeavesItsPlaceAndItsPictureToTheNextReader) {
  const std::string name = name_of_a_ring_for_a_test();
  PictureWriter writer(plan_for_one_reader(name));
  write_a_picture_of(1, writer);
  const ProcessThatWillBeKilled dying_reader([&name](const auto& tell_that_it_is_ready) {
    PictureReader reader(name);
    const std::optional<BorrowedPicture> borrowed = reader.borrow_the_newest_after(kNoPictureYet);
    tell_that_it_is_ready();
  });
  EXPECT_THROW(PictureReader{name}, std::runtime_error);
  ASSERT_TRUE(dying_reader.kill_it());

  // 죽은 쪽이 빌린 슬롯 하나는 묶여 있지만, 쓰는 쪽은 남은 둘로 이어 간다.
  for (int i = 0; i < 100; ++i) {
    write_a_picture_of(2, writer);
  }
  PictureReader next_reader(name);
  EXPECT_TRUE(every_pixel_is(2, next_reader.borrow_the_newest_after(kNoPictureYet).value()));
}

TEST(AWriterThatDies, IsNoticedAndReplaced) {
  const std::string name = name_of_a_ring_for_a_test();
  const ProcessThatWillBeKilled dying_writer([&name](const auto& tell_that_it_is_ready) {
    PictureWriter writer(plan_for_one_reader(name));
    write_a_picture_of(1, writer);
    tell_that_it_is_ready();
  });
  PictureReader reader(name);
  EXPECT_TRUE(reader.has_a_living_writer());
  ASSERT_TRUE(dying_writer.kill_it());

  // 닫는다는 말을 남기지 못했으므로 기다리면 시간이 다 된다. 살아 있는지는 잠금으로 안다. 남은 장면은 온전히 읽힌다.
  EXPECT_FALSE(reader.has_a_living_writer());
  EXPECT_EQ(reader.wait_for_a_picture_after(1, milliseconds(1)), OutcomeOfWaiting::kTimeIsUp);
  EXPECT_TRUE(every_pixel_is(1, reader.borrow_the_newest_after(kNoPictureYet).value()));

  // 같은 이름으로 새로 시작한다. 새 링이므로 읽는 쪽도 다시 연다.
  PictureWriter next_writer(plan_for_one_reader(name));
  write_a_picture_of(9, next_writer);
  PictureReader reader_of_the_new_ring(name);
  EXPECT_TRUE(every_pixel_is(9, reader_of_the_new_ring.borrow_the_newest_after(kNoPictureYet).value()));
}

}  // namespace
}  // namespace picture_ring
