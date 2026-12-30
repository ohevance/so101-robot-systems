#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>

#include "ring_in_ordinary_memory.hpp"
#include "side_of_a_reader.hpp"
#include "side_of_the_writer.hpp"

namespace picture_ring {
namespace {

using std::chrono::milliseconds;
using std::chrono::nanoseconds;
using std::chrono::seconds;

// 깨워지지 않으면 테스트가 이만큼 늦게 실패한다. 깨워지는 때의 결과와는 상관없다.
constexpr seconds kLongerThanAnyTest = seconds(20);

class WaitingForAPicture : public testing::Test {
 protected:
  WaitingForAPicture()
      : ring_(ring_of_small_pictures(Readers{1}, Slots{3})), writer_(ring_.cells()), reader_(ring_.cells(), 0) {
  }

  void publish_a_picture() {
    writer_.take_a_slot();
    writer_.publish(nanoseconds(1));
  }

  SideOfTheWriter& writer() {
    return writer_;
  }

  SideOfAReader& reader() {
    return reader_;
  }

 private:
  RingInOrdinaryMemory ring_;
  SideOfTheWriter writer_;
  SideOfAReader reader_;
};

TEST_F(WaitingForAPicture, EndsAtOnceWhenThePictureIsThere) {
  publish_a_picture();
  EXPECT_EQ(reader().wait_for_a_picture_after(0, nanoseconds::zero()), OutcomeOfWaiting::kNewPicture);
}

TEST_F(WaitingForAPicture, EndsWhenTheTimeIsUp) {
  publish_a_picture();
  EXPECT_EQ(reader().wait_for_a_picture_after(1, nanoseconds::zero()), OutcomeOfWaiting::kTimeIsUp);
  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  EXPECT_EQ(reader().wait_for_a_picture_after(1, milliseconds(20)), OutcomeOfWaiting::kTimeIsUp);
  EXPECT_GE(std::chrono::steady_clock::now() - start, milliseconds(20));
}

TEST_F(WaitingForAPicture, EndsWhenAnotherThreadPublishes) {
  std::thread writing_thread([this]() {
    publish_a_picture();
  });
  EXPECT_EQ(reader().wait_for_a_picture_after(0, kLongerThanAnyTest), OutcomeOfWaiting::kNewPicture);
  writing_thread.join();
}

TEST_F(WaitingForAPicture, EndsWhenAnotherThreadCloses) {
  std::thread writing_thread([this]() {
    writer().close();
  });
  EXPECT_EQ(reader().wait_for_a_picture_after(0, kLongerThanAnyTest), OutcomeOfWaiting::kWriterHasClosed);
  writing_thread.join();
}

TEST_F(WaitingForAPicture, NeverSleepsThroughAPicture) {
  // 읽는 쪽이 잠들려는 바로 그때 장면이 나오는 일을 많이 만든다. 쓰는 쪽은 앞의 장면이 읽힌 것을 보자마자 다음을
  // 공개하고, 읽는 쪽은 그때그때 다른 만큼 늦게 기다리기 시작한다. 깨우는 소리를 놓치면 시간이 다 될 때까지 자다가
  // 그제야 장면을 본다. 결과는 같으므로 걸린 시간으로 안다.
  constexpr std::uint64_t kNumberOfPictures = 100'000;
  constexpr std::uint64_t kLongestDelayInLoads = 1'000;
  constexpr seconds kLongestWait = seconds(5);
  constexpr seconds kWaitOfOneWhoSleptThrough = seconds(4);
  std::atomic<std::uint64_t> last_picture_read = 0;
  std::atomic<bool> reader_slept_through = false;
  std::thread writing_thread([this, &last_picture_read, &reader_slept_through]() {
    for (std::uint64_t sequence = 1; sequence <= kNumberOfPictures; ++sequence) {
      while (last_picture_read.load() != sequence - 1) {
        if (reader_slept_through.load()) {
          return;
        }
      }
      publish_a_picture();
    }
  });
  for (std::uint64_t sequence = 1; sequence <= kNumberOfPictures && !reader_slept_through.load(); ++sequence) {
    for (std::uint64_t i = 0; i < sequence % kLongestDelayInLoads; ++i) {
      last_picture_read.load();
    }
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    reader().wait_for_a_picture_after(sequence - 1, kLongestWait);
    if (std::chrono::steady_clock::now() - start >= kWaitOfOneWhoSleptThrough) {
      reader_slept_through.store(true);
    }
    last_picture_read.store(sequence);
  }
  writing_thread.join();
  EXPECT_FALSE(reader_slept_through.load());
}

TEST_F(WaitingForAPicture, TellsOfTheLastPictureBeforeItTellsThatTheWriterHasClosed) {
  publish_a_picture();
  writer().close();
  EXPECT_EQ(reader().wait_for_a_picture_after(0, kLongerThanAnyTest), OutcomeOfWaiting::kNewPicture);
  EXPECT_EQ(reader().wait_for_a_picture_after(1, kLongerThanAnyTest), OutcomeOfWaiting::kWriterHasClosed);
}

}  // namespace
}  // namespace picture_ring
