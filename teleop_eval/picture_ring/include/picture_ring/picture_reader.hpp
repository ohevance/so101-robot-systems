#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "picture_ring/picture_shape.hpp"

namespace picture_ring {

class RingOfAReader;
struct SlotWithAPicture;

// 순번은 1부터 시작한다. 아직 한 장도 받지 않았으면 이 값을 준다.
inline constexpr std::uint64_t kNoPictureYet = 0;

// 빌린 장면 한 장. 이 객체가 있는 동안 쓰는 쪽은 그 슬롯을 건드리지 않는다. 없어질 때 슬롯을 돌려준다.
// 화소는 공유 메모리에 있는 그대로다(복사하지 않는다). 읽기만 할 수 있다.
class BorrowedPicture {
 public:
  BorrowedPicture(RingOfAReader& ring, const SlotWithAPicture& borrowed);
  ~BorrowedPicture();

  BorrowedPicture(BorrowedPicture&& other) noexcept;
  BorrowedPicture(const BorrowedPicture&) = delete;
  BorrowedPicture& operator=(const BorrowedPicture&) = delete;
  BorrowedPicture& operator=(BorrowedPicture&&) = delete;

  [[nodiscard]] const std::uint8_t* pixels() const;
  [[nodiscard]] std::size_t number_of_bytes() const;
  [[nodiscard]] std::uint64_t sequence() const;
  [[nodiscard]] std::chrono::nanoseconds time_of_the_capture() const;

 private:
  // 다른 객체로 옮겼으면 nullptr이다.
  RingOfAReader* ring_;
  std::uint32_t slot_;
  std::uint64_t sequence_;
};

enum class OutcomeOfWaiting : std::uint8_t {
  kNewPicture,
  kTimeIsUp,
  kWriterHasClosed,
};

// 링을 열어 장면을 읽는 쪽. 한 번에 한 장만 빌린다. 스레드 하나에 하나씩 만든다.
//
// 열지 못하면 예외를 던진다: 그 이름의 링이 없거나 운영체제가 거절하면 std::system_error, 링이 아니거나 판이
// 다르거나 읽는 쪽의 자리가 다 찼으면 std::runtime_error.
class PictureReader {
 public:
  explicit PictureReader(const std::string& name_of_the_ring);
  ~PictureReader();

  PictureReader(const PictureReader&) = delete;
  PictureReader& operator=(const PictureReader&) = delete;
  PictureReader(PictureReader&&) = delete;
  PictureReader& operator=(PictureReader&&) = delete;

  [[nodiscard]] PictureShape shape() const;

  // 가장 새 장면을 빌린다. 사이의 장면은 건너뛴다(제어와 추론에 쓴다). last_sequence보다 새것이 없으면 값이 없다.
  // 쓰는 쪽과 계속 겹쳐 정한 횟수 안에 빌리지 못해도 값이 없다. 다음 주기에 다시 부르면 된다.
  // 빌린 장면을 돌려주지 않고 다시 부르면 std::logic_error를 던진다.
  std::optional<BorrowedPicture> borrow_the_newest_after(std::uint64_t last_sequence);

  // last_sequence의 바로 다음 장면을 빌린다. 이미 덮였으면 남은 것 가운데 가장 오래된 것이다(기록에 쓴다).
  // 순번의 차이로 잃은 장면의 수를 알 수 있다.
  std::optional<BorrowedPicture> borrow_the_next_after(std::uint64_t last_sequence);

  // last_sequence보다 새 장면이 나오거나, 쓰는 쪽이 닫거나, 시간이 다 될 때까지 잠들어 기다린다.
  OutcomeOfWaiting wait_for_a_picture_after(std::uint64_t last_sequence, std::chrono::nanoseconds longest_wait);

  // 쓰는 쪽의 프로세스가 살아 있는가. 닫지 못하고 죽은 때에도 거짓이다.
  [[nodiscard]] bool has_a_living_writer() const;

 private:
  std::unique_ptr<RingOfAReader> ring_;
};

}  // namespace picture_ring
