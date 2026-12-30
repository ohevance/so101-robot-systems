#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "picture_ring/picture_shape.hpp"

namespace picture_ring {

class RingOfTheWriter;

// 만들 링의 크기. 공유 메모리의 이름은 '/'로 시작하고 그 뒤에는 '/'가 없다(예: "/camera_top").
struct RingPlan {
  std::string name;
  PictureShape shape;
  std::uint32_t largest_number_of_readers;
  std::uint32_t number_of_slots;
};

// 쓰는 쪽이 거둔 슬롯 하나. 화소를 공유 메모리에 바로 쓴 뒤 publish를 부르면 읽는 쪽에 보인다.
// 공개하지 않고 없애면 그 슬롯은 빈 채로 남고, 읽는 쪽은 아무것도 보지 못한다.
class PictureBeingWritten {
 public:
  PictureBeingWritten(RingOfTheWriter& ring, std::uint32_t slot);
  ~PictureBeingWritten();

  PictureBeingWritten(PictureBeingWritten&& other) noexcept;
  PictureBeingWritten(const PictureBeingWritten&) = delete;
  PictureBeingWritten& operator=(const PictureBeingWritten&) = delete;
  PictureBeingWritten& operator=(PictureBeingWritten&&) = delete;

  // 공개한 뒤에 부르면 std::logic_error를 던진다. 공개한 장면은 읽는 쪽의 것이다.
  [[nodiscard]] std::uint8_t* pixels() const;
  [[nodiscard]] std::size_t number_of_bytes() const;

  // 장면을 공개하고 그 순번을 돌려준다. 한 번만 부를 수 있다. 두 번째에는 std::logic_error를 던진다.
  std::uint64_t publish(std::chrono::nanoseconds time_of_the_capture);

 private:
  [[nodiscard]] RingOfTheWriter& ring_before_publishing() const;

  // 공개했거나 다른 객체로 옮겼으면 nullptr이다.
  RingOfTheWriter* ring_;
  std::uint32_t slot_;
  std::size_t number_of_bytes_;
};

// 링을 만들고 장면을 쓰는 쪽. 링 하나에 하나만 있다.
//
// 만들지 못하면 예외를 던진다: 크기가 틀리면 std::invalid_argument, 같은 이름의 링에 쓰는 쪽이 이미 있으면
// std::runtime_error, 운영체제가 거절하면 std::system_error.
class PictureWriter {
 public:
  explicit PictureWriter(const RingPlan& plan);
  ~PictureWriter();

  PictureWriter(const PictureWriter&) = delete;
  PictureWriter& operator=(const PictureWriter&) = delete;
  PictureWriter(PictureWriter&&) = delete;
  PictureWriter& operator=(PictureWriter&&) = delete;

  // 다음에 쓸 슬롯. 읽는 쪽이 빌려 간 슬롯과 가장 새 장면이 든 슬롯은 건너뛴다. 기다리지 않는다.
  // 읽는 쪽들과 계속 겹쳐 정한 횟수 안에 거두지 못하면 값이 없다. 그때는 이번 장면을 버린다.
  // 앞서 거둔 슬롯을 공개하거나 없애지 않고 다시 부르면 std::logic_error를 던진다.
  std::optional<PictureBeingWritten> take_a_slot_to_write();

 private:
  std::unique_ptr<RingOfTheWriter> ring_;
};

}  // namespace picture_ring
