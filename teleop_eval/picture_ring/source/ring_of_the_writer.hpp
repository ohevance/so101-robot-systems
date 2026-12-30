#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "layout_of_the_ring.hpp"
#include "picture_ring/picture_writer.hpp"
#include "shared_memory.hpp"
#include "side_of_the_writer.hpp"

namespace picture_ring {

// 쓰는 쪽이 가진 공유 메모리와, 그 위에서 도는 쓰는 쪽.
class RingOfTheWriter {
 public:
  explicit RingOfTheWriter(const RingPlan& plan);

  // 닫는다: 기다리는 읽는 쪽을 깨우고 이름을 지운다. 이미 빌린 장면은 읽는 쪽이 돌려줄 때까지 그대로 읽힌다.
  ~RingOfTheWriter();

  RingOfTheWriter(const RingOfTheWriter&) = delete;
  RingOfTheWriter& operator=(const RingOfTheWriter&) = delete;
  RingOfTheWriter(RingOfTheWriter&&) = delete;
  RingOfTheWriter& operator=(RingOfTheWriter&&) = delete;

  std::optional<std::uint32_t> take_a_slot();
  std::uint64_t publish(std::chrono::nanoseconds time_of_the_capture);
  void put_down_the_slot();

  [[nodiscard]] std::uint8_t* pixels_in(std::uint32_t slot) const;
  [[nodiscard]] std::size_t bytes_of_a_picture() const;

 private:
  std::string name_;
  NumbersOfTheRing numbers_;
  PlacesInTheFile places_;
  SharedMemoryFile file_;
  MappedMemory memory_;
  SideOfTheWriter side_;
};

}  // namespace picture_ring
