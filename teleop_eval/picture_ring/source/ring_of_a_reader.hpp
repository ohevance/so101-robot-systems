#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "borrowing_a_slot.hpp"
#include "layout_of_the_ring.hpp"
#include "picture_ring/picture_reader.hpp"
#include "shared_memory.hpp"
#include "side_of_a_reader.hpp"

namespace picture_ring {

// 읽는 쪽이 연 공유 메모리와, 그 위에서 도는 읽는 쪽. 자리의 잠금은 file_이 닫힐 때 풀린다.
class RingOfAReader {
 public:
  explicit RingOfAReader(const std::string& name);
  ~RingOfAReader() = default;

  RingOfAReader(const RingOfAReader&) = delete;
  RingOfAReader& operator=(const RingOfAReader&) = delete;
  RingOfAReader(RingOfAReader&&) = delete;
  RingOfAReader& operator=(RingOfAReader&&) = delete;

  std::optional<SlotWithAPicture> borrow_the_newest_after(std::uint64_t last_sequence);
  std::optional<SlotWithAPicture> borrow_the_next_after(std::uint64_t last_sequence);
  void give_back_the_picture();

  OutcomeOfWaiting wait_for_a_picture_after(std::uint64_t last_sequence, std::chrono::nanoseconds longest_wait);
  [[nodiscard]] bool has_a_living_writer() const;

  [[nodiscard]] PictureShape shape() const;
  [[nodiscard]] std::size_t bytes_of_a_picture() const;
  [[nodiscard]] const std::uint8_t* pixels_in(std::uint32_t slot) const;
  [[nodiscard]] std::chrono::nanoseconds time_of_the_capture_in(std::uint32_t slot) const;

 private:
  SharedMemoryFile file_;
  NumbersOfTheRing numbers_;
  PlacesInTheFile places_;
  MappedMemory front_part_;
  MappedMemory pixels_;
  SideOfAReader side_;
};

}  // namespace picture_ring
