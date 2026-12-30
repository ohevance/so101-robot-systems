#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "layout_of_the_ring.hpp"

namespace picture_ring {

// 공유 메모리 대신 보통 메모리에 놓은 링. 빌리고 거두는 규칙을 프로세스 없이 시험한다.
//
// TSan은 가상 주소로 메모리를 구별한다. 공유 메모리를 두 번 붙이면 주소가 달라, 쓰는 쪽과 읽는 쪽이 같은 화소를 함께
// 써도 모른다. 그래서 여러 스레드의 시험은 이 링으로 한다. 두 쪽이 같은 주소를 쓴다.
class RingInOrdinaryMemory {
 public:
  explicit RingInOrdinaryMemory(const NumbersOfTheRing& numbers);

  [[nodiscard]] const CellsOfTheRing& cells() const;
  [[nodiscard]] std::uint8_t* pixels_in(std::uint32_t slot);
  [[nodiscard]] std::size_t bytes_of_a_picture() const;

 private:
  struct alignas(kBytesOfACacheLine) CacheLine {
    std::array<std::byte, kBytesOfACacheLine> bytes;
  };

  PlacesInTheFile places_;
  std::vector<CacheLine> memory_;
  CellsOfTheRing cells_;
  std::size_t bytes_of_a_picture_;
};

struct Readers {
  std::uint32_t how_many;
};

struct Slots {
  std::uint32_t how_many;
};

// 한 장이 1,024바이트인 링. 읽는 쪽의 자리와 슬롯의 수만 다르게 하는 시험에 쓴다.
NumbersOfTheRing ring_of_small_pictures(Readers readers, Slots slots);

}  // namespace picture_ring
