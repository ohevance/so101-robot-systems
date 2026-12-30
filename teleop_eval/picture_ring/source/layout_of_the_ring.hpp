#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "picture_ring/picture_shape.hpp"

// 공유 메모리 안의 링의 모양. 서로 다른 프로세스가 이 구조로 같은 메모리를 읽고 쓴다.
//
//   앞부분  HeaderOfTheRing 하나, StateOfASlot이 슬롯마다 하나, StateOfAReader가 읽는 쪽의 자리마다 하나
//   화소    메모리 쪽(page)의 경계에서 시작한다. 슬롯마다 장면 한 장
//
// 앞부분에는 읽는 쪽도 쓴다(자기가 빌린 슬롯을 적는다). 화소는 읽는 쪽의 주소에 읽기만 하게 붙인다. 그래서 둘을 떼어
// 놓았다.
namespace picture_ring {

// 잠금 없는 구조가 지켜야 할 조건(규칙 4-6)
//
// 1. 쓰는 쪽은 하나다. 파일의 첫 바이트의 잠금으로 지킨다.
// 2. 읽는 쪽의 자리 하나는 주인이 하나이고, 한 번에 슬롯 하나만 빌린다. 자리마다 바이트 하나의 잠금으로 지킨다.
// 3. 슬롯은 읽는 쪽의 자리보다 2 이상 많다. 빌려 간 슬롯은 많아야 자리의 수만큼이고 가장 새 장면은 하나이므로, 쓰는
// 쪽이
//    쓸 슬롯이 언제나 하나는 있다. 읽는 쪽이 빌린 채 죽어도 그 자리가 차지하는 슬롯은 하나뿐이다.
// 4. 빌리기와 거두기는 서로의 표시를 보고 물러난다. 아래의 네 동작은 모두 seq_cst라 하나의 차례로 늘어선다.
//      읽는 쪽  (가) 자기 자리에 슬롯의 번호를 적는다   (나) 그 슬롯의 순번이 그대로인지 다시 본다
//      쓰는 쪽  (다) 슬롯의 순번을 지운다               (라) 그 슬롯을 적어 둔 자리가 있는지 본다
//    (가)가 (라)보다 앞이면 쓰는 쪽이 보고 순번을 되돌려 놓고 물러난다. (라)가 (가)보다 앞이면 (다)도 (나)보다 앞이라
//    읽는 쪽이 지워진 순번을 보고 물러난다. 어느 쪽이든 둘이 같은 슬롯을 함께 쓰는 일이 없다.
// 5. 읽는 쪽은 다 읽은 뒤에 자기 자리를 release로 비우고, 쓰는 쪽은 그것을 (라)에서 본 뒤에 쓴다. 읽기가 모두 끝난 뒤에
//    쓰기가 시작된다.
// 6. 쓰는 쪽은 화소와 시각을 모두 쓴 뒤에 순번을 적는다. 그 순번을 (나)에서 본 읽는 쪽은 장면을 온전히 본다.

inline constexpr std::size_t kBytesOfACacheLine = 64;
inline constexpr std::uint32_t kLargestNumberOfSlots = 64;
inline constexpr std::uint32_t kSlotsBesidesTheBorrowedOnes = 2;

inline constexpr std::uint64_t kMarkOfAFinishedRing = 0x474E'4952'5443'4950;  // 메모리에 놓인 차례로 "PICTRING"
inline constexpr std::uint32_t kVersionOfTheLayout = 1;

inline constexpr std::uint64_t kSequenceOfAnEmptySlot = 0;
inline constexpr std::uint64_t kSequenceOfTheFirstPicture = 1;
inline constexpr std::uint32_t kNoSlot = 0xFFFF'FFFF;
inline constexpr std::uint32_t kRingIsClosed = 1;

struct NumbersOfTheRing {
  PictureShape shape;
  std::uint32_t number_of_slots;
  std::uint32_t largest_number_of_readers;
};

// 바이트로 센 자리들. 파일의 처음부터 잰다.
struct PlacesInTheFile {
  std::size_t offset_of_the_slots;
  std::size_t offset_of_the_readers;
  std::size_t offset_of_the_pixels;
  std::size_t bytes_of_a_picture;
  std::size_t bytes_from_slot_to_slot;
  std::size_t number_of_bytes;
};

// 자리를 셈한다. 모양이 틀리거나, 슬롯이 읽는 쪽의 자리보다 2 이상 많지 않거나, 상한을 넘으면 값이 없다.
std::optional<PlacesInTheFile> places_in_the_file_for(const NumbersOfTheRing& numbers, std::size_t bytes_of_a_page);

// 줄마다 빈 곳을 두는 까닭: 쓰는 쪽과 읽는 쪽이 자주 쓰는 값이 같은 캐시 줄에 있으면, 서로 다른 값을 쓰면서도 그 줄을
// 빼앗고 빼앗긴다. 빈 곳을 줄이라는 지적은 이 목적과 반대라서 끈다.
// NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding)
struct alignas(kBytesOfACacheLine) HeaderOfTheRing {
  // 링을 다 만든 뒤에 마지막으로 적는다. 이 값이 보이면 아래 세 값이 모두 정해진 것이고, 그 뒤로는 바뀌지 않는다.
  std::atomic<std::uint64_t> mark;
  std::uint32_t version_of_the_layout;
  std::uint32_t bytes_of_a_page;
  NumbersOfTheRing numbers;

  alignas(kBytesOfACacheLine) std::atomic<std::uint64_t> sequence_of_the_newest_picture;
  // 장면을 공개하거나 링을 닫을 때마다 하나씩 는다. 기다리는 쪽이 이 값 위에서 잠든다.
  std::atomic<std::uint32_t> number_of_changes;
  std::atomic<std::uint32_t> is_closed;
};

struct alignas(kBytesOfACacheLine) StateOfASlot {
  std::atomic<std::uint64_t> sequence;
  std::int64_t nanoseconds_of_the_capture;
};

struct alignas(kBytesOfACacheLine) StateOfAReader {
  std::atomic<std::uint32_t> slot_in_use;
};

// 숨은 잠금이 있는 원자 변수는 프로세스 사이에서 쓸 수 없다. 그 잠금은 프로세스마다 따로 있기 때문이다.
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
static_assert(std::atomic<std::uint32_t>::is_always_lock_free);

// 나란히 놓인 같은 형의 칸들을 가리킨다(갖지는 않는다). C++17에는 std::span이 없어 쓰는 만큼만 만들었다.
template <typename Cell>
class RowOfCells {
 public:
  RowOfCells() = default;

  RowOfCells(Cell* first_cell, std::uint32_t number_of_cells)
      : first_cell_(first_cell), number_of_cells_(number_of_cells) {
  }

  [[nodiscard]] std::uint32_t size() const {
    return number_of_cells_;
  }

  [[nodiscard]] Cell& at(std::uint32_t index) const {
    if (index >= number_of_cells_) {
      throw std::out_of_range("링의 칸의 번호가 범위를 벗어났다");
    }
    // 범위를 위에서 보았다. 주소를 셈하는 곳은 여기와 address_after 두 곳뿐이다.
    return first_cell_[index];  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  }

 private:
  Cell* first_cell_ = nullptr;
  std::uint32_t number_of_cells_ = 0;
};

using RowOfSlots = RowOfCells<StateOfASlot>;
using RowOfReaders = RowOfCells<StateOfAReader>;

// 앞부분의 칸들. 공유 메모리에 있든 보통 메모리에 있든 똑같이 쓴다. 테스트는 보통 메모리에 놓고 돌린다.
struct CellsOfTheRing {
  HeaderOfTheRing* header = nullptr;
  RowOfSlots slots;
  RowOfReaders readers;
};

// 빈 메모리(0으로 찬 것)에 앞부분을 만든다. 만드는 일은 쓰는 쪽이 한 번만 한다.
CellsOfTheRing make_the_cells_in(void* memory, const NumbersOfTheRing& numbers, const PlacesInTheFile& places);

// 이미 만들어진 앞부분을 가리킨다.
CellsOfTheRing find_the_cells_in(void* memory, const NumbersOfTheRing& numbers, const PlacesInTheFile& places);

// 붙인 메모리의 처음에서 number_of_bytes만큼 뒤의 주소.
void* address_after(void* memory, std::size_t number_of_bytes);

}  // namespace picture_ring
