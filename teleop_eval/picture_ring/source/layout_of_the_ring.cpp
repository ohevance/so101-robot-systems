#include "layout_of_the_ring.hpp"

#include <memory>

namespace picture_ring {

namespace {

bool has_enough_slots(const NumbersOfTheRing& numbers);
std::size_t rounded_up_to_a_multiple_of(std::size_t unit, std::size_t number_of_bytes);

}  // namespace

std::optional<PlacesInTheFile> places_in_the_file_for(const NumbersOfTheRing& numbers, std::size_t bytes_of_a_page) {
  const std::optional<std::size_t> bytes_of_a_picture = number_of_bytes_of(numbers.shape);
  if (!bytes_of_a_picture.has_value() || !has_enough_slots(numbers)) {
    return std::nullopt;
  }
  // 상한을 위에서 보았으므로(장면 한 장 512MiB, 슬롯 64개) 아래의 곱셈은 64비트를 넘지 않는다.
  PlacesInTheFile places = {};
  places.offset_of_the_slots = sizeof(HeaderOfTheRing);
  places.offset_of_the_readers = places.offset_of_the_slots + (numbers.number_of_slots * sizeof(StateOfASlot));
  const std::size_t end_of_the_front_part =
      places.offset_of_the_readers + (numbers.largest_number_of_readers * sizeof(StateOfAReader));
  places.offset_of_the_pixels = rounded_up_to_a_multiple_of(bytes_of_a_page, end_of_the_front_part);
  places.bytes_of_a_picture = bytes_of_a_picture.value();
  places.bytes_from_slot_to_slot = rounded_up_to_a_multiple_of(kBytesOfACacheLine, places.bytes_of_a_picture);
  places.number_of_bytes = places.offset_of_the_pixels + (numbers.number_of_slots * places.bytes_from_slot_to_slot);
  return places;
}

CellsOfTheRing make_the_cells_in(void* memory, const NumbersOfTheRing& numbers, const PlacesInTheFile& places) {
  const CellsOfTheRing cells = find_the_cells_in(memory, numbers, places);
  std::uninitialized_value_construct_n(cells.header, 1);
  std::uninitialized_value_construct_n(&cells.slots.at(0), cells.slots.size());
  std::uninitialized_value_construct_n(&cells.readers.at(0), cells.readers.size());
  for (std::uint32_t i = 0; i < cells.readers.size(); ++i) {
    cells.readers.at(i).slot_in_use.store(kNoSlot, std::memory_order_relaxed);
  }
  return cells;
}

CellsOfTheRing find_the_cells_in(void* memory, const NumbersOfTheRing& numbers, const PlacesInTheFile& places) {
  // 포인터의 형을 바꾸지 않는다는 규칙(3-4)의 예외다. 원자 변수는 바이트로 옮겨 담으면 원자가 아니게 되므로 그 자리에서
  // 써야 한다. 그 대신 여는 쪽이 길이, 표식, 판을 먼저 확인한 메모리만 여기로 넘긴다(opening_a_ring.cpp).
  CellsOfTheRing cells = {};
  cells.header = static_cast<HeaderOfTheRing*>(memory);
  cells.slots = RowOfSlots(static_cast<StateOfASlot*>(address_after(memory, places.offset_of_the_slots)),
                           numbers.number_of_slots);
  cells.readers = RowOfReaders(static_cast<StateOfAReader*>(address_after(memory, places.offset_of_the_readers)),
                               numbers.largest_number_of_readers);
  return cells;
}

void* address_after(void* memory, std::size_t number_of_bytes) {
  // 붙인 메모리의 범위 안이라는 것은 places_in_the_file_for가 셈한 자리만 넘기는 것으로 지킨다.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  return static_cast<std::byte*>(memory) + number_of_bytes;
}

namespace {

bool has_enough_slots(const NumbersOfTheRing& numbers) {
  const bool has_a_place_for_a_reader = numbers.largest_number_of_readers >= 1;
  const bool is_within_the_limit =
      numbers.number_of_slots <= kLargestNumberOfSlots && numbers.largest_number_of_readers <= kLargestNumberOfSlots;
  if (!has_a_place_for_a_reader || !is_within_the_limit) {
    return false;
  }
  return numbers.number_of_slots >= numbers.largest_number_of_readers + kSlotsBesidesTheBorrowedOnes;
}

std::size_t rounded_up_to_a_multiple_of(std::size_t unit, std::size_t number_of_bytes) {
  const std::size_t number_of_units = (number_of_bytes + unit - 1) / unit;
  return number_of_units * unit;
}

}  // namespace

}  // namespace picture_ring
