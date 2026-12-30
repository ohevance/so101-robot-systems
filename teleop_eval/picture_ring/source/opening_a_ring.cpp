#include "opening_a_ring.hpp"

#include <atomic>
#include <optional>
#include <stdexcept>

namespace picture_ring {

namespace {

// 머리만 붙인다. 앞부분을 다 붙이려면 그 크기를 알아야 하고, 크기는 머리에 적혀 있다.
MappedMemory map_the_header_of(const SharedMemoryFile& file);
const HeaderOfTheRing& header_in(const MappedMemory& memory);

}  // namespace

PartOfAFile part_between(std::size_t offset_in_bytes, std::size_t end_in_bytes) {
  PartOfAFile part = {};
  part.offset_in_bytes = offset_in_bytes;
  part.number_of_bytes = end_in_bytes - offset_in_bytes;
  return part;
}

bool is_a_finished_ring(const SharedMemoryFile& file) {
  if (file.number_of_bytes() < sizeof(HeaderOfTheRing)) {
    return false;
  }
  const MappedMemory memory = map_the_header_of(file);
  return header_in(memory).mark.load(std::memory_order_acquire) == kMarkOfAFinishedRing;
}

NumbersOfTheRing read_the_numbers_of_the_ring(const SharedMemoryFile& file) {
  if (!is_a_finished_ring(file)) {
    throw std::runtime_error("장면의 링이 아니거나 아직 다 만들어지지 않았다");
  }
  const MappedMemory memory = map_the_header_of(file);
  const HeaderOfTheRing& header = header_in(memory);
  if (header.version_of_the_layout != kVersionOfTheLayout) {
    throw std::runtime_error("링의 판이 다르다. 쓰는 쪽과 읽는 쪽을 같은 코드로 다시 빌드해야 한다");
  }
  if (header.bytes_of_a_page != bytes_of_a_memory_page()) {
    throw std::runtime_error("쓰는 쪽과 메모리 쪽(page)의 크기가 다르다");
  }
  return header.numbers;
}

PlacesInTheFile places_that_fit_in(const SharedMemoryFile& file, const NumbersOfTheRing& numbers) {
  const std::optional<PlacesInTheFile> places = places_in_the_file_for(numbers, bytes_of_a_memory_page());
  if (!places.has_value() || places->number_of_bytes > file.number_of_bytes()) {
    throw std::runtime_error("링의 머리에 적힌 크기가 파일과 맞지 않는다");
  }
  return places.value();
}

namespace {

MappedMemory map_the_header_of(const SharedMemoryFile& file) {
  return MappedMemory(file, part_between(0, sizeof(HeaderOfTheRing)), AccessToTheMemory::kReadOnly);
}

const HeaderOfTheRing& header_in(const MappedMemory& memory) {
  // 규칙 3-4의 예외다. 까닭은 layout_of_the_ring.cpp의 find_the_cells_in에 있다.
  return *static_cast<const HeaderOfTheRing*>(memory.start());
}

}  // namespace

}  // namespace picture_ring
