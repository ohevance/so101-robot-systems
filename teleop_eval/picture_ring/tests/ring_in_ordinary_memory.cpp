#include "ring_in_ordinary_memory.hpp"

namespace picture_ring {

namespace {

constexpr std::size_t kBytesOfAPage = 4096;

}  // namespace

RingInOrdinaryMemory::RingInOrdinaryMemory(const NumbersOfTheRing& numbers)
    : places_(places_in_the_file_for(numbers, kBytesOfAPage).value()),
      memory_(places_.number_of_bytes / kBytesOfACacheLine),
      cells_(make_the_cells_in(memory_.data(), numbers, places_)),
      bytes_of_a_picture_(number_of_bytes_of(numbers.shape).value()) {
}

const CellsOfTheRing& RingInOrdinaryMemory::cells() const {
  return cells_;
}

std::uint8_t* RingInOrdinaryMemory::pixels_in(std::uint32_t slot) {
  const std::size_t offset = places_.offset_of_the_pixels + (slot * places_.bytes_from_slot_to_slot);
  return static_cast<std::uint8_t*>(address_after(memory_.data(), offset));
}

std::size_t RingInOrdinaryMemory::bytes_of_a_picture() const {
  return bytes_of_a_picture_;
}

NumbersOfTheRing ring_of_small_pictures(Readers readers, Slots slots) {
  NumbersOfTheRing numbers = {};
  numbers.shape.height_in_pixels = 16;
  numbers.shape.width_in_pixels = 64;
  numbers.shape.bytes_per_pixel = 1;
  numbers.largest_number_of_readers = readers.how_many;
  numbers.number_of_slots = slots.how_many;
  return numbers;
}

}  // namespace picture_ring
