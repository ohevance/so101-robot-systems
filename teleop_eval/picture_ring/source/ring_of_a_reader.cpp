#include "ring_of_a_reader.hpp"

#include <stdexcept>

#include "opening_a_ring.hpp"

namespace picture_ring {

namespace {

std::uint32_t take_a_place_among_the_readers(const SharedMemoryFile& file, const NumbersOfTheRing& numbers);

}  // namespace

RingOfAReader::RingOfAReader(const std::string& name)
    : file_(SharedMemoryFile::open(name)),
      numbers_(read_the_numbers_of_the_ring(file_)),
      places_(places_that_fit_in(file_, numbers_)),
      front_part_(file_, part_between(0, places_.offset_of_the_pixels), AccessToTheMemory::kReadAndWrite),
      pixels_(file_, part_between(places_.offset_of_the_pixels, places_.number_of_bytes), AccessToTheMemory::kReadOnly),
      side_(find_the_cells_in(front_part_.start(), numbers_, places_),
            take_a_place_among_the_readers(file_, numbers_)) {
}

std::optional<SlotWithAPicture> RingOfAReader::borrow_the_newest_after(std::uint64_t last_sequence) {
  return side_.borrow_the_newest_after(last_sequence);
}

std::optional<SlotWithAPicture> RingOfAReader::borrow_the_next_after(std::uint64_t last_sequence) {
  return side_.borrow_the_next_after(last_sequence);
}

void RingOfAReader::give_back_the_picture() {
  side_.give_back_the_picture();
}

OutcomeOfWaiting RingOfAReader::wait_for_a_picture_after(std::uint64_t last_sequence,
                                                         std::chrono::nanoseconds longest_wait) {
  return side_.wait_for_a_picture_after(last_sequence, longest_wait);
}

bool RingOfAReader::has_a_living_writer() const {
  return file_.is_the_byte_locked_by_another(kByteOfTheWriter);
}

PictureShape RingOfAReader::shape() const {
  return numbers_.shape;
}

std::size_t RingOfAReader::bytes_of_a_picture() const {
  return places_.bytes_of_a_picture;
}

const std::uint8_t* RingOfAReader::pixels_in(std::uint32_t slot) const {
  return static_cast<const std::uint8_t*>(address_after(pixels_.start(), slot * places_.bytes_from_slot_to_slot));
}

std::chrono::nanoseconds RingOfAReader::time_of_the_capture_in(std::uint32_t slot) const {
  return side_.time_of_the_capture_in(slot);
}

namespace {

// 앞의 주인이 갑자기 죽었어도 커널이 잠금을 풀어 놓았으므로 그 자리를 다시 쓸 수 있다.
std::uint32_t take_a_place_among_the_readers(const SharedMemoryFile& file, const NumbersOfTheRing& numbers) {
  for (std::uint32_t i = 0; i < numbers.largest_number_of_readers; ++i) {
    if (file.try_to_lock_the_byte(kByteOfTheFirstReader + i)) {
      return i;
    }
  }
  throw std::runtime_error("읽는 쪽의 자리가 다 찼다");
}

}  // namespace

}  // namespace picture_ring
