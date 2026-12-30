#include "ring_of_the_writer.hpp"

#include <atomic>
#include <cerrno>
#include <stdexcept>
#include <system_error>

#include "opening_a_ring.hpp"

namespace picture_ring {

namespace {

constexpr std::size_t kLongestName = 200;

NumbersOfTheRing numbers_from(const RingPlan& plan);
PlacesInTheFile places_or_refuse(const NumbersOfTheRing& numbers);
SharedMemoryFile create_the_file(const std::string& name, std::size_t number_of_bytes);
CellsOfTheRing make_a_finished_ring_in(void* memory, const NumbersOfTheRing& numbers, const PlacesInTheFile& places);

void refuse_a_wrong_name(const std::string& name);
void remove_a_ring_left_behind(const std::string& name);
std::optional<SharedMemoryFile> open_what_already_has(const std::string& name);

}  // namespace

RingOfTheWriter::RingOfTheWriter(const RingPlan& plan)
    : name_(plan.name),
      numbers_(numbers_from(plan)),
      places_(places_or_refuse(numbers_)),
      file_(create_the_file(name_, places_.number_of_bytes)),
      memory_(file_, part_between(0, places_.number_of_bytes), AccessToTheMemory::kReadAndWrite),
      side_(make_a_finished_ring_in(memory_.start(), numbers_, places_)) {
}

RingOfTheWriter::~RingOfTheWriter() {
  side_.close();
  try {
    remove_the_name_of_the_shared_memory(name_);
  } catch (const std::system_error&) {
    // 소멸자는 예외를 내보내지 않는다. 이름이 남아도 다음에 만드는 쪽이 주인이 없는 것을 보고 지운다.
    return;
  }
}

std::optional<std::uint32_t> RingOfTheWriter::take_a_slot() {
  return side_.take_a_slot();
}

std::uint64_t RingOfTheWriter::publish(std::chrono::nanoseconds time_of_the_capture) {
  return side_.publish(time_of_the_capture);
}

void RingOfTheWriter::put_down_the_slot() {
  side_.put_down_the_slot();
}

std::uint8_t* RingOfTheWriter::pixels_in(std::uint32_t slot) const {
  const std::size_t offset = places_.offset_of_the_pixels + (slot * places_.bytes_from_slot_to_slot);
  return static_cast<std::uint8_t*>(address_after(memory_.start(), offset));
}

std::size_t RingOfTheWriter::bytes_of_a_picture() const {
  return places_.bytes_of_a_picture;
}

namespace {

NumbersOfTheRing numbers_from(const RingPlan& plan) {
  NumbersOfTheRing numbers = {};
  numbers.shape = plan.shape;
  numbers.number_of_slots = plan.number_of_slots;
  numbers.largest_number_of_readers = plan.largest_number_of_readers;
  return numbers;
}

PlacesInTheFile places_or_refuse(const NumbersOfTheRing& numbers) {
  const std::optional<PlacesInTheFile> places = places_in_the_file_for(numbers, bytes_of_a_memory_page());
  if (!places.has_value()) {
    throw std::invalid_argument(
        "링의 크기가 틀렸다. 장면의 높이와 너비는 1에서 8192, 화소의 바이트는 1에서 8, 슬롯은 읽는 쪽의 자리보다 2 "
        "이상 많고 "
        "64까지다");
  }
  return places.value();
}

SharedMemoryFile create_the_file(const std::string& name, std::size_t number_of_bytes) {
  refuse_a_wrong_name(name);
  remove_a_ring_left_behind(name);
  SharedMemoryFile file = SharedMemoryFile::create(name, number_of_bytes);
  if (!file.try_to_lock_the_byte(kByteOfTheWriter)) {
    throw std::runtime_error("새로 만든 링의 잠금을 다른 쪽이 가졌다: " + name);
  }
  return file;
}

CellsOfTheRing make_a_finished_ring_in(void* memory, const NumbersOfTheRing& numbers, const PlacesInTheFile& places) {
  const CellsOfTheRing cells = make_the_cells_in(memory, numbers, places);
  cells.header->version_of_the_layout = kVersionOfTheLayout;
  cells.header->bytes_of_a_page = static_cast<std::uint32_t>(bytes_of_a_memory_page());
  cells.header->numbers = numbers;
  // 위의 값들을 모두 쓴 뒤에 적는다. 여는 쪽은 이 표식을 본 뒤에만 나머지를 읽는다.
  cells.header->mark.store(kMarkOfAFinishedRing, std::memory_order_release);
  return cells;
}

void refuse_a_wrong_name(const std::string& name) {
  const bool starts_with_a_slash = name.size() > 1 && name.front() == '/';
  const bool has_another_slash = name.find('/', 1) != std::string::npos;
  if (!starts_with_a_slash || has_another_slash || name.size() > kLongestName) {
    throw std::invalid_argument("링의 이름은 '/'로 시작하고 그 뒤에 '/'가 없어야 한다: " + name);
  }
}

// 쓰는 쪽이 닫지 못하고 죽으면 링이 남는다. 링이 맞고 주인이 없을 때만 이름을 지운다. 아니면 std::runtime_error를
// 던진다.
void remove_a_ring_left_behind(const std::string& name) {
  const std::optional<SharedMemoryFile> file = open_what_already_has(name);
  if (!file.has_value()) {
    return;
  }
  if (!is_a_finished_ring(file.value())) {
    throw std::runtime_error("장면의 링이 아닌 공유 메모리가 이미 그 이름을 쓴다: " + name);
  }
  if (!file->try_to_lock_the_byte(kByteOfTheWriter)) {
    throw std::runtime_error("같은 이름의 링에 쓰는 쪽이 이미 있다: " + name);
  }
  // 잠금을 얻는 사이에 다른 쪽이 이름을 지우고 새 링을 만들었을 수 있다. 그 새 링의 이름은 지우지 않는다.
  if (file->still_has_the_name(name)) {
    remove_the_name_of_the_shared_memory(name);
  }
}

std::optional<SharedMemoryFile> open_what_already_has(const std::string& name) {
  try {
    return SharedMemoryFile::open(name);
  } catch (const std::system_error& error) {
    if (error.code().value() == ENOENT) {
      return std::nullopt;
    }
    throw;
  }
}

}  // namespace

}  // namespace picture_ring
