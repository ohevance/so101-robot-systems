#include "picture_ring/picture_reader.hpp"

#include "ring_of_a_reader.hpp"

namespace picture_ring {

namespace {

std::optional<BorrowedPicture> hand_over(RingOfAReader& ring, const std::optional<SlotWithAPicture>& borrowed);

}  // namespace

BorrowedPicture::BorrowedPicture(RingOfAReader& ring, const SlotWithAPicture& borrowed)
    : ring_(&ring), slot_(borrowed.slot), sequence_(borrowed.sequence) {
}

BorrowedPicture::~BorrowedPicture() {
  if (ring_ != nullptr) {
    ring_->give_back_the_picture();
  }
}

BorrowedPicture::BorrowedPicture(BorrowedPicture&& other) noexcept
    : ring_(other.ring_), slot_(other.slot_), sequence_(other.sequence_) {
  other.ring_ = nullptr;
}

const std::uint8_t* BorrowedPicture::pixels() const {
  return ring_->pixels_in(slot_);
}

std::size_t BorrowedPicture::number_of_bytes() const {
  return ring_->bytes_of_a_picture();
}

std::uint64_t BorrowedPicture::sequence() const {
  return sequence_;
}

std::chrono::nanoseconds BorrowedPicture::time_of_the_capture() const {
  return ring_->time_of_the_capture_in(slot_);
}

PictureReader::PictureReader(const std::string& name_of_the_ring)
    : ring_(std::make_unique<RingOfAReader>(name_of_the_ring)) {
}

PictureReader::~PictureReader() = default;

PictureShape PictureReader::shape() const {
  return ring_->shape();
}

std::optional<BorrowedPicture> PictureReader::borrow_the_newest_after(std::uint64_t last_sequence) {
  return hand_over(*ring_, ring_->borrow_the_newest_after(last_sequence));
}

std::optional<BorrowedPicture> PictureReader::borrow_the_next_after(std::uint64_t last_sequence) {
  return hand_over(*ring_, ring_->borrow_the_next_after(last_sequence));
}

OutcomeOfWaiting PictureReader::wait_for_a_picture_after(std::uint64_t last_sequence,
                                                         std::chrono::nanoseconds longest_wait) {
  return ring_->wait_for_a_picture_after(last_sequence, longest_wait);
}

bool PictureReader::has_a_living_writer() const {
  return ring_->has_a_living_writer();
}

namespace {

std::optional<BorrowedPicture> hand_over(RingOfAReader& ring, const std::optional<SlotWithAPicture>& borrowed) {
  if (!borrowed.has_value()) {
    return std::nullopt;
  }
  return BorrowedPicture(ring, borrowed.value());
}

}  // namespace

}  // namespace picture_ring
