#include "picture_ring/picture_writer.hpp"

#include <stdexcept>

#include "ring_of_the_writer.hpp"

namespace picture_ring {

PictureBeingWritten::PictureBeingWritten(RingOfTheWriter& ring, std::uint32_t slot)
    : ring_(&ring), slot_(slot), number_of_bytes_(ring.bytes_of_a_picture()) {
}

PictureBeingWritten::~PictureBeingWritten() {
  if (ring_ != nullptr) {
    ring_->put_down_the_slot();
  }
}

PictureBeingWritten::PictureBeingWritten(PictureBeingWritten&& other) noexcept
    : ring_(other.ring_), slot_(other.slot_), number_of_bytes_(other.number_of_bytes_) {
  other.ring_ = nullptr;
}

std::uint8_t* PictureBeingWritten::pixels() const {
  return ring_before_publishing().pixels_in(slot_);
}

std::size_t PictureBeingWritten::number_of_bytes() const {
  return number_of_bytes_;
}

std::uint64_t PictureBeingWritten::publish(std::chrono::nanoseconds time_of_the_capture) {
  const std::uint64_t sequence = ring_before_publishing().publish(time_of_the_capture);
  ring_ = nullptr;
  return sequence;
}

RingOfTheWriter& PictureBeingWritten::ring_before_publishing() const {
  if (ring_ == nullptr) {
    throw std::logic_error("이미 공개했거나 다른 객체로 옮긴 장면이다");
  }
  return *ring_;
}

PictureWriter::PictureWriter(const RingPlan& plan) : ring_(std::make_unique<RingOfTheWriter>(plan)) {
}

PictureWriter::~PictureWriter() = default;

std::optional<PictureBeingWritten> PictureWriter::take_a_slot_to_write() {
  const std::optional<std::uint32_t> slot = ring_->take_a_slot();
  if (!slot.has_value()) {
    return std::nullopt;
  }
  return PictureBeingWritten(*ring_, slot.value());
}

}  // namespace picture_ring
