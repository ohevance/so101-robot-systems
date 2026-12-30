#include "passing_through_the_ring.hpp"

#include <algorithm>
#include <cerrno>
#include <iterator>
#include <system_error>
#include <utility>

#include "clocks_of_this_computer.hpp"

namespace picture_ring {

namespace {

constexpr std::uint32_t kReadersOfTheRing = 1;
constexpr std::uint32_t kSlotsOfTheRing = 4;
constexpr std::chrono::seconds kLongestWaitForAPicture = std::chrono::seconds(10);
constexpr int kTriesToFindTheRing = 500;
constexpr std::chrono::milliseconds kPauseBetweenTries = std::chrono::milliseconds(10);

RingPlan plan_for(const Passage& passage);
std::string name_of_the_ring_when_it_is_there(const std::string& name);

}  // namespace

SenderThatWritesInTheSlot::SenderThatWritesInTheSlot(const Passage& passage) : writer_(plan_for(passage)) {
}

std::uint8_t* SenderThatWritesInTheSlot::place_for_the_next_picture() {
  slot_.reset();
  std::optional<PictureBeingWritten> slot = writer_.take_a_slot_to_write();
  if (!slot.has_value()) {
    return nullptr;
  }
  slot_.emplace(std::move(slot.value()));
  return slot_->pixels();
}

bool SenderThatWritesInTheSlot::hand_over(std::chrono::nanoseconds time_of_the_handover) {
  if (!slot_.has_value()) {
    return false;
  }
  slot_->publish(time_of_the_handover);
  slot_.reset();
  return true;
}

SenderThatCopiesIntoTheSlot::SenderThatCopiesIntoTheSlot(const Passage& passage)
    : writer_(plan_for(passage)), own_pixels_(bytes_of_a_picture_in(passage)) {
}

std::uint8_t* SenderThatCopiesIntoTheSlot::place_for_the_next_picture() {
  return own_pixels_.data();
}

bool SenderThatCopiesIntoTheSlot::hand_over(std::chrono::nanoseconds time_of_the_handover) {
  std::optional<PictureBeingWritten> slot = writer_.take_a_slot_to_write();
  if (!slot.has_value()) {
    return false;
  }
  std::copy(own_pixels_.begin(), own_pixels_.end(), slot->pixels());
  slot->publish(time_of_the_handover);
  return true;
}

ReceiverThatReadsInTheSlot::ReceiverThatReadsInTheSlot(const Passage& passage)
    : reader_(name_of_the_ring_when_it_is_there(passage.name)) {
}

std::optional<ReceivedPicture> ReceiverThatReadsInTheSlot::wait_for_the_next_picture() {
  while (reader_.wait_for_a_picture_after(last_sequence_, kLongestWaitForAPicture) == OutcomeOfWaiting::kNewPicture) {
    std::optional<BorrowedPicture> borrowed = reader_.borrow_the_newest_after(last_sequence_);
    if (borrowed.has_value()) {
      borrowed_.emplace(std::move(borrowed.value()));
      last_sequence_ = borrowed_->sequence();
      ReceivedPicture received = {};
      received.pixels = borrowed_->pixels();
      received.sequence = borrowed_->sequence();
      received.time_of_the_handover = borrowed_->time_of_the_capture();
      return received;
    }
  }
  return std::nullopt;
}

void ReceiverThatReadsInTheSlot::is_done_with_the_picture() {
  borrowed_.reset();
}

ReceiverThatCopiesOutOfTheSlot::ReceiverThatCopiesOutOfTheSlot(const Passage& passage)
    : receiver_(passage), own_pixels_(bytes_of_a_picture_in(passage)) {
}

std::optional<ReceivedPicture> ReceiverThatCopiesOutOfTheSlot::wait_for_the_next_picture() {
  std::optional<ReceivedPicture> received = receiver_.wait_for_the_next_picture();
  if (!received.has_value()) {
    return std::nullopt;
  }
  const auto how_many = static_cast<std::ptrdiff_t>(own_pixels_.size());
  std::copy(received->pixels, std::next(received->pixels, how_many), own_pixels_.begin());
  receiver_.is_done_with_the_picture();
  received->pixels = own_pixels_.data();
  return received;
}

void ReceiverThatCopiesOutOfTheSlot::is_done_with_the_picture() {
}

namespace {

RingPlan plan_for(const Passage& passage) {
  RingPlan plan = {};
  plan.name = "/" + passage.name;
  plan.shape = passage.shape;
  plan.largest_number_of_readers = kReadersOfTheRing;
  plan.number_of_slots = kSlotsOfTheRing;
  return plan;
}

std::string name_of_the_ring_when_it_is_there(const std::string& name) {
  const std::string name_of_the_ring = "/" + name;
  for (int i = 0; i < kTriesToFindTheRing; ++i) {
    try {
      const PictureReader reader(name_of_the_ring);
      return name_of_the_ring;
    } catch (const std::exception&) {
      sleep_for_a_while(kPauseBetweenTries);
    }
  }
  throw std::system_error(ENOENT, std::generic_category(), "보내는 쪽이 링을 만들지 않았다");
}

}  // namespace

}  // namespace picture_ring
