#include "ways_of_passing.hpp"

#include <stdexcept>

#include "passing_through_a_socket.hpp"
#include "passing_through_the_ring.hpp"

namespace picture_ring {

std::optional<WayOfPassing> way_with_the_name(const std::string& name) {
  if (name == "borrowing") {
    return WayOfPassing::kBorrowing;
  }
  if (name == "copying") {
    return WayOfPassing::kCopyingThroughTheRing;
  }
  if (name == "socket") {
    return WayOfPassing::kSendingThroughASocket;
  }
  return std::nullopt;
}

std::size_t bytes_of_a_picture_in(const Passage& passage) {
  const std::optional<std::size_t> number_of_bytes = number_of_bytes_of(passage.shape);
  if (!number_of_bytes.has_value()) {
    throw std::invalid_argument("장면의 모양이 틀렸다");
  }
  return number_of_bytes.value();
}

std::unique_ptr<SendingSide> open_the_sending_side(const Passage& passage) {
  if (passage.way == WayOfPassing::kBorrowing) {
    return std::make_unique<SenderThatWritesInTheSlot>(passage);
  }
  if (passage.way == WayOfPassing::kCopyingThroughTheRing) {
    return std::make_unique<SenderThatCopiesIntoTheSlot>(passage);
  }
  return std::make_unique<SenderThroughASocket>(passage);
}

std::unique_ptr<ReceivingSide> open_the_receiving_side(const Passage& passage) {
  if (passage.way == WayOfPassing::kBorrowing) {
    return std::make_unique<ReceiverThatReadsInTheSlot>(passage);
  }
  if (passage.way == WayOfPassing::kCopyingThroughTheRing) {
    return std::make_unique<ReceiverThatCopiesOutOfTheSlot>(passage);
  }
  return std::make_unique<ReceiverThroughASocket>(passage);
}

}  // namespace picture_ring
