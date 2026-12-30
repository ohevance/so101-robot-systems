#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <vector>

#include "picture_ring/picture_reader.hpp"
#include "picture_ring/picture_writer.hpp"
#include "ways_of_passing.hpp"

namespace picture_ring {

class SenderThatWritesInTheSlot : public SendingSide {
 public:
  explicit SenderThatWritesInTheSlot(const Passage& passage);
  std::uint8_t* place_for_the_next_picture() override;
  bool hand_over(std::chrono::nanoseconds time_of_the_handover) override;

 private:
  PictureWriter writer_;
  std::optional<PictureBeingWritten> slot_;
};

class SenderThatCopiesIntoTheSlot : public SendingSide {
 public:
  explicit SenderThatCopiesIntoTheSlot(const Passage& passage);
  std::uint8_t* place_for_the_next_picture() override;
  bool hand_over(std::chrono::nanoseconds time_of_the_handover) override;

 private:
  PictureWriter writer_;
  std::vector<std::uint8_t> own_pixels_;
};

class ReceiverThatReadsInTheSlot : public ReceivingSide {
 public:
  explicit ReceiverThatReadsInTheSlot(const Passage& passage);
  std::optional<ReceivedPicture> wait_for_the_next_picture() override;
  void is_done_with_the_picture() override;

 private:
  PictureReader reader_;
  std::optional<BorrowedPicture> borrowed_;
  std::uint64_t last_sequence_ = kNoPictureYet;
};

class ReceiverThatCopiesOutOfTheSlot : public ReceivingSide {
 public:
  explicit ReceiverThatCopiesOutOfTheSlot(const Passage& passage);
  std::optional<ReceivedPicture> wait_for_the_next_picture() override;
  void is_done_with_the_picture() override;

 private:
  ReceiverThatReadsInTheSlot receiver_;
  std::vector<std::uint8_t> own_pixels_;
};

}  // namespace picture_ring
