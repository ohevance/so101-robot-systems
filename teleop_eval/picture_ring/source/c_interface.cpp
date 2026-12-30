#include "picture_ring/c_interface.h"

#include <chrono>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "picture_ring/picture_reader.hpp"
#include "picture_ring/picture_writer.hpp"

struct PictureRingWriter {
  explicit PictureRingWriter(const picture_ring::RingPlan& plan) : writer(plan) {
  }

  picture_ring::PictureWriter writer;
  std::optional<picture_ring::PictureBeingWritten> slot;
};

struct PictureRingReader {
  explicit PictureRingReader(const std::string& name) : reader(name) {
  }

  picture_ring::PictureReader reader;
  std::optional<picture_ring::BorrowedPicture> borrowed;
};

namespace {

std::string& last_failure();
PictureRingOutcome remember_the_failure(const std::exception& failure);
picture_ring::RingPlan plan_from(const PictureRingPlan& plan);
PictureRingOutcome hand_out(std::optional<picture_ring::BorrowedPicture> borrowed,
                            PictureRingReader& reader,
                            PictureRingPicture& picture);

}  // namespace

const char* picture_ring_last_failure(void) {
  return last_failure().c_str();
}

PictureRingOutcome picture_ring_open_a_writer(const PictureRingPlan* plan, PictureRingWriter** writer) {
  try {
    *writer = std::make_unique<PictureRingWriter>(plan_from(*plan)).release();
    return PICTURE_RING_DONE;
  } catch (const std::exception& failure) {
    return remember_the_failure(failure);
  }
}

void picture_ring_close_the_writer(PictureRingWriter* writer) {
  // C에는 소멸자가 없어 부르는 쪽이 닫는다. 여기서 소유권을 되찾아 없앤다.
  const std::unique_ptr<PictureRingWriter> closing(writer);
}

PictureRingOutcome picture_ring_take_a_slot(PictureRingWriter* writer, uint8_t** pixels) {
  try {
    std::optional<picture_ring::PictureBeingWritten> slot = writer->writer.take_a_slot_to_write();
    if (!slot.has_value()) {
      return PICTURE_RING_NOTHING;
    }
    writer->slot.emplace(std::move(slot.value()));
    *pixels = writer->slot->pixels();
    return PICTURE_RING_DONE;
  } catch (const std::exception& failure) {
    return remember_the_failure(failure);
  }
}

PictureRingOutcome picture_ring_publish(PictureRingWriter* writer,
                                        int64_t nanoseconds_of_the_capture,
                                        uint64_t* sequence) {
  try {
    if (!writer->slot.has_value()) {
      return PICTURE_RING_NOTHING;
    }
    *sequence = writer->slot->publish(std::chrono::nanoseconds(nanoseconds_of_the_capture));
    writer->slot.reset();
    return PICTURE_RING_DONE;
  } catch (const std::exception& failure) {
    return remember_the_failure(failure);
  }
}

void picture_ring_put_down_the_slot(PictureRingWriter* writer) {
  writer->slot.reset();
}

PictureRingOutcome picture_ring_open_a_reader(const char* name, PictureRingReader** reader) {
  try {
    *reader = std::make_unique<PictureRingReader>(name).release();
    return PICTURE_RING_DONE;
  } catch (const std::exception& failure) {
    return remember_the_failure(failure);
  }
}

void picture_ring_close_the_reader(PictureRingReader* reader) {
  const std::unique_ptr<PictureRingReader> closing(reader);
}

PictureRingShape picture_ring_shape_of(const PictureRingReader* reader) {
  const picture_ring::PictureShape shape = reader->reader.shape();
  PictureRingShape shape_in_c = {};
  shape_in_c.height_in_pixels = shape.height_in_pixels;
  shape_in_c.width_in_pixels = shape.width_in_pixels;
  shape_in_c.bytes_per_pixel = shape.bytes_per_pixel;
  return shape_in_c;
}

PictureRingOutcome picture_ring_borrow_the_newest_after(PictureRingReader* reader,
                                                        uint64_t last_sequence,
                                                        PictureRingPicture* picture) {
  try {
    return hand_out(reader->reader.borrow_the_newest_after(last_sequence), *reader, *picture);
  } catch (const std::exception& failure) {
    return remember_the_failure(failure);
  }
}

PictureRingOutcome picture_ring_borrow_the_next_after(PictureRingReader* reader,
                                                      uint64_t last_sequence,
                                                      PictureRingPicture* picture) {
  try {
    return hand_out(reader->reader.borrow_the_next_after(last_sequence), *reader, *picture);
  } catch (const std::exception& failure) {
    return remember_the_failure(failure);
  }
}

void picture_ring_give_back_the_picture(PictureRingReader* reader) {
  reader->borrowed.reset();
}

PictureRingOutcome picture_ring_wait_for_a_picture_after(PictureRingReader* reader,
                                                         uint64_t last_sequence,
                                                         int64_t longest_wait_in_nanoseconds) {
  try {
    const picture_ring::OutcomeOfWaiting outcome =
        reader->reader.wait_for_a_picture_after(last_sequence, std::chrono::nanoseconds(longest_wait_in_nanoseconds));
    if (outcome == picture_ring::OutcomeOfWaiting::kNewPicture) {
      return PICTURE_RING_DONE;
    }
    if (outcome == picture_ring::OutcomeOfWaiting::kWriterHasClosed) {
      return PICTURE_RING_CLOSED;
    }
    return PICTURE_RING_NOTHING;
  } catch (const std::exception& failure) {
    return remember_the_failure(failure);
  }
}

PictureRingOutcome picture_ring_look_for_a_living_writer(const PictureRingReader* reader) {
  try {
    if (reader->reader.has_a_living_writer()) {
      return PICTURE_RING_DONE;
    }
    return PICTURE_RING_NOTHING;
  } catch (const std::exception& failure) {
    return remember_the_failure(failure);
  }
}

namespace {

std::string& last_failure() {
  thread_local std::string reason;
  return reason;
}

PictureRingOutcome remember_the_failure(const std::exception& failure) {
  last_failure() = failure.what();
  return PICTURE_RING_FAILED;
}

picture_ring::RingPlan plan_from(const PictureRingPlan& plan) {
  picture_ring::RingPlan plan_in_cpp = {};
  plan_in_cpp.name = plan.name;
  plan_in_cpp.shape.height_in_pixels = plan.shape.height_in_pixels;
  plan_in_cpp.shape.width_in_pixels = plan.shape.width_in_pixels;
  plan_in_cpp.shape.bytes_per_pixel = plan.shape.bytes_per_pixel;
  plan_in_cpp.largest_number_of_readers = plan.largest_number_of_readers;
  plan_in_cpp.number_of_slots = plan.number_of_slots;
  return plan_in_cpp;
}

PictureRingOutcome hand_out(std::optional<picture_ring::BorrowedPicture> borrowed,
                            PictureRingReader& reader,
                            PictureRingPicture& picture) {
  if (!borrowed.has_value()) {
    return PICTURE_RING_NOTHING;
  }
  reader.borrowed.emplace(std::move(borrowed.value()));
  picture.pixels = reader.borrowed->pixels();
  picture.sequence = reader.borrowed->sequence();
  picture.nanoseconds_of_the_capture = reader.borrowed->time_of_the_capture().count();
  return PICTURE_RING_DONE;
}

}  // namespace
