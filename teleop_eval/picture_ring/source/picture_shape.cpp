#include "picture_ring/picture_shape.hpp"

namespace picture_ring {

namespace {

bool is_between_one_and(std::uint32_t largest, std::uint32_t value) {
  return value >= 1 && value <= largest;
}

}  // namespace

std::optional<std::size_t> number_of_bytes_of(const PictureShape& shape) {
  const bool has_a_usable_height = is_between_one_and(kLargestHeightOrWidthInPixels, shape.height_in_pixels);
  const bool has_a_usable_width = is_between_one_and(kLargestHeightOrWidthInPixels, shape.width_in_pixels);
  const bool has_usable_pixels = is_between_one_and(kLargestNumberOfBytesPerPixel, shape.bytes_per_pixel);
  if (!has_a_usable_height || !has_a_usable_width || !has_usable_pixels) {
    return std::nullopt;
  }
  const std::size_t number_of_pixels = std::size_t{shape.height_in_pixels} * std::size_t{shape.width_in_pixels};
  return number_of_pixels * std::size_t{shape.bytes_per_pixel};
}

}  // namespace picture_ring
