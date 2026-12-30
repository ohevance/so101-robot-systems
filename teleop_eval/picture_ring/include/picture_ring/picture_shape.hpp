#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace picture_ring {

// 장면 한 장의 모양. 화소는 빈틈없이 이어진다(한 줄의 끝에 남는 바이트가 없다).
struct PictureShape {
  std::uint32_t height_in_pixels;
  std::uint32_t width_in_pixels;
  std::uint32_t bytes_per_pixel;
};

inline constexpr std::uint32_t kLargestHeightOrWidthInPixels = 8192;
inline constexpr std::uint32_t kLargestNumberOfBytesPerPixel = 8;

// 장면 한 장의 바이트 수. 셋 가운데 하나라도 0이거나 상한을 넘으면 값이 없다. 상한은 곱하기 전에 본다(규칙 3-3).
std::optional<std::size_t> number_of_bytes_of(const PictureShape& shape);

}  // namespace picture_ring
