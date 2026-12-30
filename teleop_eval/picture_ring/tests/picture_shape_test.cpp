#include "picture_ring/picture_shape.hpp"

#include <gtest/gtest.h>

namespace picture_ring {
namespace {

// 카메라 한 대의 보통 장면(640 x 480, RGB). 시험마다 여기서 한 가지만 바꾼다.
PictureShape usual_shape() {
  PictureShape shape = {};
  shape.height_in_pixels = 480;
  shape.width_in_pixels = 640;
  shape.bytes_per_pixel = 3;
  return shape;
}

PictureShape largest_shape() {
  PictureShape shape = {};
  shape.height_in_pixels = 8192;
  shape.width_in_pixels = 8192;
  shape.bytes_per_pixel = 8;
  return shape;
}

TEST(NumberOfBytesOfAPicture, IsTheHeightTimesTheWidthTimesTheBytesOfAPixel) {
  EXPECT_EQ(number_of_bytes_of(usual_shape()), 921'600U);
}

TEST(NumberOfBytesOfAPicture, IsMissingWithoutHeight) {
  PictureShape shape = usual_shape();
  shape.height_in_pixels = 0;
  EXPECT_EQ(number_of_bytes_of(shape), std::nullopt);
}

TEST(NumberOfBytesOfAPicture, IsMissingWithoutWidth) {
  PictureShape shape = usual_shape();
  shape.width_in_pixels = 0;
  EXPECT_EQ(number_of_bytes_of(shape), std::nullopt);
}

TEST(NumberOfBytesOfAPicture, IsMissingWithoutPixels) {
  PictureShape shape = usual_shape();
  shape.bytes_per_pixel = 0;
  EXPECT_EQ(number_of_bytes_of(shape), std::nullopt);
}

TEST(NumberOfBytesOfAPicture, IsThereUpToTheLargestShape) {
  EXPECT_EQ(number_of_bytes_of(largest_shape()), 536'870'912U);
}

TEST(NumberOfBytesOfAPicture, IsMissingOneAboveTheLargestHeight) {
  PictureShape shape = largest_shape();
  shape.height_in_pixels = 8193;
  EXPECT_EQ(number_of_bytes_of(shape), std::nullopt);
}

TEST(NumberOfBytesOfAPicture, IsMissingOneAboveTheLargestWidth) {
  PictureShape shape = largest_shape();
  shape.width_in_pixels = 8193;
  EXPECT_EQ(number_of_bytes_of(shape), std::nullopt);
}

TEST(NumberOfBytesOfAPicture, IsMissingOneAboveTheLargestPixel) {
  PictureShape shape = largest_shape();
  shape.bytes_per_pixel = 9;
  EXPECT_EQ(number_of_bytes_of(shape), std::nullopt);
}

}  // namespace
}  // namespace picture_ring
