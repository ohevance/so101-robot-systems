#pragma once

/* 다른 언어에서 링을 쓰는 C 함수들. Python의 teleop_eval/shared_pictures.py가 이것을 부른다.
 *
 * C++의 예외는 이 경계를 넘지 않는다. 실패하면 PICTURE_RING_FAILED를 돌려주고, 까닭은 picture_ring_last_failure로
 * 읽는다. */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PictureRingWriter PictureRingWriter;
typedef struct PictureRingReader PictureRingReader;

typedef enum PictureRingOutcome {
  PICTURE_RING_FAILED = -1,
  PICTURE_RING_DONE = 0,
  PICTURE_RING_NOTHING = 1, /* 쓸 슬롯이나 새 장면이 지금은 없다 */
  PICTURE_RING_CLOSED = 2   /* 쓰는 쪽이 닫았다 */
} PictureRingOutcome;

typedef struct PictureRingShape {
  uint32_t height_in_pixels;
  uint32_t width_in_pixels;
  uint32_t bytes_per_pixel;
} PictureRingShape;

typedef struct PictureRingPlan {
  const char* name;
  PictureRingShape shape;
  uint32_t largest_number_of_readers;
  uint32_t number_of_slots;
} PictureRingPlan;

typedef struct PictureRingPicture {
  const uint8_t* pixels;
  uint64_t sequence;
  int64_t nanoseconds_of_the_capture;
} PictureRingPicture;

/* 이 스레드에서 마지막으로 실패한 까닭. 다음에 실패할 때까지 읽을 수 있다. */
const char* picture_ring_last_failure(void);

PictureRingOutcome picture_ring_open_a_writer(const PictureRingPlan* plan, PictureRingWriter** writer);
void picture_ring_close_the_writer(PictureRingWriter* writer);
PictureRingOutcome picture_ring_take_a_slot(PictureRingWriter* writer, uint8_t** pixels);
PictureRingOutcome picture_ring_publish(PictureRingWriter* writer,
                                        int64_t nanoseconds_of_the_capture,
                                        uint64_t* sequence);
void picture_ring_put_down_the_slot(PictureRingWriter* writer);

PictureRingOutcome picture_ring_open_a_reader(const char* name, PictureRingReader** reader);
void picture_ring_close_the_reader(PictureRingReader* reader);
PictureRingShape picture_ring_shape_of(const PictureRingReader* reader);
PictureRingOutcome picture_ring_borrow_the_newest_after(PictureRingReader* reader,
                                                        uint64_t last_sequence,
                                                        PictureRingPicture* picture);
PictureRingOutcome picture_ring_borrow_the_next_after(PictureRingReader* reader,
                                                      uint64_t last_sequence,
                                                      PictureRingPicture* picture);
void picture_ring_give_back_the_picture(PictureRingReader* reader);

/* 새 장면이 나오면 DONE, 시간이 다 되면 NOTHING, 쓰는 쪽이 닫았으면 CLOSED. */
PictureRingOutcome picture_ring_wait_for_a_picture_after(PictureRingReader* reader,
                                                         uint64_t last_sequence,
                                                         int64_t longest_wait_in_nanoseconds);

/* 살아 있으면 DONE, 아니면 NOTHING. */
PictureRingOutcome picture_ring_look_for_a_living_writer(const PictureRingReader* reader);

#ifdef __cplusplus
}
#endif
