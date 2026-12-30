#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "picture_ring/picture_shape.hpp"

// 카메라 장면을 한 프로세스에서 다른 프로세스로 넘기는 세 가지 방법. 같은 순서로 부르고 같은 시계로 잰다.
namespace picture_ring {

enum class WayOfPassing : std::uint8_t {
  // 링의 슬롯에 바로 쓰고, 읽는 쪽도 그 자리에서 읽는다. 복사가 없다.
  kBorrowing,
  // 자기 메모리에 쓴 것을 슬롯에 복사하고, 읽는 쪽도 자기 메모리로 복사해 읽는다. 복사가 두 번이다.
  kCopyingThroughTheRing,
  // 유닉스 소켓으로 보낸다. 커널이 받아 두었다가 넘겨준다. 복사가 두 번이고 시스템 콜을 거친다.
  kSendingThroughASocket,
};

// 'borrowing', 'copying', 'socket'. 모르는 이름이면 값이 없다.
std::optional<WayOfPassing> way_with_the_name(const std::string& name);

struct Passage {
  WayOfPassing way;
  std::string name;
  PictureShape shape;
};

std::size_t bytes_of_a_picture_in(const Passage& passage);

struct ReceivedPicture {
  const std::uint8_t* pixels;
  std::uint64_t sequence;
  std::chrono::nanoseconds time_of_the_handover;
};

class SendingSide {
 public:
  SendingSide() = default;
  virtual ~SendingSide() = default;
  SendingSide(const SendingSide&) = delete;
  SendingSide& operator=(const SendingSide&) = delete;
  SendingSide(SendingSide&&) = delete;
  SendingSide& operator=(SendingSide&&) = delete;

  // 다음 장면의 화소를 쓸 곳. 카메라의 드라이버나 렌더러가 여기에 쓴다고 본다. 쓸 곳이 없으면 nullptr이고 그 장면은
  // 버린다.
  virtual std::uint8_t* place_for_the_next_picture() = 0;

  // 다 쓴 장면을 넘긴다. 돌아온 때에는 다음 장면을 쓸 수 있다. 넘길 자리가 없어 버렸으면 거짓이다.
  virtual bool hand_over(std::chrono::nanoseconds time_of_the_handover) = 0;
};

class ReceivingSide {
 public:
  ReceivingSide() = default;
  virtual ~ReceivingSide() = default;
  ReceivingSide(const ReceivingSide&) = delete;
  ReceivingSide& operator=(const ReceivingSide&) = delete;
  ReceivingSide(ReceivingSide&&) = delete;
  ReceivingSide& operator=(ReceivingSide&&) = delete;

  // 다음 장면을 기다린다. 돌아온 때에는 화소를 모두 읽을 수 있다. 보내는 쪽이 끝냈으면 값이 없다.
  virtual std::optional<ReceivedPicture> wait_for_the_next_picture() = 0;

  // 받은 장면을 다 읽었다고 알린다.
  virtual void is_done_with_the_picture() = 0;
};

// 보내는 쪽은 받는 쪽보다 먼저 연다. 소켓은 받는 쪽이 이어질 때까지 기다린다.
std::unique_ptr<SendingSide> open_the_sending_side(const Passage& passage);

// 보내는 쪽이 아직 없으면 생길 때까지 잠깐 기다린다. 끝내 없으면 예외를 던진다.
std::unique_ptr<ReceivingSide> open_the_receiving_side(const Passage& passage);

}  // namespace picture_ring
