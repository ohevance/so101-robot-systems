#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "ways_of_passing.hpp"

namespace picture_ring {

// 열린 소켓 하나. 없어질 때 닫는다.
class OpenSocket {
 public:
  explicit OpenSocket(int descriptor);
  ~OpenSocket();
  OpenSocket(OpenSocket&& other) noexcept;
  OpenSocket(const OpenSocket&) = delete;
  OpenSocket& operator=(const OpenSocket&) = delete;
  OpenSocket& operator=(OpenSocket&&) = delete;

  [[nodiscard]] int descriptor() const;

  void send_all(const void* bytes, std::size_t how_many) const;

  // 다 받으면 참. 보내는 쪽이 닫았으면 거짓.
  [[nodiscard]] bool receive_all(void* bytes, std::size_t how_many) const;

 private:
  int descriptor_;
};

class SenderThroughASocket : public SendingSide {
 public:
  explicit SenderThroughASocket(const Passage& passage);
  std::uint8_t* place_for_the_next_picture() override;
  bool hand_over(std::chrono::nanoseconds time_of_the_handover) override;

 private:
  OpenSocket socket_;
  std::vector<std::uint8_t> own_pixels_;
  std::uint64_t sequence_ = 0;
};

class ReceiverThroughASocket : public ReceivingSide {
 public:
  explicit ReceiverThroughASocket(const Passage& passage);
  std::optional<ReceivedPicture> wait_for_the_next_picture() override;
  void is_done_with_the_picture() override;

 private:
  OpenSocket socket_;
  std::vector<std::uint8_t> own_pixels_;
};

}  // namespace picture_ring
