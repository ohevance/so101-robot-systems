#pragma once

#include <string>

namespace motor_bus {

// 케이블 없이 이어진 직렬 포트 한 쌍. 드라이버는 path_of_the_link를 실제 포트처럼 연다. 이쪽은 반대쪽 끝을 잡는다.
//
// 드라이버가 포트를 닫았다 다시 열어도 이어져 있게, 드라이버 쪽 끝도 하나 열어 둔다. 이 객체가 없어지면 두 끝이 모두
// 닫히고 링크가 지워진다. 그때 드라이버에게는 USB 케이블이 빠진 것처럼 보인다.
class PseudoTerminal {
 public:
  // 만들지 못하면 std::system_error를 던진다. 그 이름의 링크가 이미 있으면 새것으로 바꾼다.
  explicit PseudoTerminal(const std::string& path_of_the_link);
  ~PseudoTerminal();

  PseudoTerminal(const PseudoTerminal&) = delete;
  PseudoTerminal& operator=(const PseudoTerminal&) = delete;
  PseudoTerminal(PseudoTerminal&&) = delete;
  PseudoTerminal& operator=(PseudoTerminal&&) = delete;

  // 모터 쪽 끝. 읽으면 드라이버가 보낸 것이 나오고, 쓰면 드라이버가 받는다.
  [[nodiscard]] int descriptor_of_the_motors() const;

 private:
  std::string path_of_the_link_;
  int descriptor_of_the_motors_;
  int descriptor_of_the_driver_;
};

}  // namespace motor_bus
