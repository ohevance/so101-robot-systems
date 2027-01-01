#include "recorded_on_the_real_motors.hpp"

#include <sstream>

namespace motor_bus::recorded {

namespace {

constexpr int kHexadecimal = 16;

}  // namespace

std::vector<Exchange> questions_to_one_motor() {
  return {
      {"번지 56에서 0바이트", bytes_from("ff ff 01 04 02 38 00 c0"), bytes_from("ff ff 01 02 00 fc")},
      {"표의 마지막 번지 86", bytes_from("ff ff 01 04 02 56 01 a1"), bytes_from("ff ff 01 03 00 01 fa")},
      {"표의 바로 밖 87", bytes_from("ff ff 01 04 02 57 01 a0"), {}},
      {"표의 끝에 걸친 80에서 20바이트",
       bytes_from("ff ff 01 04 02 50 14 94"),
       bytes_from("ff ff 01 09 00 01 14 32 01 41 fe 01 6d")},
      {"표에서 먼 200", bytes_from("ff ff 01 04 02 c8 02 2e"), {}},
      {"표 전체",
       bytes_from("ff ff 01 04 02 00 57 a1"),
       bytes_from("ff ff 01 59 00 03 0a 00 09 03 01 00 00 01 fd 02 f4 0c 46 8c 28 e8 03 0c 2c 2f 10 20 00 10 00 01 01 "
                  "36 01 01 d7 09 00 14 c8 50 0a c8 c8 00 00 00 00 00 00 00 00 e8 03 00 00 00 00 00 01 bf 07 00 00 00 "
                  "00 7c 1e 00 00 00 bf 07 00 00 00 00 00 00 00 00 00 ff ff 01 14 32 01 41 fe 01 87")},
      {"마지막 번지 255", bytes_from("ff ff 01 04 02 ff 01 f8"), {}},
  };
}

Exchange question_about_every_position() {
  return {"여섯 대의 위치",
          bytes_from("ff ff fe 0a 82 38 02 01 02 03 04 05 06 26"),
          bytes_from("ff ff 01 04 00 bf 07 34 ff ff 02 04 00 50 02 a7 ff ff 03 04 00 e1 0b 0c ff ff 04 04 00 c3 0a 2a "
                     "ff ff 05 04 00 dc 07 13 ff ff 06 04 00 04 08 e9")};
}

std::vector<int> positions_of_the_six_motors() {
  return {1983, 592, 3041, 2755, 2012, 2052};
}

std::vector<std::uint8_t> bytes_from(const std::string& hexadecimal_text) {
  std::vector<std::uint8_t> bytes;
  std::istringstream words(hexadecimal_text);
  std::string word;
  while (words >> word) {
    bytes.push_back(static_cast<std::uint8_t>(std::stoi(word, nullptr, kHexadecimal)));
  }
  return bytes;
}

}  // namespace motor_bus::recorded
