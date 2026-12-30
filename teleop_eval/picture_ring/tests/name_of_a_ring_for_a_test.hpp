#pragma once

#include <string>

namespace picture_ring {

// 부를 때마다 다른 이름. 테스트끼리, 함께 도는 다른 테스트 프로그램과도 겹치지 않는다(규칙 6-3).
std::string name_of_a_ring_for_a_test();

}  // namespace picture_ring
