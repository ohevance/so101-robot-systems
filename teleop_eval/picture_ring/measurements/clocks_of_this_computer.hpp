#pragma once

#include <chrono>

namespace picture_ring {

// 지연을 재는 시계. 시각을 맞추는 일(NTP)이나 가상 머신이 빠르기를 고치지 않는 CLOCK_MONOTONIC_RAW다. 한 컴퓨터의 두
// 프로세스에서 읽은 값을 서로 뺄 수 있다. WSL에서는 보통의 단조 시계가 이 시계보다 4% 빨리 간 적이 있어 따로 쓴다.
std::chrono::nanoseconds time_now();

// 보통의 단조 시계(CLOCK_MONOTONIC). 위의 시계와 얼마나 다르게 가는지 견주려고 함께 읽는다.
std::chrono::nanoseconds time_now_by_the_ordinary_clock();

// 이 프로세스가 지금까지 쓴 CPU의 시간. 기다리며 잠든 시간은 들어가지 않는다.
std::chrono::nanoseconds processor_time_used_by_this_process();

// 정한 만큼 잠든다. 잠은 보통의 단조 시계로 잰다(CLOCK_MONOTONIC_RAW로는 잠들 수 없다).
void sleep_for_a_while(std::chrono::nanoseconds length);

}  // namespace picture_ring
