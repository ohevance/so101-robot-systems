#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

namespace picture_ring {

// 공유 메모리의 셈 하나를 두고 프로세스끼리 깨우고 기다린다(리눅스의 futex).
// 돌며 보는 것(폴링)과 달리 기다리는 동안 CPU를 쓰지 않는다.

void wake_everyone_who_waits_on(std::atomic<std::uint32_t>& counter);

// 셈이 value_seen인 동안 잠든다. 셈이 바뀌어 깨워지거나, 시간이 다 되거나, 신호를 받으면 돌아온다. 잠들려는 순간에
// 이미 바뀌어 있으면 곧바로 돌아온다. 왜 돌아왔는지는 알려 주지 않으므로 부른 쪽이 조건을 다시 본다(규칙 4-5).
void sleep_while_it_stays(std::atomic<std::uint32_t>& counter,
                          std::uint32_t value_seen,
                          std::chrono::nanoseconds longest_sleep);

}  // namespace picture_ring
