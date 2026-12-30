#pragma once

#include <cstddef>
#include <cstdint>

#include "layout_of_the_ring.hpp"
#include "shared_memory.hpp"

// 이미 있는 공유 메모리가 장면의 링인지 확인하는 일. 다른 프로그램이 만든 것일 수 있으므로, 머리에 적힌 값을 쓰기 전에
// 하나씩 본다(규칙 1-3, 3-4). 맞지 않으면 std::runtime_error를 던진다.
namespace picture_ring {

// 잠금을 거는 바이트의 번호. 0은 쓰는 쪽이고, 읽는 쪽의 자리 i는 i + 1이다.
inline constexpr std::uint32_t kByteOfTheWriter = 0;
inline constexpr std::uint32_t kByteOfTheFirstReader = 1;

PartOfAFile part_between(std::size_t offset_in_bytes, std::size_t end_in_bytes);

// 다 만들어진 장면의 링인가. 다른 프로그램의 공유 메모리와 만들다 만 링은 아니다.
bool is_a_finished_ring(const SharedMemoryFile& file);

// 머리에 적힌 수들. 표식과 판과 메모리 쪽의 크기를 먼저 본다.
NumbersOfTheRing read_the_numbers_of_the_ring(const SharedMemoryFile& file);

// 그 수들로 셈한 자리. 수들이 틀렸거나 파일보다 크면 거절한다.
PlacesInTheFile places_that_fit_in(const SharedMemoryFile& file, const NumbersOfTheRing& numbers);

}  // namespace picture_ring
