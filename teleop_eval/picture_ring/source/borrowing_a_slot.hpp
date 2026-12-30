#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "layout_of_the_ring.hpp"

// 슬롯을 고르고, 빌리고, 거두는 일(layout_of_the_ring.hpp의 조건 4와 5).
namespace picture_ring {

// 빌리기와 거두기는 상대와 겹치면 물러났다가 다시 한다. 제어 주기 안에서 부르는 함수이므로 끝없이 되풀이하지
// 않는다(규칙 5-4).
inline constexpr std::uint32_t kLargestNumberOfTries = 100;

struct SlotWithAPicture {
  std::uint32_t slot;
  std::uint64_t sequence;
};

// 한 번 훑어본 슬롯들의 순번. 빈 슬롯은 kSequenceOfAnEmptySlot이다.
struct SequencesOfTheSlots {
  std::array<std::uint64_t, kLargestNumberOfSlots> sequences;
  std::uint32_t number_of_slots;
};

SequencesOfTheSlots look_at_the_sequences_of(const RowOfSlots& slots);

// last_sequence보다 새 장면 가운데 가장 새것. 없으면 값이 없다. 같은 순번과 앞선 순번은 고르지 않는다(규칙 4-3).
std::optional<SlotWithAPicture> choose_the_newest_after(const SequencesOfTheSlots& seen, std::uint64_t last_sequence);

// last_sequence보다 새 장면 가운데 가장 오래된 것, 곧 바로 다음 장면. 없으면 값이 없다.
std::optional<SlotWithAPicture> choose_the_next_after(const SequencesOfTheSlots& seen, std::uint64_t last_sequence);

// 읽는 쪽: 고른 장면을 빌린다. 고른 뒤에 쓰는 쪽이 거두어 갔으면 아무것도 빌리지 않고 거짓을 돌려준다.
bool try_to_borrow(const SlotWithAPicture& chosen, StateOfAReader& reader, const RowOfSlots& slots);

// 읽는 쪽: 빌린 것을 돌려준다. 이 뒤로는 그 화소를 읽지 않는다.
void give_back_what_it_borrowed(StateOfAReader& reader);

// 쓰는 쪽: 슬롯을 거둔다. 빌려 간 쪽이 있으면 그대로 두고 거짓을 돌려준다. 참이면 그 슬롯은 비었고 아무도 읽지 않는다.
bool try_to_take_away(std::uint32_t slot, const RowOfSlots& slots, const RowOfReaders& readers);

// 위의 두 함수가 밟는 걸음들(조건 4의 (가), (나), (다), (라)). 걸음마다 다른 쪽이 끼어들 수 있다. 끼어드는 모든 차례를
// 테스트가 하나씩 돌려 볼 수 있게 드러내 둔다.
void announce_that_it_will_read(std::uint32_t slot, StateOfAReader& reader);
bool still_holds(const SlotWithAPicture& chosen, const RowOfSlots& slots);
std::uint64_t erase_the_sequence_of(std::uint32_t slot, const RowOfSlots& slots);
bool is_borrowed(std::uint32_t slot, const RowOfReaders& readers);

}  // namespace picture_ring
