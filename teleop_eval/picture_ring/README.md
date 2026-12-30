# picture_ring: 카메라 장면을 복사하지 않고 다른 프로세스로 넘기는 링

카메라를 읽는 프로세스가 공유 메모리에 장면을 쓰면, 추론이나 기록을 하는 다른 프로세스가 그 자리에서 읽는다. 넘기는 동안 화소를 한 번도 복사하지 않는다(zero-copy). C++17 라이브러리이고 Python에서도 부른다(`teleop_eval/shared_pictures.py`).

- 쓰는 쪽은 하나, 읽는 쪽은 여럿이다. 한 컴퓨터 안에서만 쓴다.
- 읽는 쪽이 빌려 간 장면은 돌려줄 때까지 덮지 않는다. 그래서 읽는 도중에 장면이 바뀌지 않는다.
- 쓰는 쪽은 기다리지 않는다. 링이 가득 차면 가장 오래된 장면부터 덮는다. 느린 프로그램이 카메라를 멈추지 못한다.
- 프로세스가 갑자기 죽어도 그 자리와 슬롯이 돌아온다.

이렇게 정한 근거와 버린 대안은 [`docs/decisions/0019-pictures-through-a-ring-in-shared-memory.md`](../../docs/decisions/0019-pictures-through-a-ring-in-shared-memory.md)에 있다.

![공유 메모리 안의 링: 앞부분에 순번과 읽는 쪽의 자리가 있고, 그 뒤에 장면이 슬롯마다 한 장씩 있다](../../docs/images/picture_ring.png)

## 쓰는 법

쓰는 쪽(카메라). 거둔 슬롯에 바로 쓰고 공개한다.

```cpp
picture_ring::RingPlan plan = {};
plan.name = "/camera_top";
plan.shape.height_in_pixels = 1080;
plan.shape.width_in_pixels = 1920;
plan.shape.bytes_per_pixel = 3;
plan.largest_number_of_readers = 2;
plan.number_of_slots = 4;
picture_ring::PictureWriter writer(plan);

std::optional<picture_ring::PictureBeingWritten> slot = writer.take_a_slot_to_write();
if (slot.has_value()) {
  read_the_camera_into(slot->pixels());
  slot->publish(time_of_the_capture);
}
```

읽는 쪽(추론). 새 장면이 나올 때까지 잠들어 기다리고, 가장 새것을 빌린다. `picture`가 없어질 때 슬롯을 돌려준다.

```cpp
picture_ring::PictureReader reader("/camera_top");
std::uint64_t last_sequence = picture_ring::kNoPictureYet;
while (reader.wait_for_a_picture_after(last_sequence, longest_wait) == picture_ring::OutcomeOfWaiting::kNewPicture) {
  const std::optional<picture_ring::BorrowedPicture> picture = reader.borrow_the_newest_after(last_sequence);
  if (picture.has_value()) {
    run_the_policy_on(picture->pixels());
    last_sequence = picture->sequence();
  }
}
```

기록처럼 빠짐없이 읽어야 하면 `borrow_the_next_after`를 쓴다. 바로 다음 장면을 빌리고, 순번의 차이로 잃은 장면의 수를 안다.

Python에서는 빌린 장면이 NumPy 배열이다. 배열은 공유 메모리를 가리키기만 하고, `with`가 끝나면 돌려준다.

```python
reader = PictureReader("/camera_top")
with reader.borrowed_newest_after(last_sequence) as picture:
    if picture is not None:
        run_the_policy_on(picture.pixels)
        last_sequence = picture.sequence
```

## 읽는 도중에 덮이지 않는 까닭

![읽는 쪽은 적은 뒤에 순번을 다시 보고, 쓰는 쪽은 순번을 지운 뒤에 적은 쪽이 있는지 본다](../../docs/images/borrowing_and_taking_away.png)

두 쪽이 모두 '먼저 적고 나중에 본다'. 읽는 쪽은 자기 자리에 슬롯의 번호를 적고(가), 그 슬롯의 순번이 그대로인지 다시 본다(나). 쓰는 쪽은 순번을 지우고(다), 그 슬롯을 적어 둔 쪽이 있는지 본다(라). 어느 차례로 겹쳐도 적어도 한쪽은 상대가 적은 것을 보고 물러난다. 걸음이 섞이는 여섯 차례를 테스트가 모두 돌린다. 지켜야 할 조건 여섯 가지는 `source/layout_of_the_ring.hpp`에 적었다.

## 조건

- 쓰는 쪽과 읽는 쪽은 같은 코드로 빌드한다. 판이 다르면 여는 쪽이 거절한다.
- 슬롯은 읽는 쪽의 자리보다 2 이상 많아야 한다. 모두 빌려 가도 가장 새 장면 하나와 쓸 슬롯 하나가 남는다.
- 읽는 쪽 하나는 한 번에 한 장만 빌린다. 스레드마다 하나씩 만든다.
- 쓰는 쪽이 닫거나 죽으면 새 링이 생긴다. 읽는 쪽은 `has_a_living_writer`가 거짓이면 다시 연다.
- 컨테이너끼리 쓰려면 공유 메모리를 함께 쓰게 한다(`docker run --ipc=host`). 컨테이너의 `/dev/shm`은 처음에 64MB다. 모자라면 링을 만들 때 실패하므로 `--shm-size`로 늘린다.
- 화소의 형식(RGB인지 BGR인지)은 적지 않는다. 쓰는 쪽과 읽는 쪽이 정한다.

## 빌드와 검사

저장소의 폴더에서 한다. 컴파일러(g++)만 운영체제의 것을 쓴다.

```bash
python -m pip install -e ".[cpp,dev]"
bash tools/check_the_cpp_code.sh          # 여섯 단계를 차례로. 하나만 돌릴 때는 단계의 이름을 붙인다
```

| 단계 | 하는 것 |
|---|---|
| `format` | 서식(clang-format) |
| `tests` | 경고 12가지를 모두 오류로 보고 빌드한 뒤 테스트 86개 |
| `static-checks` | 정적 검사(clang-tidy). 끈 검사마다 까닭을 `.clang-tidy`에 적었다 |
| `address-and-undefined` | ASan과 UBSan을 넣고 같은 테스트 |
| `thread` | TSan을 넣고 같은 테스트 |
| `python` | 최적화해서 빌드하고 Python에서 부르는 부분의 테스트 |

TSan은 메모리를 가상 주소로 구별해서, 같은 공유 메모리를 두 번 붙인 두 쪽 사이의 데이터 레이스를 보지 못한다. 그래서 칸을 고르고 빌리고 거두는 부분(`side_of_the_writer`, `side_of_a_reader`)은 공유 메모리를 모르게 만들고, 테스트에서 보통 메모리에 놓아 스레드 여럿으로 돌린다.

## 파일

| 폴더 | 내용 |
|---|---|
| `include/picture_ring/` | 밖에서 쓰는 선언: `picture_writer.hpp`, `picture_reader.hpp`, `picture_shape.hpp`, C 함수(`c_interface.h`) |
| `source/` | 링의 모양과 조건(`layout_of_the_ring`), 빌리기와 거두기(`borrowing_a_slot`), 두 쪽의 일(`side_of_the_writer`, `side_of_a_reader`), 잠들고 깨우기(`waiting_for_a_change`), 공유 메모리와 잠금(`shared_memory`), 여는 쪽의 확인(`opening_a_ring`), 둘을 이은 것(`ring_of_the_writer`, `ring_of_a_reader`) |
| `measurements/` | 세 방법(빌려 쓰기, 복사하기, 소켓)으로 장면을 넘기고 시간을 적는 프로그램 `pass_pictures` |
| `tests/` | googletest 1.17.0. 받은 파일의 해시를 확인한다 |
