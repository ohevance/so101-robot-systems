#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace picture_ring {

// 공유 메모리의 파일 하나(리눅스에서는 /dev/shm 아래에 있다). 없어질 때 닫는다.
//
// 파일의 바이트 하나하나에 잠금을 걸 수 있다. 잠금은 이 객체가 닫힐 때 풀리고, 프로세스가 갑자기 죽어도 커널이
// 푼다. 그래서 '자리의 주인이 살아 있는가'를 프로세스 번호 없이 안다. 프로세스 번호는 컨테이너마다 따로 세고,
// 끝난 번호가 다시 쓰이기도 해서 쓰지 않는다.
class SharedMemoryFile {
 public:
  // 새로 만든다. 내용은 0으로 차 있다. 같은 이름이 있거나 만들지 못하면 std::system_error를 던진다.
  static SharedMemoryFile create(const std::string& name, std::size_t number_of_bytes);

  // 있는 것을 연다. 없거나 열지 못하면 std::system_error를 던진다.
  static SharedMemoryFile open(const std::string& name);

  ~SharedMemoryFile();
  SharedMemoryFile(SharedMemoryFile&& other) noexcept;
  SharedMemoryFile(const SharedMemoryFile&) = delete;
  SharedMemoryFile& operator=(const SharedMemoryFile&) = delete;
  SharedMemoryFile& operator=(SharedMemoryFile&&) = delete;

  [[nodiscard]] int descriptor() const;
  [[nodiscard]] std::size_t number_of_bytes() const;

  // 그 이름이 아직 이 파일을 가리키는가. 이름을 지우고 새로 만든 파일이 있으면 거짓이다.
  [[nodiscard]] bool still_has_the_name(const std::string& name) const;

  // 그 바이트의 잠금을 가진다. 다른 쪽이 이미 가졌으면 거짓이다. 기다리지 않는다.
  [[nodiscard]] bool try_to_lock_the_byte(std::uint32_t number_of_the_byte) const;
  [[nodiscard]] bool is_the_byte_locked_by_another(std::uint32_t number_of_the_byte) const;

 private:
  explicit SharedMemoryFile(int descriptor);

  int descriptor_;
};

// 이름을 지운다. 이미 연 쪽은 닫을 때까지 그대로 쓴다. 그 이름이 없으면 아무 일도 하지 않는다.
void remove_the_name_of_the_shared_memory(const std::string& name);

enum class AccessToTheMemory : std::uint8_t {
  kReadAndWrite,
  kReadOnly,
};

struct PartOfAFile {
  std::size_t offset_in_bytes;
  std::size_t number_of_bytes;
};

// 파일의 한 부분을 이 프로세스의 주소에 붙인 것. 없어질 때 뗀다. 읽기만 하게 붙인 곳에 쓰면 그 프로세스가
// 멈춘다(SIGSEGV).
class MappedMemory {
 public:
  MappedMemory(const SharedMemoryFile& file, const PartOfAFile& part, AccessToTheMemory access);
  ~MappedMemory();

  MappedMemory(const MappedMemory&) = delete;
  MappedMemory& operator=(const MappedMemory&) = delete;
  MappedMemory(MappedMemory&&) = delete;
  MappedMemory& operator=(MappedMemory&&) = delete;

  [[nodiscard]] void* start() const;

 private:
  void* start_;
  std::size_t number_of_bytes_;
};

std::size_t bytes_of_a_memory_page();

}  // namespace picture_ring
