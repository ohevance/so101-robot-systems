#include "shared_memory.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <system_error>

namespace picture_ring {

namespace {

constexpr int kNoDescriptor = -1;
constexpr mode_t kOnlyTheOwnerMayReadAndWrite = S_IRUSR | S_IWUSR;

[[noreturn]] void throw_the_error_of_the_system(const std::string& what_failed);
void reserve_the_bytes_of(int descriptor, std::size_t number_of_bytes);
struct stat status_of(int descriptor);
struct flock request_for_one_byte(std::uint32_t number_of_the_byte);
int protection_for(AccessToTheMemory access);

}  // namespace

SharedMemoryFile SharedMemoryFile::create(const std::string& name, std::size_t number_of_bytes) {
  const int descriptor = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, kOnlyTheOwnerMayReadAndWrite);
  if (descriptor == kNoDescriptor) {
    throw_the_error_of_the_system("공유 메모리를 만들지 못했다: " + name);
  }
  SharedMemoryFile file(descriptor);
  try {
    reserve_the_bytes_of(descriptor, number_of_bytes);
  } catch (const std::system_error&) {
    remove_the_name_of_the_shared_memory(name);
    throw;
  }
  return file;
}

SharedMemoryFile SharedMemoryFile::open(const std::string& name) {
  const int descriptor = shm_open(name.c_str(), O_RDWR, 0);
  if (descriptor == kNoDescriptor) {
    throw_the_error_of_the_system("공유 메모리를 열지 못했다: " + name);
  }
  return SharedMemoryFile(descriptor);
}

SharedMemoryFile::SharedMemoryFile(int descriptor) : descriptor_(descriptor) {
}

SharedMemoryFile::~SharedMemoryFile() {
  if (descriptor_ != kNoDescriptor) {
    close(descriptor_);
  }
}

SharedMemoryFile::SharedMemoryFile(SharedMemoryFile&& other) noexcept : descriptor_(other.descriptor_) {
  other.descriptor_ = kNoDescriptor;
}

int SharedMemoryFile::descriptor() const {
  return descriptor_;
}

std::size_t SharedMemoryFile::number_of_bytes() const {
  return static_cast<std::size_t>(status_of(descriptor_).st_size);
}

bool SharedMemoryFile::still_has_the_name(const std::string& name) const {
  const int descriptor_of_the_name = shm_open(name.c_str(), O_RDWR, 0);
  if (descriptor_of_the_name == kNoDescriptor) {
    return false;
  }
  const SharedMemoryFile file_of_the_name(descriptor_of_the_name);
  return status_of(descriptor_).st_ino == status_of(descriptor_of_the_name).st_ino;
}

bool SharedMemoryFile::try_to_lock_the_byte(std::uint32_t number_of_the_byte) const {
  struct flock request = request_for_one_byte(number_of_the_byte);
  // F_OFD_SETLK: 잠금의 주인이 프로세스가 아니라 이 열린 파일이다. 한 프로세스 안의 두 읽는 쪽도 서로 구별된다.
  // fcntl은 인자의 형이 명령에 따라 달라지는 C 함수라 가변 인자로 부를 수밖에 없다.
  const int outcome = fcntl(descriptor_, F_OFD_SETLK, &request);  // NOLINT(cppcoreguidelines-pro-type-vararg)
  if (outcome == 0) {
    return true;
  }
  if (errno == EAGAIN || errno == EACCES) {
    return false;
  }
  throw_the_error_of_the_system("공유 메모리의 잠금을 걸지 못했다");
}

bool SharedMemoryFile::is_the_byte_locked_by_another(std::uint32_t number_of_the_byte) const {
  struct flock request = request_for_one_byte(number_of_the_byte);
  // 위와 같은 까닭으로 가변 인자로 부른다.
  const int outcome = fcntl(descriptor_, F_OFD_GETLK, &request);  // NOLINT(cppcoreguidelines-pro-type-vararg)
  if (outcome != 0) {
    throw_the_error_of_the_system("공유 메모리의 잠금을 읽지 못했다");
  }
  return request.l_type != F_UNLCK;
}

void remove_the_name_of_the_shared_memory(const std::string& name) {
  const int outcome = shm_unlink(name.c_str());
  if (outcome != 0 && errno != ENOENT) {
    throw_the_error_of_the_system("공유 메모리의 이름을 지우지 못했다: " + name);
  }
}

MappedMemory::MappedMemory(const SharedMemoryFile& file, const PartOfAFile& part, AccessToTheMemory access)
    : start_(mmap(nullptr,
                  part.number_of_bytes,
                  protection_for(access),
                  MAP_SHARED,
                  file.descriptor(),
                  static_cast<off_t>(part.offset_in_bytes))),
      number_of_bytes_(part.number_of_bytes) {
  if (start_ == MAP_FAILED) {
    throw_the_error_of_the_system("공유 메모리를 주소에 붙이지 못했다");
  }
}

MappedMemory::~MappedMemory() {
  munmap(start_, number_of_bytes_);
}

void* MappedMemory::start() const {
  return start_;
}

std::size_t bytes_of_a_memory_page() {
  return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
}

namespace {

void throw_the_error_of_the_system(const std::string& what_failed) {
  throw std::system_error(errno, std::generic_category(), what_failed);
}

void reserve_the_bytes_of(int descriptor, std::size_t number_of_bytes) {
  // ftruncate는 자리를 예약하지 않는다. /dev/shm이 모자라면 나중에 쓰다가 프로세스가 죽는다(SIGBUS). 컨테이너의
  // /dev/shm은 처음에 64MB라 장면 몇 장이면 모자란다. 그래서 여기서 자리를 잡고, 모자라면 지금 실패한다.
  const int error = posix_fallocate(descriptor, 0, static_cast<off_t>(number_of_bytes));
  if (error != 0) {
    throw std::system_error(error, std::generic_category(), "공유 메모리의 자리를 잡지 못했다");
  }
}

struct stat status_of(int descriptor) {
  struct stat status = {};
  if (fstat(descriptor, &status) != 0) {
    throw_the_error_of_the_system("공유 메모리 파일의 상태를 읽지 못했다");
  }
  return status;
}

struct flock request_for_one_byte(std::uint32_t number_of_the_byte) {
  struct flock request = {};
  request.l_type = F_WRLCK;
  request.l_whence = SEEK_SET;
  request.l_start = static_cast<off_t>(number_of_the_byte);
  request.l_len = 1;
  return request;
}

int protection_for(AccessToTheMemory access) {
  if (access == AccessToTheMemory::kReadOnly) {
    return PROT_READ;
  }
  return PROT_READ | PROT_WRITE;
}

}  // namespace

}  // namespace picture_ring
