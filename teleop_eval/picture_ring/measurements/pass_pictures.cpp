// 카메라 장면을 만들어 넘기는 프로세스(--role send)와 받아 읽는 프로세스(--role receive). 둘을 따로 실행한다.
//
// 재는 것
//   보내는 쪽  넘기는 데 걸린 시간(다 쓴 때부터 다음 장면을 쓸 수 있는 때까지), 정한 때보다 늦은 시간
//   받는 쪽    넘긴 때부터 화소를 읽을 수 있는 때까지, 넘긴 때부터 화소를 모두 읽은 때까지, 색이 섞인 화소의 수
// 장면 하나에 한 줄씩 --report 파일에 적고, 쓴 CPU 시간과 시계의 빠르기는 한 줄로 화면에 찍는다.

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "assignment_of_a_process.hpp"
#include "clocks_of_this_computer.hpp"
#include "ways_of_passing.hpp"

namespace picture_ring {

namespace {

using std::chrono::nanoseconds;

constexpr std::chrono::milliseconds kTimeForTheReceiverToOpen = std::chrono::milliseconds(500);
constexpr std::uint64_t kNumberOfColors = 251;

struct SentPicture {
  std::uint64_t number;
  bool is_handed_over;
  nanoseconds lateness_of_the_camera;
  nanoseconds time_to_hand_over;
};

struct ReadPicture {
  std::uint64_t sequence;
  nanoseconds time_until_it_may_read;
  nanoseconds time_until_it_has_read;
  std::ptrdiff_t pixels_of_another_color;
};

// 한 프로세스가 일을 하는 동안 흐른 시간들.
class TimeSpent {
 public:
  TimeSpent()
      : start_(time_now()),
        start_by_the_ordinary_clock_(time_now_by_the_ordinary_clock()),
        processor_time_at_the_start_(processor_time_used_by_this_process()) {
  }

  void print_as_one_line() const {
    std::cout << "raw_clock_ns=" << (time_now() - start_).count()
              << " ordinary_clock_ns=" << (time_now_by_the_ordinary_clock() - start_by_the_ordinary_clock_).count()
              << " processor_ns=" << (processor_time_used_by_this_process() - processor_time_at_the_start_).count()
              << '\n';
  }

 private:
  nanoseconds start_;
  nanoseconds start_by_the_ordinary_clock_;
  nanoseconds processor_time_at_the_start_;
};

void send_pictures(const Assignment& assignment);
SentPicture send_a_picture(std::uint64_t number, const Assignment& assignment, SendingSide& side);
void receive_pictures(const Assignment& assignment);
ReadPicture read_the_picture(const ReceivedPicture& received, std::size_t number_of_bytes);
nanoseconds time_between_pictures(const Assignment& assignment);
std::ofstream open_the_report(const Assignment& assignment);
void write_the_report(const std::vector<SentPicture>& pictures, const Assignment& assignment);
void write_the_report(const std::vector<ReadPicture>& pictures, const Assignment& assignment);

void do_the_work_of(const Assignment& assignment) {
  if (assignment.role == Role::kSending) {
    send_pictures(assignment);
  } else {
    receive_pictures(assignment);
  }
}

void send_pictures(const Assignment& assignment) {
  const std::unique_ptr<SendingSide> side = open_the_sending_side(assignment.passage);
  sleep_for_a_while(kTimeForTheReceiverToOpen);
  std::vector<SentPicture> pictures;
  pictures.reserve(assignment.number_of_pictures);
  const TimeSpent time_spent;
  const nanoseconds start = time_now();
  for (std::uint64_t i = 0; i < assignment.number_of_pictures; ++i) {
    const nanoseconds time_of_the_camera = start + (time_between_pictures(assignment) * i);
    sleep_for_a_while(time_of_the_camera - time_now());
    const nanoseconds lateness = time_now() - time_of_the_camera;
    SentPicture picture = send_a_picture(i + 1, assignment, *side);
    picture.lateness_of_the_camera = lateness;
    pictures.push_back(picture);
  }
  time_spent.print_as_one_line();
  write_the_report(pictures, assignment);
}

SentPicture send_a_picture(std::uint64_t number, const Assignment& assignment, SendingSide& side) {
  SentPicture picture = {};
  picture.number = number;
  std::uint8_t* const pixels = side.place_for_the_next_picture();
  if (pixels == nullptr) {
    return picture;
  }
  // 장면마다 색이 다르다. 받는 쪽에서 한 장면에 두 색이 보이면 찢어진 것이다.
  const auto color = static_cast<std::uint8_t>(number % kNumberOfColors);
  std::fill_n(pixels, bytes_of_a_picture_in(assignment.passage), color);
  const nanoseconds time_of_the_handover = time_now();
  picture.is_handed_over = side.hand_over(time_of_the_handover);
  picture.time_to_hand_over = time_now() - time_of_the_handover;
  return picture;
}

void receive_pictures(const Assignment& assignment) {
  const std::unique_ptr<ReceivingSide> side = open_the_receiving_side(assignment.passage);
  const std::size_t number_of_bytes = bytes_of_a_picture_in(assignment.passage);
  std::vector<ReadPicture> pictures;
  pictures.reserve(assignment.number_of_pictures);
  const TimeSpent time_spent;
  std::optional<ReceivedPicture> received = side->wait_for_the_next_picture();
  while (received.has_value()) {
    pictures.push_back(read_the_picture(received.value(), number_of_bytes));
    sleep_for_a_while(assignment.time_the_receiver_holds_a_picture);
    side->is_done_with_the_picture();
    received = side->wait_for_the_next_picture();
  }
  time_spent.print_as_one_line();
  write_the_report(pictures, assignment);
}

ReadPicture read_the_picture(const ReceivedPicture& received, std::size_t number_of_bytes) {
  ReadPicture picture = {};
  picture.sequence = received.sequence;
  picture.time_until_it_may_read = time_now() - received.time_of_the_handover;
  const auto how_many = static_cast<std::ptrdiff_t>(number_of_bytes);
  const std::uint8_t* const end = std::next(received.pixels, how_many);
  picture.pixels_of_another_color = how_many - std::count(received.pixels, end, *received.pixels);
  picture.time_until_it_has_read = time_now() - received.time_of_the_handover;
  return picture;
}

nanoseconds time_between_pictures(const Assignment& assignment) {
  if (assignment.pictures_per_second == 0) {
    return nanoseconds::zero();
  }
  return nanoseconds(std::chrono::seconds(1)) / assignment.pictures_per_second;
}

std::ofstream open_the_report(const Assignment& assignment) {
  std::ofstream report(assignment.report_file);
  if (!report.is_open()) {
    throw std::runtime_error("기록 파일을 만들지 못했다: " + assignment.report_file);
  }
  return report;
}

void write_the_report(const std::vector<SentPicture>& pictures, const Assignment& assignment) {
  std::ofstream report = open_the_report(assignment);
  report << "number,is_handed_over,lateness_of_the_camera_ns,time_to_hand_over_ns\n";
  for (const SentPicture& picture : pictures) {
    report << picture.number << ',' << picture.is_handed_over << ',' << picture.lateness_of_the_camera.count() << ','
           << picture.time_to_hand_over.count() << '\n';
  }
}

void write_the_report(const std::vector<ReadPicture>& pictures, const Assignment& assignment) {
  std::ofstream report = open_the_report(assignment);
  report << "sequence,time_until_it_may_read_ns,time_until_it_has_read_ns,pixels_of_another_color\n";
  for (const ReadPicture& picture : pictures) {
    report << picture.sequence << ',' << picture.time_until_it_may_read.count() << ','
           << picture.time_until_it_has_read.count() << ',' << picture.pixels_of_another_color << '\n';
  }
}

}  // namespace

}  // namespace picture_ring

int main(int number_of_words, char** words) {
  try {
    const std::vector<std::string> words_after_the_program(std::next(words), std::next(words, number_of_words));
    picture_ring::do_the_work_of(picture_ring::assignment_from(words_after_the_program));
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "멈춤: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
