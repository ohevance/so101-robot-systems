#include "assignment_of_a_process.hpp"

#include <charconv>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>

namespace picture_ring {

namespace {

using WordsByName = std::map<std::string, std::string>;

constexpr std::size_t kWordsInAPair = 2;

WordsByName pairs_of_names_and_words(const std::vector<std::string>& words);
std::string word_for(const std::string& name, const WordsByName& pairs);
std::uint32_t number_for(const std::string& name, const WordsByName& pairs);
Role role_from(const std::string& word);
WayOfPassing way_from(const std::string& word);

}  // namespace

Assignment assignment_from(const std::vector<std::string>& words) {
  const WordsByName pairs = pairs_of_names_and_words(words);
  Assignment assignment = {};
  assignment.role = role_from(word_for("--role", pairs));
  assignment.passage.way = way_from(word_for("--way", pairs));
  assignment.passage.name = word_for("--name", pairs);
  assignment.passage.shape.height_in_pixels = number_for("--height", pairs);
  assignment.passage.shape.width_in_pixels = number_for("--width", pairs);
  assignment.passage.shape.bytes_per_pixel = number_for("--bytes-per-pixel", pairs);
  assignment.number_of_pictures = number_for("--pictures", pairs);
  assignment.pictures_per_second = number_for("--pictures-per-second", pairs);
  assignment.time_the_receiver_holds_a_picture = std::chrono::milliseconds(number_for("--hold-ms", pairs));
  assignment.report_file = word_for("--report", pairs);
  return assignment;
}

namespace {

WordsByName pairs_of_names_and_words(const std::vector<std::string>& words) {
  if (words.size() % kWordsInAPair != 0) {
    throw std::invalid_argument("이름과 값이 짝을 이루지 않는다");
  }
  WordsByName pairs;
  for (std::size_t i = 0; i < words.size(); i += kWordsInAPair) {
    pairs[words.at(i)] = words.at(i + 1);
  }
  return pairs;
}

std::string word_for(const std::string& name, const WordsByName& pairs) {
  if (pairs.count(name) == 0) {
    throw std::invalid_argument("값이 빠졌다: " + name);
  }
  return pairs.at(name);
}

std::uint32_t number_for(const std::string& name, const WordsByName& pairs) {
  const std::string word = word_for(name, pairs);
  std::uint32_t number = 0;
  const char* const end = std::next(word.data(), static_cast<std::ptrdiff_t>(word.size()));
  const std::from_chars_result outcome = std::from_chars(word.data(), end, number);
  if (outcome.ec != std::errc() || outcome.ptr != end) {
    throw std::invalid_argument("숫자가 아니다: " + name + " " + word);
  }
  return number;
}

Role role_from(const std::string& word) {
  if (word == "send") {
    return Role::kSending;
  }
  if (word == "receive") {
    return Role::kReceiving;
  }
  throw std::invalid_argument("--role은 send나 receive다: " + word);
}

WayOfPassing way_from(const std::string& word) {
  const std::optional<WayOfPassing> way = way_with_the_name(word);
  if (!way.has_value()) {
    throw std::invalid_argument("--way는 borrowing, copying, socket 가운데 하나다: " + word);
  }
  return way.value();
}

}  // namespace

}  // namespace picture_ring
