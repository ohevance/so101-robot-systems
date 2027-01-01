#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "rclcpp/client.hpp"
#include "rclcpp/node.hpp"

namespace so101 {

// 서비스에 부탁하고 기다리지 않는다. 답이 오면 what_to_do(답)을 부른다. 돌려주는 번호로 부탁을 거둘 수 있다.
template <typename Service, typename WhatToDo>
std::int64_t ask(rclcpp::Client<Service>& client,
                 const std::shared_ptr<typename Service::Request>& request,
                 WhatToDo what_to_do) {
  using Answer = typename rclcpp::Client<Service>::SharedFuture;
  // rclcpp는 답을 값으로 받는 함수만 받는다.
  // NOLINTNEXTLINE(performance-unnecessary-value-param)
  const auto sent = client.async_send_request(request, [what_to_do](Answer answer) {
    what_to_do(*answer.get());
  });
  return sent.request_id;
}

// 같은 것을 되풀이해 묻는다. 한 번에 하나만 묻는다. 정한 시간 안에 답이 없거나 물을 상대가 없으면 답이 없다고 알린다.
template <typename Service>
class RepeatedQuestion {
 public:
  using Answer = typename Service::Response;

  RepeatedQuestion(rclcpp::Node& node,
                   const std::string& name_of_the_service,
                   std::function<void(const Answer&)> when_answered,
                   std::function<void()> when_there_is_no_answer)
      : client_(node.create_client<Service>(name_of_the_service)),
        when_answered_(std::move(when_answered)),
        when_there_is_no_answer_(std::move(when_there_is_no_answer)) {
  }

  void ask_if_it_is_time(std::chrono::nanoseconds now) {
    if (pending_.has_value() && now > pending_->deadline) {
      take_back();
      when_there_is_no_answer_();
    }
    if (pending_.has_value() || now < time_of_the_next_question_) {
      return;
    }
    time_of_the_next_question_ = now + kTimeBetweenTwoQuestions;
    if (!client_->service_is_ready()) {
      when_there_is_no_answer_();
      return;
    }
    const std::int64_t request_id =
        ask<Service>(*client_, std::make_shared<typename Service::Request>(), [this](const Answer& answer) {
          pending_.reset();
          when_answered_(answer);
        });
    pending_ = Pending{request_id, now + kLongestWaitForAnAnswer};
  }

  // 묻고 있던 것을 거둔다. 그 뒤에 오는 답은 버린다.
  void take_back() {
    if (pending_.has_value()) {
      client_->remove_pending_request(pending_->request_id);
      pending_.reset();
    }
  }

 private:
  static constexpr std::chrono::milliseconds kTimeBetweenTwoQuestions = std::chrono::milliseconds(250);
  static constexpr std::chrono::milliseconds kLongestWaitForAnAnswer = std::chrono::milliseconds(500);

  struct Pending {
    std::int64_t request_id;
    std::chrono::nanoseconds deadline;
  };

  typename rclcpp::Client<Service>::SharedPtr client_;
  std::function<void(const Answer&)> when_answered_;
  std::function<void()> when_there_is_no_answer_;
  std::optional<Pending> pending_;
  std::chrono::nanoseconds time_of_the_next_question_ = std::chrono::nanoseconds(0);
};

}  // namespace so101
