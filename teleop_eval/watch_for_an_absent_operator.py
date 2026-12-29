"""조종하는 사람이 자리에 없는지를 본다. 키가 오래 오지 않으면 알리고, 더 오래 오지 않으면 끝내게 한다.

사람이 조종하는 세션은 키를 기다린다. 아무도 키를 누르지 않으면 창은 끝없이 떠 있게 된다. 그래서 키가 온 때를
적어 두고, 정해 둔 시간이 지나면 한 번 알리고, 더 지나면 세션을 끝내라고 알려 준다.

이 파일은 창이나 MuJoCo를 쓰지 않는다. 시간은 부르는 쪽이 초로 넘긴다.
"""

SECONDS_WITHOUT_A_KEY_BEFORE_TELLING = 60.0
SECONDS_WITHOUT_A_KEY_BEFORE_ENDING = 300.0

NOTHING_TO_DO = "nothing"
TELL_THE_OPERATOR = "tell"
END_THE_SESSION = "end"


class WatchForAnAbsentOperator:
    """키가 마지막으로 온 때를 적어 두고, 지금 할 일(없음, 알리기, 끝내기)을 알려 준다."""

    def __init__(
        self,
        seconds_now: float,
        *,
        seconds_before_telling: float = SECONDS_WITHOUT_A_KEY_BEFORE_TELLING,
        seconds_before_ending: float = SECONDS_WITHOUT_A_KEY_BEFORE_ENDING,
    ) -> None:
        self.seconds_before_telling = seconds_before_telling
        self.seconds_before_ending = seconds_before_ending
        self.seconds_of_the_last_key = seconds_now
        self.has_told = False

    def a_key_came(self, seconds_now: float) -> None:
        """키가 왔다. 기다린 시간을 처음부터 다시 센다."""
        self.seconds_of_the_last_key = seconds_now
        self.has_told = False

    def seconds_without_a_key(self, seconds_now: float) -> float:
        return seconds_now - self.seconds_of_the_last_key

    def what_to_do(self, seconds_now: float) -> str:
        """지금 할 일. 알리기는 키가 다시 올 때까지 한 번만 돌려준다."""
        seconds_without_a_key = self.seconds_without_a_key(seconds_now)
        if seconds_without_a_key >= self.seconds_before_ending:
            return END_THE_SESSION
        if seconds_without_a_key >= self.seconds_before_telling and not self.has_told:
            self.has_told = True
            return TELL_THE_OPERATOR
        return NOTHING_TO_DO
