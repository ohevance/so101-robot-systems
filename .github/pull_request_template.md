<!-- 첫 문단: 무엇을, 왜 바꾸는가. 그 아래는 이 차례로 쓴다(CONTRIBUTING.md의 '커밋과 PR의 글'). -->

## 방법

## 결과

## 안 된 것

## 확인한 것

- [ ] `ruff check .` 통과
- [ ] `ruff format --check .` 통과
- [ ] `python tools/check_code_rules.py so101 tests tools reinforcement_learning teleop_eval` 통과
- [ ] `pytest` 통과
- [ ] `PYTHONPATH=reinforcement_learning python teleop_eval/check_the_regression_of_the_simulation.py` 통과
- [ ] 결과와 판단을 `docs/decisions/`에 기록함(해당하는 경우)
- [ ] 올리기 전에 `CONTRIBUTING.md`의 '리뷰' 목록으로 스스로 리뷰함
