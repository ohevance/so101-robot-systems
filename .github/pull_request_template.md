## 무엇을 바꿨나

## 왜 바꿨나

## 어떻게 확인했나

- [ ] `ruff check .` 통과
- [ ] `ruff format --check .` 통과
- [ ] `python tools/check_code_rules.py so101 tests tools reinforcement_learning teleop_eval` 통과
- [ ] `pytest` 통과
- [ ] `PYTHONPATH=reinforcement_learning python teleop_eval/check_the_regression_of_the_simulation.py` 통과
- [ ] 결과와 판단을 `docs/decisions/`에 기록함(해당하는 경우)
