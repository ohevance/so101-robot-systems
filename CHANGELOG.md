# 변경 기록

판마다 무엇이 더해지고 바뀌었는지를 적는다. 맨 위가 가장 새 판이다. 버전은 [Semantic Versioning](https://semver.org/lang/ko/)을 따르고, 0으로 시작하는 판은 초기 개발 단계다. 판을 내는 차례는 [`CONTRIBUTING.md`](CONTRIBUTING.md#릴리즈)에 있다.

판의 제목 줄은 `## [버전] - 연-월-일` 꼴로 쓴다([Keep a Changelog](https://keepachangelog.com/ko/1.0.0/)의 꼴). 이 파일의 맨 위 판이 `pyproject.toml`의 버전과 같은지를 테스트(`tests/test_notes_of_a_release.py`)가 PR마다 본다. GitHub의 릴리즈 본문은 0.2.0부터 이 파일에서 그 판의 절을 꺼내 쓴다(`python tools/notes_of_a_release.py 0.2.0`). 파일을 가리키는 링크만 그 판의 태그에 있는 파일의 주소로 바뀐다.

## [0.1.0] - 2026-12-23

실제 SO-101로 조종 → 기록 → 검사 → 학습 → 로봇에서의 실행 → 평가를 한 번 끝까지 돈 판이다. PR #1부터 #9까지가 들어 있고, 태그는 12월 15일의 커밋(`8ac04e2`)에 붙였다.

- 리더 팔로 팔로워 팔을 30 Hz로 조종하고 기록하는 도구, 기록이 끝날 때마다 도는 데이터셋 검사기.
- 빌린 GPU 서버에서의 ACT 학습과, Jetson에서의 실행.
- 평가 규칙과 실행기. 블록 자리 5곳에서 모두 20번 평가해 60,000스텝 모델이 17번 성공했다.
- 코드 규칙과 그 자동 검사(ruff, `tools/check_code_rules.py`), CI, main을 지키는 규칙.
