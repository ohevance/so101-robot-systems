# 변경을 넣는 방법: 브랜치, PR, 리뷰, 릴리즈

이 저장소에 변경을 넣는 차례와, 그렇게 하는 까닭이다. 이렇게 정한 근거와 버린 대안은 [`docs/decisions/0016-branch-strategy.md`](docs/decisions/0016-branch-strategy.md)에 있다. 코드 규칙은 [`docs/coding-rules.md`](docs/coding-rules.md), 개발 환경을 만드는 법은 [`README.md`](README.md#개발-환경)에 있다.

## 한눈에

| 것 | 정한 것 |
|---|---|
| 오래 사는 브랜치 | `main` 하나. 언제나 CI를 통과한 상태다 |
| 작업 | `main`에서 가지를 친 짧은 브랜치에서 하고, PR로만 `main`에 넣는다 |
| 병합 | squash. PR 하나가 `main`의 커밋 하나가 된다 |
| 병합의 조건 | 작성자가 올리기 전에 아래 목록으로 스스로 리뷰하고, CI의 `test`와 `cpp`가 통과해야 한다. `ros2`도 통과한 것을 보고 병합한다 |
| 판 | annotated 태그(`v0.2.0`)와 GitHub의 릴리즈. 판의 글은 [`CHANGELOG.md`](CHANGELOG.md)에 쓴다 |
| 되돌리기 | 되돌리는 커밋을 PR로 넣는다. `main`의 기록을 고쳐 쓰지 않는다 |

## 브랜치

- `main`만 오래 산다. 다른 브랜치는 한 가지 일을 하는 동안만 있고, 병합되면 지운다.
- 브랜치는 그때의 최신 `main`에서 만든다.
- 이름은 `종류/내용`으로 짓는다. 종류는 아래 커밋 제목의 종류와 같다. 보기: `feat/teleop-keyboard`, `test/sim-regression`.
- `develop` 브랜치나 릴리즈용 브랜치는 두지 않는다. 내보내는 판이 한 줄이고, 판은 태그로 가리키기 때문이다. 지난 판을 따로 고쳐서 내야 하는 일이 생기면 그 판의 태그에서 `release/0.2` 같은 브랜치를 만든다.

`main`은 규칙(`.github/rulesets/main-protection.json`)으로 지킨다.

| 규칙 | 뜻 |
|---|---|
| `deletion` | `main`을 지울 수 없다 |
| `non_fast_forward` | `main`의 기록을 고쳐 쓰는 push(강제 push)를 할 수 없다 |
| `pull_request` | 변경은 PR로만 들어간다. 직접 push할 수 없다 |
| `required_status_checks` | CI의 `test`(Python 코드와 시뮬레이션 회귀 시험)와 `cpp`(C++ 코드)가 통과해야 병합된다. `ros2`(ROS 2의 꾸러미)는 실제 시간으로 도는 시험이 들어 있어, GitHub의 PC에서 흔들리지 않는 것을 여러 PR에서 본 뒤에 넣는다 |

## 커밋과 PR의 글

squash로 병합하므로 PR의 제목이 `main`의 커밋 제목이 되고, 뒤에 PR 번호가 붙는다. 보기: `test(teleop): add a regression test of the simulation to CI (#24)`.

- 제목은 영어로 `종류(범위): 한 일`이라고 쓴다([Conventional Commits](https://www.conventionalcommits.org/ko/v1.0.0/)의 꼴). 한 일은 동사의 원형으로 시작한다.
- 범위는 역할의 폴더를 가리킨다: `rl`(`reinforcement_learning/`), `teleop`(`teleop_eval/`). 저장소 전체에 걸친 변경이면 범위를 쓰지 않는다.
- 커밋의 본문은 영어로 한 줄 72칸 안에 쓴다. 무엇을 했는지, 결과의 숫자, 안 된 것을 적는다.
- PR의 본문은 한국어로 쓴다. 양식(`.github/pull_request_template.md`)의 차례를 따른다: 첫 문단에 무엇을 왜 바꾸는지, 그 아래에 방법, 결과(숫자), 안 된 것, 확인한 것. 직접 실행한 확인만 완료로 적고, 하지 못한 확인은 따로 적는다.
- 글의 표현과 소스의 이름은 [`docs/style_guide.md`](docs/style_guide.md)의 기준을 따른다. 전문용어는 [`docs/glossary.md`](docs/glossary.md)에 있는 것만 쓴다.

| 종류 | 쓰는 때 |
|---|---|
| `feat` | 새 기능이나 새 결과 |
| `fix` | 틀린 동작을 고침 |
| `docs` | 문서만 바꿈 |
| `test` | 테스트나 검사만 더하거나 바꿈 |
| `refactor` | 동작을 바꾸지 않고 구조나 이름을 바꿈 |
| `chore` | 그 밖의 정리(설정, 버전 올리기, 빈 파일 지우기) |

동작을 바꾸지 않는 변경(이름, 구조, 서식)과 동작을 바꾸는 변경은 PR을 나눈다(코드 규칙 6-4). squash로 병합하면 PR 하나가 커밋 하나가 되기 때문이다.

## PR 하나의 차례

```bash
git switch main
git pull --ff-only
git switch -c docs/branch-strategy

# 고친 뒤, CI와 같은 다섯 가지를 먼저 돌린다.
ruff check . && ruff format --check . && python tools/check_code_rules.py so101 tests tools reinforcement_learning teleop_eval && pytest \
  && PYTHONPATH=reinforcement_learning python teleop_eval/check_the_regression_of_the_simulation.py

git add -A
git diff --cached   # 처음부터 끝까지 보며 아래 '리뷰'의 목록을 확인한다
git commit -m "docs: write down the branch strategy and the review rules"
git push -u origin docs/branch-strategy
gh pr create --base main --title "docs: write down the branch strategy and the review rules" --body-file body.md
gh pr checks --watch
gh pr merge --squash --delete-branch
git switch main
git pull --ff-only
```

1. 최신 `main`에서 브랜치를 만든다.
2. 고치고, CI와 같은 다섯 가지 검사를 그 PC에서 먼저 돌린다. 결과를 바꾸는 변경이면 결과 파일(`results/`)과 문서의 숫자도 같은 PR에 넣는다.
3. 바뀐 것 전체를 보며 아래 '리뷰'의 목록으로 스스로 리뷰한다.
4. 브랜치를 올리고 PR을 만든다.
5. CI를 기다린다. CI는 PR의 변경을 `main`에 합쳐 본 커밋에서 돈다.
6. squash로 병합하고 브랜치를 지운다.
7. `main`을 받아, 병합된 커밋의 제목과 본문이 적어 둔 그대로인지 본다.

PR은 한 번에 하나만 연다. `README.md`, `results/README.md`, `docs/design.md`는 여러 일이 함께 고치는 문서라, PR 둘이 같은 때에 열려 있으면 서로 부딪친다. 앞의 PR이 병합된 뒤에 다음 브랜치를 최신 `main`에서 만든다. 그래서 병합할 때 브랜치가 최신 `main`이어야 한다는 규칙(`strict_required_status_checks_policy`)은 켜지 않았다.

## 리뷰

지금은 한 사람이 쓰는 저장소라 승인 리뷰를 요구하지 않는다(규칙의 `required_approving_review_count`가 0이다). GitHub에서는 자기 PR을 스스로 승인할 수 없기 때문이다. 그 대신 두 가지를 둔다. 작성자가 PR을 올리기 전에 바뀐 것 전체(`git diff --cached`)를 보며 아래를 차례로 확인하고, CI가 통과해야 병합된다.

1. PR이 한 가지 일만 하는가. 딸려 들어간 다른 변경이 없는가.
2. 글에 적은 숫자가 저장소에 넣는 결과 파일에 있는가.
3. 새 코드를 보는 테스트가 있는가. 코드를 일부러 틀리게 하면 그 테스트가 실패하는가.
4. 이름만 읽고 무엇을 하는지 알 수 있는가(코드 규칙의 7묶음).
5. 안 된 것과 하지 못한 확인이 PR의 글에 적혀 있는가.
6. 비밀 값, 개인 정보, 필요 없이 큰 파일이 들어가지 않았는가.
7. 문서의 링크가 있는 파일을 가리키는가.

도구와 테스트가 확인하는 것(서식, 이름의 길이, 풀어 쓰기)은 리뷰에서 다시 보지 않는다. 지적은 위험한 것부터 처리한다(코드 규칙 6-7).

사람이 늘면 [`.github/CODEOWNERS`](.github/CODEOWNERS)가 폴더마다 리뷰할 사람을 정한다. 그때 규칙의 두 값을 바꾼다: `required_approving_review_count`를 1로, `require_code_owner_review`를 `true`로. 지금은 모든 폴더의 주인이 한 사람이다.

## 릴리즈

버전은 [Semantic Versioning](https://semver.org/lang/ko/)을 따른다. 0으로 시작하는 동안에는 기능이 더해지면 가운데 숫자를, 고친 것만 있으면 끝 숫자를 올린다.

1. 릴리즈 PR을 올린다. 제목은 `chore: release 0.2.0`이고 바꾸는 것은 둘이다: `pyproject.toml`의 `version`과, [`CHANGELOG.md`](CHANGELOG.md) 맨 위의 그 판의 절. 지난 태그 뒤에 병합된 PR은 `git log --oneline v0.1.0..main`으로 모은다. 두 곳의 버전이 다르면 테스트가 실패한다.
2. 병합된 커밋에 annotated 태그를 붙이고 올린다. 태그는 `git push`만으로는 올라가지 않아 따로 올린다.
3. GitHub의 릴리즈를 만든다. 본문은 도구가 변경 기록에서 그 판의 절을 꺼낸 것이다. 파일을 가리키는 링크는 그 태그에 있는 파일의 주소로 바뀐다.

```bash
git switch main
git pull --ff-only
git tag -a v0.2.0 -m "v0.2.0: simulation, reinforcement learning and teleoperation" <릴리즈 PR이 병합된 커밋>
git push origin v0.2.0
python tools/notes_of_a_release.py 0.2.0 | gh release create v0.2.0 --verify-tag --title "v0.2.0: simulation, reinforcement learning and teleoperation" --notes-file -
```

- 한번 올린 태그는 옮기지 않는다. 판에 틀린 것이 있으면 고쳐서 다음 번호의 판을 낸다.
- 어느 판의 코드로 돌아가려면 `git checkout v0.1.0`처럼 태그를 쓴다. 문서의 결과가 어느 코드에서 나왔는지도 태그로 가리킨다.

## 되돌리기

`main`에 들어간 변경에 문제가 있으면 그 커밋을 되돌리는 커밋을 브랜치에서 만들어 PR로 넣는다. squash로 병합했으므로 PR 하나가 커밋 하나이고, 그 하나만 되돌리면 된다.

```bash
git switch main
git pull --ff-only
git switch -c fix/revert-the-regression-step
git revert <되돌릴 커밋>
```

그 뒤는 PR 하나의 차례와 같다. `main`을 지난 커밋으로 강제로 되돌리지 않는다. 규칙(`non_fast_forward`)이 막고 있고, 그 사이에 `main`을 받은 다른 PC의 기록과 어긋나기 때문이다.
