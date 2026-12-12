#!/usr/bin/env bash
# 학습 서버에서 도는 설치 스크립트입니다(본인 데스크톱의 so101_train_run.sh 가 보내 실행합니다).
# 하는 일: 서버 상태 읽기 → Miniforge → Python 3.12 환경(lerobot) → ffmpeg → LeRobot 0.7.0(학습용) → 설치 목록 저장
#          → GPU 합성곱 시험(환경 세 가지를 차례로 해 보고 처음 통과하는 것을 학습에 씀).
# 남기는 것(서버): ~/miniforge3, ~/so101_train(기록과 환경 파일). 서버를 반환하면 모두 사라집니다.
# 줄 앞의 RESULT 는 데스크톱 쪽 스크립트가 읽는 표시입니다.
TRAIN_HOME="$HOME/so101_train"
ENVIRONMENT_FILE="$TRAIN_HOME/environment.sh"
LEROBOT_VERSION="0.7.0"
DRIVER_NEEDED_BY_DEFAULT_PYTORCH="580.65"   # 결정 기록 0001: 이보다 낮은 드라이버에서는 기본 PyTorch(CUDA 13 빌드)가 돌지 않습니다
mkdir -p "$TRAIN_HOME"
step_started="$(date +%s)"
say() { echo "RESULT $*"; }
fail() { say "setup_failed $*"; exit 1; }
seconds_so_far() { echo $(( $(date +%s) - step_started )); }

say "started $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
say "os $(. /etc/os-release 2> /dev/null && echo "$PRETTY_NAME")"
command -v nvidia-smi > /dev/null 2>&1 || fail "nvidia-smi_not_found"
gpu_line="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2> /dev/null | head -n 1)"
[ -n "$gpu_line" ] || fail "nvidia-smi_gave_no_gpu"
say "gpu $gpu_line"
say "gpu_count $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
driver_version="$(printf '%s' "$gpu_line" | awk -F', ' '{print $3}')"
say "cpu_count $(nproc) memory_mib $(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo) home_free_gib $(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc '0-9')"
newest="$(printf '%s\n%s\n' "$DRIVER_NEEDED_BY_DEFAULT_PYTORCH" "$driver_version" | sort -V | tail -n 1)"
if [ "$newest" != "$driver_version" ]; then
  fail "driver_${driver_version}_is_older_than_${DRIVER_NEEDED_BY_DEFAULT_PYTORCH}_needed_by_the_default_pytorch"
fi

if [ ! -x "$HOME/miniforge3/bin/conda" ]; then
  installer="$TRAIN_HOME/miniforge.sh"
  url="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  download() {   # 서버에 어떤 내려받기 도구가 있는지 미리 알 수 없어 wget, curl, python3 순으로 해 봅니다
    if command -v wget > /dev/null 2>&1 && wget -q -O "$installer" "$url"; then say "downloaded_with wget"; return 0; fi
    if command -v curl > /dev/null 2>&1 && curl -fsSL -o "$installer" "$url"; then say "downloaded_with curl"; return 0; fi
    if command -v python3 > /dev/null 2>&1 && python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "$url" "$installer" 2> /dev/null; then say "downloaded_with python3"; return 0; fi
    return 1
  }
  if ! download; then
    say "no_download_tool_worked installing curl and ca-certificates with apt"
    (apt-get update && apt-get install -y curl ca-certificates) > "$TRAIN_HOME/apt_install.log" 2>&1 || fail "apt_install_of_curl_failed"
    download || fail "miniforge_download_failed"
  fi
  bash "$installer" -b -p "$HOME/miniforge3" > "$TRAIN_HOME/miniforge_install.log" 2>&1 || fail "miniforge_install_failed"
fi
say "miniforge $("$HOME/miniforge3/bin/conda" --version 2>&1) after_seconds $(seconds_so_far)"
# shellcheck disable=SC1091
source "$HOME/miniforge3/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -q -x lerobot; then
  conda create -y -n lerobot python=3.12 > "$TRAIN_HOME/conda_create.log" 2>&1 || fail "conda_create_failed"
fi
conda activate lerobot || fail "conda_activate_failed"
conda install -y -c conda-forge ffmpeg > "$TRAIN_HOME/ffmpeg_install.log" 2>&1 || fail "ffmpeg_install_failed"
say "python $(python --version 2>&1) ffmpeg $(ffmpeg -version 2> /dev/null | head -n 1 | awk '{print $3}') after_seconds $(seconds_so_far)"
pip install "lerobot[training]==$LEROBOT_VERSION" > "$TRAIN_HOME/pip_install.log" 2>&1 || fail "pip_install_failed $(tail -n 2 "$TRAIN_HOME/pip_install.log" | tr '\n' ' ' | cut -c1-200)"
pip freeze > "$TRAIN_HOME/pip_freeze.txt" 2> /dev/null
say "installed $(pip list 2> /dev/null | awk '$1 ~ /^(lerobot|torch|torchvision|torchcodec|av|numpy|accelerate|nvidia-cudnn-cu[0-9]+)$/ {printf "%s %s; ", $1, $2}')packages_in_all $(wc -l < "$TRAIN_HOME/pip_freeze.txt") after_seconds $(seconds_so_far)"

cat > "$TRAIN_HOME/convolution_test.py" <<'PYTHON'
import torch

assert torch.cuda.is_available(), "torch does not see a GPU"
layer = torch.nn.Conv2d(3, 8, kernel_size=3).cuda()
output = layer(torch.randn(2, 3, 64, 64, device="cuda"))
print("convolution ok", tuple(output.shape), "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), torch.cuda.get_device_name(0))
PYTHON
# 서버 이미지의 LD_LIBRARY_PATH에 다른 버전의 cuDNN이 먼저 잡히면 첫 합성곱에서 멈춥니다(11월 17일에 겪음).
# 그래서 (1) 지금 그대로 (2) LD_LIBRARY_PATH를 비움 (3) PyTorch에 딸린 라이브러리 폴더를 지정, 이 순서로 시험합니다.
say "ld_library_path ${LD_LIBRARY_PATH:-empty}"
libraries_of_pytorch="$(python -c 'import glob, os, torch; print(":".join(sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(torch.__file__)), "nvidia", "*", "lib")))))' 2> /dev/null)"
if python "$TRAIN_HOME/convolution_test.py" > "$TRAIN_HOME/convolution_1_as_is.log" 2>&1; then
  echo "# 학습 환경: LD_LIBRARY_PATH를 그대로 둡니다(합성곱 시험이 그대로 통과)." > "$ENVIRONMENT_FILE"
  say "convolution_test as_is passed: $(tail -n 1 "$TRAIN_HOME/convolution_1_as_is.log")"
elif env -u LD_LIBRARY_PATH python "$TRAIN_HOME/convolution_test.py" > "$TRAIN_HOME/convolution_2_without_ld_library_path.log" 2>&1; then
  printf '%s\n' "# 학습 환경: LD_LIBRARY_PATH를 비웁니다(그대로는 합성곱 시험이 실패, 비우면 통과)." "unset LD_LIBRARY_PATH" > "$ENVIRONMENT_FILE"
  say "convolution_test as_is failed: $(tail -n 1 "$TRAIN_HOME/convolution_1_as_is.log" | cut -c1-160)"
  say "convolution_test without_ld_library_path passed: $(tail -n 1 "$TRAIN_HOME/convolution_2_without_ld_library_path.log")"
elif [ -n "$libraries_of_pytorch" ] && LD_LIBRARY_PATH="$libraries_of_pytorch" python "$TRAIN_HOME/convolution_test.py" > "$TRAIN_HOME/convolution_3_with_the_libraries_of_pytorch.log" 2>&1; then
  printf '%s\n' "# 학습 환경: LD_LIBRARY_PATH를 PyTorch에 딸린 라이브러리 폴더로 정합니다(앞의 두 환경은 합성곱 시험이 실패)." "export LD_LIBRARY_PATH=\"$libraries_of_pytorch\"" > "$ENVIRONMENT_FILE"
  say "convolution_test as_is failed: $(tail -n 1 "$TRAIN_HOME/convolution_1_as_is.log" | cut -c1-160)"
  say "convolution_test without_ld_library_path failed: $(tail -n 1 "$TRAIN_HOME/convolution_2_without_ld_library_path.log" | cut -c1-160)"
  say "convolution_test with_the_libraries_of_pytorch passed: $(tail -n 1 "$TRAIN_HOME/convolution_3_with_the_libraries_of_pytorch.log")"
else
  say "convolution_test as_is failed: $(tail -n 1 "$TRAIN_HOME/convolution_1_as_is.log" | cut -c1-160)"
  say "convolution_test without_ld_library_path failed: $(tail -n 1 "$TRAIN_HOME/convolution_2_without_ld_library_path.log" | cut -c1-160)"
  fail "convolution_test_failed_in_every_environment $(tail -n 1 "$TRAIN_HOME/convolution_3_with_the_libraries_of_pytorch.log" 2> /dev/null | cut -c1-160)"
fi
say "setup_done seconds $(seconds_so_far)"
