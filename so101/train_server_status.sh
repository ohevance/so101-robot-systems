#!/usr/bin/env bash
# 학습 서버에서 도는 스크립트입니다(본인 데스크톱의 so101_train_run.sh status 가 보내 실행합니다). 읽기만 합니다.
# 쓰는 법(서버에서): bash train_server_status.sh <학습 이름>
# 학습 기록에는 진행 막대가 줄바꿈 없이(줄 되돌림 글자로) 섞여 있고, 기록 줄은 막대 바로 뒤에 붙어 찍힙니다.
# 그래서 막대와 기록 줄을 먼저 한 줄씩으로 갈라 놓고 읽습니다.
job_name="$1"
cd "$HOME/so101_train" || exit 1
log_file="$job_name.log"
clean_log() { tr '\r' '\n' < "$log_file" | sed 's/step\/s\]/&\n/g'; }
echo "STARTED $(cat "$job_name.started" 2> /dev/null)"
echo "STEPS $(cat "$job_name.steps" 2> /dev/null)"
echo "NOW $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
if grep -a -q lerobot-train "/proc/$(cat "$job_name.pid" 2> /dev/null)/cmdline" 2> /dev/null; then echo "RUNNING yes"; else echo "RUNNING no"; fi
echo "LOGLINES $(clean_log | grep -a -c ' step:')"
echo "FIRST $(clean_log | grep -a ' step:' | head -n 1)"
echo "LAST $(clean_log | grep -a ' step:' | tail -n 1)"
echo "BAR $(clean_log | grep -a 'step/s\]$' | tail -n 1)"
echo "LOSSES $(clean_log | grep -a ' step:' | sed -n 's/.* loss:\([^ ]*\).*/\1/p' | tr '\n' ' ')"
echo "CHECKPOINTS $(ls "$job_name/checkpoints" 2> /dev/null | grep -E '^[0-9]+$' | tr '\n' ' ')"
echo "GPU $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | head -n 1)"
echo "GPUMAX $(sort -n "$job_name.gpu_memory.log" 2> /dev/null | tail -n 1)"
echo "EXCLUDED $(cat "$job_name.left_out" 2> /dev/null)"
echo "TAIL"
clean_log | grep -a -v 'step/s\]$' | grep -a -v '^[[:space:]]*$' | tail -n 4
