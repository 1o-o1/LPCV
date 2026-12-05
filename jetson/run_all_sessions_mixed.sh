#!/usr/bin/env bash
# Host side: waits for a running container session (session 1 of run_session_vit_tiny_176_224.sh) to end, then runs
# INT8 session 1, the board-accuracy fill (run_fill_accuracy.sh), and sessions 2 and 3 of the ViT-Ti/16 176 and 224 px engines with extended distillation
# and of INT8, with 2-minute gaps.
# CONTAINER_DIR is the folder of these scripts inside the container (default /workspace/jetson).
cd "$(dirname "$0")" || exit 1
D=${CONTAINER_DIR:-/workspace/jetson}
state() { echo "$(date +%F_%T) $1 users=$(who | wc -l) containers=$(docker ps -q | wc -l) load=$(cut -d' ' -f1-3 /proc/loadavg) mem_avail_mb=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" >> host_state_mix.log; }
while pgrep -u "$(id -u)" -x script > /dev/null; do sleep 20; done
state post_new_s1_seen; sleep 120
run() { state pre_$1; script -qfc lpcv /dev/null < $1.cmd > $1_host.log 2>&1; state post_$1; }
printf 'cd %s && RESULTS_DIR=results_int8_s1 bash run_session_int8.sh\nexit\n' "$D" > int8_s1.cmd
printf 'cd %s && bash run_fill_accuracy.sh\nexit\n' "$D" > fill.cmd
for n in 2 3; do
  printf 'cd %s && RESULTS_DIR=results_vit_tiny_176_224_s%s SKIP_EVAL=1 bash run_session_vit_tiny_176_224.sh\nexit\n' "$D" $n > new_s$n.cmd
  printf 'cd %s && RESULTS_DIR=results_int8_s%s SKIP_EVAL=1 bash run_session_int8.sh\nexit\n' "$D" $n > int8_s$n.cmd
done
run int8_s1; run fill; sleep 120
run new_s2; sleep 120; run int8_s2; sleep 120
run new_s3; sleep 120; run int8_s3
echo HOST_ALL_DONE >> host_state_mix.log
