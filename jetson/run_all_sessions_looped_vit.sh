#!/usr/bin/env bash
# Host side: three separate container sessions of run_session_looped_vit.sh, 5 minutes apart. Start detached:
#   (setsid nohup bash run_all_sessions_looped_vit.sh > run_all_sessions_looped_vit.log 2>&1 &)
# LOOP_TH is the threshold of the 176 -> 224 px chain (default 0.71, the value of the sessions of 2026-12-04).
# CONTAINER_DIR is the folder of these scripts inside the container (default /workspace/jetson).
cd "$(dirname "$0")" || exit 1
D=${CONTAINER_DIR:-/workspace/jetson}
TH=${LOOP_TH:-0.71}
state() { echo "$(date +%F_%T) $1 users=$(who | wc -l) containers=$(docker ps -q | wc -l) load=$(cut -d' ' -f1-3 /proc/loadavg) mem_avail_mb=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" >> host_state_looped_vit.log; }
printf 'cd %s && RESULTS_DIR=results_looped_vit_s1 LOOP_TH=%s bash run_session_looped_vit.sh\nexit\n' "$D" "$TH" > c1.cmd
printf 'cd %s && RESULTS_DIR=results_looped_vit_s2 SKIP_EVAL=1 LOOP_TH=%s bash run_session_looped_vit.sh\nexit\n' "$D" "$TH" > c2.cmd
printf 'cd %s && RESULTS_DIR=results_looped_vit_s3 SKIP_EVAL=1 LOOP_TH=%s bash run_session_looped_vit.sh\nexit\n' "$D" "$TH" > c3.cmd
for n in 1 2 3; do
  state pre_s$n
  script -qfc lpcv /dev/null < c$n.cmd > c${n}_host.log 2>&1
  state post_s$n
  [ $n -lt 3 ] && sleep 300
done
echo HOST_ALL_DONE >> host_state_looped_vit.log
