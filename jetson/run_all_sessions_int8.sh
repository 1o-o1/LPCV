#!/usr/bin/env bash
# Host side: three separate container sessions of run_session_int8.sh, 5 minutes apart.
# Set the INT8 stems in the editable block of run_session_int8.sh first: the container does not see host variables.
# Session 1 also runs the accuracy evaluations. Sessions 2 and 3 repeat latency and energy only. Start detached:
#   (setsid nohup bash run_all_sessions_int8.sh > run_all_sessions_int8.log 2>&1 &)
# CONTAINER_DIR is the folder of these scripts inside the container (default /workspace/jetson).
cd "$(dirname "$0")" || exit 1
D=${CONTAINER_DIR:-/workspace/jetson}
state() { echo "$(date +%F_%T) $1 users=$(who | wc -l) containers=$(docker ps -q | wc -l) load=$(cut -d' ' -f1-3 /proc/loadavg) mem_avail_mb=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" >> host_state.log; }
printf 'cd %s && RESULTS_DIR=results_int8_s1 bash run_session_int8.sh\nexit\n' "$D" > int8_s1.cmd
printf 'cd %s && RESULTS_DIR=results_int8_s2 SKIP_EVAL=1 bash run_session_int8.sh\nexit\n' "$D" > int8_s2.cmd
printf 'cd %s && RESULTS_DIR=results_int8_s3 SKIP_EVAL=1 bash run_session_int8.sh\nexit\n' "$D" > int8_s3.cmd
for n in 1 2 3; do
  state pre_int8_s$n
  script -qfc lpcv /dev/null < int8_s$n.cmd > int8_s${n}_host.log 2>&1
  state post_int8_s$n
  [ $n -lt 3 ] && sleep 300
done
echo HOST_INT8_DONE >> host_state.log
