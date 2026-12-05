#!/usr/bin/env bash
# Host side, after run_all_sessions_expert_depth.sh: reruns only the depth-cascade runs that failed (before the
# fix of resloop.py that accepts two engines at the same resolution) in the same three session folders.
# run_session_expert_depth.sh skips the runs that finished. Session 1 includes the accuracy run.
# CONTAINER_DIR is the folder of these scripts inside the container (default /workspace/jetson).
cd "$(dirname "$0")" || exit 1
D=${CONTAINER_DIR:-/workspace/jetson}
until grep -q HOST_EXTRA_DONE host_state_expert_depth.log 2>/dev/null; do sleep 30; done
sleep 120
for n in 1 2 3; do
  ev=""; [ $n -gt 1 ] && ev="SKIP_EVAL=1 "
  printf 'cd %s && RESULTS_DIR=results_expert_depth_s%s %sbash run_session_expert_depth.sh\nexit\n' "$D" $n "$ev" > rep_s$n.cmd
  echo "$(date +%F_%T) pre_repair_s$n" >> host_state_expert_depth.log
  script -qfc lpcv /dev/null < rep_s$n.cmd > rep_s${n}_host.log 2>&1
  echo "$(date +%F_%T) post_repair_s$n" >> host_state_expert_depth.log
  [ $n -lt 3 ] && sleep 120
done
echo HOST_REPAIR_DONE >> host_state_expert_depth.log
