#!/bin/zsh
# Print GPU-server progress every 5 minutes (no model calls). Stop with Ctrl-C.
# Usage: zsh src/watch_gpu.sh [host:log ...]   default: art3-l40s:m3_A.log art3-l40s-b:m3_B.log
if (( $# )); then TARGETS=("$@"); else TARGETS=(art3-l40s:m3_A.log art3-l40s-b:m3_B.log); fi
while true; do
  clear
  echo "$(date '+%H:%M:%S')   (refreshes every 5 min; costs: see SPEND.md)"
  for t in $TARGETS; do
    H=${t%%:*}; LOG=${t#*:}
    echo "================ $H  ($LOG)"
    ssh -n -o BatchMode=yes -o ConnectTimeout=20 $H "
      grep -E '^===|^\{|RECHECK|M3_DONE|Traceback' ~/up/$LOG | python3 -c '
import sys, json
for l in sys.stdin:
    l = l.strip()
    if l.startswith(\"{\"):
        try:
            d = json.loads(l)
            if \"pairs\" in d:
                print(\"   done  %d checks  %.0f/s  %.1f min\" % (d[\"pairs\"], d[\"pairs_per_s\"], d[\"inference_s\"] / 60))
        except Exception:
            pass
    else:
        print(l)
'
      echo -n 'now: '; tail -1 ~/up/$LOG | cut -c1-90
      echo -n 'GPU: '; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
      grep -q 'M2_DONE\|M3_DONE' ~/up/$LOG && echo '*** FINISHED ***'; true
    " 2>/dev/null || echo "(not reachable — stopped, or network issue)"
  done
  sleep 300
done
