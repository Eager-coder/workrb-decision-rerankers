#!/bin/zsh
# Print GPU-server progress every 5 minutes (no model calls). Stop with Ctrl-C.
# Usage: zsh src/watch_gpu.sh [log name on the server, default run_m2.log]
LOG=${1:-run_m2.log}
RATE=1.74            # $/h, l40s-48gb.1x (SPEND.md)
START="2026-12-10 00:24"
while true; do
  clear
  now=$(date +%s); t0=$(date -j -f "%Y-%m-%d %H:%M" "$START" +%s)
  hours=$(echo "scale=2; ($now - $t0)/3600" | bc)
  echo "$(date '+%H:%M:%S')  GPU running ${hours} h  ~\$$(echo "scale=2; $hours*$RATE" | bc)  (log: $LOG)"
  echo "-----------------------------------------------------------------"
  ssh -n -o BatchMode=yes -o ConnectTimeout=20 art3-l40s "
    grep -E '^===|^\{' ~/up/$LOG | python3 -c '
import sys, json
for l in sys.stdin:
    l = l.strip()
    if l.startswith(\"{\"):
        try:
            d = json.loads(l)
            print(\"   done  %s/%s  %d checks  %.0f/s  %.1f min\" % (d[\"scorer\"], d[\"format\"], d[\"pairs\"], d[\"pairs_per_s\"], d[\"inference_s\"] / 60))
        except Exception:
            pass
    else:
        print(l)
'
    echo; echo -n 'now: '; tail -1 ~/up/$LOG | cut -c1-90
    echo -n 'GPU: '; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
    grep -q 'M2_DONE\|M3_DONE' ~/up/$LOG && echo '*** FINISHED ***'; true
  " 2>/dev/null || echo "(server not reachable — stopped or network issue)"
  sleep 300
done
