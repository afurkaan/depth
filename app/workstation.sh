#!/bin/bash
# Run the app on a computer with NVIDIA cards and look at it from another computer.
#
#   app/workstation.sh start      start in the background; it keeps running after you log out
#   app/workstation.sh status     is it running, and which detectors are ready?
#   app/workstation.sh stop
#
# The page is served to this computer only. On the other computer, open a tunnel and keep it open:
#   ssh -N -L 8000:localhost:8000 <user>@<workstation>          (add -p <port> if ssh does not use port 22)
# and open http://localhost:8000 there.
#
# Settings, all optional:   PORT=8000   CARDS=1,0   PYTHON=.venv/bin/python
#   CARDS   nvidia-smi numbers of the cards to use. The first one carries the larger models and works longer, so put the
#           better cooled card first. With one card: CARDS=0.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
port=${PORT:-8000}; log=logs/app.log; pid_file=logs/app.pid
running() { [ -s "$pid_file" ] && ps -o args= -p "$(cat "$pid_file")" 2>/dev/null | grep -q "app/server.py"; }

case "${1:-}" in
start)
  if running; then echo "already running (pid $(cat "$pid_file")): http://localhost:$port"; exit 0; fi
  python=${PYTHON:-.venv/bin/python}
  [ -x "$python" ] || [ ! -x ~/.venvs/depth-app/bin/python ] || python=~/.venvs/depth-app/bin/python
  [ -x "$python" ] || { echo "no Python at $python: see README, or set PYTHON"; exit 1; }
  count=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
  cards=${CARDS:-$([ "$count" -gt 1 ] && echo 1,0 || echo 0)}
  busy=$(nvidia-smi --id="$cards" --query-compute-apps=pid,used_memory,process_name --format=csv,noheader 2>/dev/null)
  if [ -n "$busy" ] && [ "${2:-}" != --share ]; then
    echo "A card is in use:"; echo "$busy"; echo "Stop that job, choose another card with CARDS, or use: $0 start --share"; exit 1
  fi
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$cards setsid nohup "$python" app/server.py --port "$port" > "$log" 2>&1 < /dev/null &
  echo $! > "$pid_file"; sleep 3
  if running; then echo "started (pid $(cat "$pid_file")), log $log. Loading takes about three minutes: http://localhost:$port"
  else echo "it did not start:"; tail -n 15 "$log"; exit 1; fi ;;
status)
  running || { echo "not running"; exit 1; }
  echo "running (pid $(cat "$pid_file")): http://localhost:$port"
  curl -s "http://localhost:$port/api/models" | python3 -c '
import json, sys
states = {}
for name, d in json.load(sys.stdin)["detectors"].items(): states.setdefault(d["state"], []).append(name)
for state, names in states.items(): print(f"  {state}: " + ", ".join(names))' ;;
stop)
  if running; then
    pid=$(cat "$pid_file"); kill -TERM -- "-$pid"                     # the whole group: MAGRET starts llama-server
    for _ in $(seq 20); do running || break; sleep .5; done
    running && kill -KILL -- "-$pid"
    echo stopped
  else echo "not running"; fi
  rm -f "$pid_file" ;;
*) sed -n '2,14p' "$0"; exit 2 ;;
esac
