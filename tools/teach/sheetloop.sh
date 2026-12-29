#!/bin/sh
# sheetloop.sh LAYERS OUT NETS SHEET...: sheetnets.py in slices under the laptop GPU's lock, until all is done
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
W=$HM/win
while :; do $W/mcc/bin/flock.exe $W/gpu.lock .venv/Scripts/python.exe -W ignore tools/teach/sheetnets.py "$@"; r=$?; [ $r = 3 ] || exit $r; sleep 5; done
