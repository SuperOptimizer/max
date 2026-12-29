#!/bin/sh
# freestore2.sh OUT JOB=FOLDER ..: every 30 minutes the finished results of these jobs that are public by now are compared with the store (storecheck.py) and added to OUT; ends after 8 h
cd ~/inkgen/atlas; O=$1; shift
for k in $(seq 1 16); do rm -f "${O:?}.left"
 venv/Scripts/python.exe -u strips/storecheck.py "$O" "$@" >> strips/freestore2.log 2>&1
 echo "$(date -u +%H:%M) list has $(wc -l < "$O") results" >> strips/freestore2.log
 sleep 1800; done
