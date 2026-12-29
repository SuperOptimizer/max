#!/bin/bash
# solvebench.sh FOLDER PRICE [AT_A_TIME ..]: is this a good machine for counting turns? One slab's solve (PHerc0490A, slab -14), several at a time, as in the real work.
# FOLDER holds x14.g and x14.s (store: bench/solve), PRICE is the fixed price an hour, the program is $UWK (default /root/bin/uwk). Two minutes on a good machine.
cd "$1" || exit 1; P=$2; shift 2; UWK=${UWK:-/root/bin/uwk}; c=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null))
n=$(nproc); set -- $(echo "$c" | awk '{print $1,$2}') -- "$@"; [ "${1:-max}" = max ] || [ "${1:--1}" -le 0 ] || n=$(($1 / $2)); while [ "$1" != -- ]; do shift; done; shift; [ $# -gt 0 ] || set -- 1 4 8
echo "$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2), $n of $(nproc) threads, load $(cut -d' ' -f1 /proc/loadavg)"
for k in "$@"; do
    for i in $(seq "$k"); do mkdir -p b$i; ln -sf ../x14.g b$i/-14.g; ln -sf ../x14.s b$i/-14.s; done; s=$(date +%s%N)
    for i in $(seq "$k"); do (cd b$i && UW_THREADS=12 nice "$UWK" solve -14.g -14.n --slot -14.s --sect 128,32,8 --all 0 > log 2>&1) & done; wait; e=$(date +%s%N)
    for i in $(seq "$k"); do sha256sum < b$i/-14.n; done | sort -u | grep -v '^f7d27baa9f65' && echo "ANOTHER RESULT"
    awk -v k="$k" -v t=$((e - s)) -v p="$P" 'BEGIN{t /= 1e9; printf "%d at a time: %.0f s, %.0f solves an hour, %.0f for a dollar\n", k, t, k * 3600 / t, k * 3600 / t / p}'
    for i in $(seq "$k"); do rm -f b$i/log b$i/-14.g b$i/-14.s b$i/-14.n; rmdir b$i; done
done
