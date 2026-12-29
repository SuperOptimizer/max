# shards.sh SCROLL VOLUME LIST: on the machine: the shards of a scan named in LIST (path in the volume, bytes) and its zarr.json, sizes checked, into /root/lab/ct/VOLUME
export U=https://dl.ash2txt.org/community-uploads/forrest/volcomp/$1/volumes/$2 D=/root/lab/ct/$2; L=$3
get() { s=$1 d=$D/$2; [ "$(stat -c %s "$d" 2>/dev/null)" = "$s" ] && return; mkdir -p "$(dirname "$d")"; curl -sf --retry 8 --retry-all-errors -o "$d.part" "$U/$2"; [ "$(stat -c %s "$d.part" 2>/dev/null)" = "$s" ] && mv "$d.part" "$d" || echo "BAD $2"; }
export -f get; for l in $(cut -d/ -f1 $L | sort -u); do mkdir -p $D/$l; curl -sf --retry 8 -o $D/$l/zarr.json $U/$l/zarr.json || echo "BAD $l/zarr.json"; done
awk -F'\t' '$1 ~ /\/c\// && $2 ~ /^[0-9]+$/ { print $2, $1 }' $L | xargs -P 24 -L 1 bash -c 'get $0 $1'; echo "$1 ended $(date +%T): $(find $D -type f ! -name '*.part' | wc -l) files of $(grep -c /c/ $L) and zarr.json, $(du -sm $D | cut -f1) MB"
