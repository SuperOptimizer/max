# on a machine: getmaps.sh DIR BASE < names: public map files (parquet) into DIR, 8 at a time
mkdir -p "$1"; sed 's/$/.parquet/' | xargs -P 8 -I{} curl -sf --retry 5 -o "$1/{}" "$2/{}"; ls "$1" | wc -l; du -sh "$1"
