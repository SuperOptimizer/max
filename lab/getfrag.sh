cd $HOME/labels; P=.venv/Scripts/python.exe; free() { df -k --output=avail /c | tail -1; }
# fragments in order; each one's pieces go once it is resampled. Stops under 65 GB free
for t in "frag3 Frag3/PHercParis1Fr34" "frag1 Frag1/PHercParis2Fr47" "frag4 Frag4/PHercParis1Fr39" "frag2 Frag2/PHercParis2Fr143"; do set -- $t
  [ -s dl/frag/$1/done ] && continue
  [ $(free) -gt 80000000 ] || { echo "STOP: under 80 GB free before $1"; exit 1; }
  $P tools/fragvol.py dl/frag/$1 https://dl.ash2txt.org/fragments/$2.volpkg/volumes_zarr/54keV_3.24um_.zarr dl/frag/cache-$1 6 & J=$!
  while kill -0 $J 2>/dev/null; do sleep 15; [ $(free) -gt 65000000 ] || { echo "STOP: under 65 GB free"; powershell -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'fragvol.py' -and \$_.Name -eq 'python.exe'} | % { Stop-Process -Id \$_.ProcessId -Force }"; exit 1; }; done
  wait $J && { echo ok > dl/frag/$1/done; rm -r dl/frag/cache-$1; echo "$1 done, free KB $(free)"; } || { echo "$1 FAILED"; exit 1; }
done
