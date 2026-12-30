# sheetgo2.sh S UM NAME VOLUME ZLO ZHI: when the laying of all slabs and both two-slab layings have their geocheck: the pair test at the heights set beforehand (sheetpair.sh), the steps within sheets (sheetsteps.py, each two-slab laying on the other and both on the whole laying), then, when the sheets are cut, the fibres on the sheets' own ground (sheetfib.sh)
S=$1; UM=$2; N=$3; V=$4; A=$5; B=$6; cd /root; . /root/env.sh; until [ -e /root/$S/lay/geo.done ] && [ -e /root/${S}tm/lay/geo.done ] && [ -e /root/${S}tp/lay/geo.done ]; do sleep 5; done; sleep 2
bash pkg/sheetpair.sh $S $UM $N $V $A $B /root/$S/umb0.txt $S ${S}tm ${S}tp && echo "OPENTEST PAIR $S ENDS"
until [ -e /root/$S/sheets/sheets.tsv ] && [ -e /root/${S}tm/sheets/sheets.tsv ] && [ -e /root/${S}tp/sheets/sheets.tsv ]; do sleep 5; done; sleep 3
for p in "${S}tp ${S}tm" "${S}tm ${S}tp" "${S}tp $S" "${S}tm $S"; do set -- $p; echo "== steps of $1 on $2"; python3 -W ignore pkg/sheetsteps.py $1 $2 /root/$S/umb0.txt $UM | cut -c1-300; done
bash pkg/sheetfib.sh $S 16 $UM; echo "GOAFTER $S ENDS"
