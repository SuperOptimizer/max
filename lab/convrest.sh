# convrest.sh: the allowed HercuLabels sets not converted before (2026-12-24)
cd $HOME/labels; L="nice .venv/Scripts/python.exe -W ignore tools/labels3d.py"; A=dl/ct
$L set3/pherc1667-orgval-e.zarr 9269,3808,3808 organisers_2um_pherc1667_validation --not 20251212185248 --edge $A/20251217075048-2.399um-0.2m-78keV-masked.zarr/2
$L set3/pherc0846b-wsmv3-e.zarr 13926,7859,7859 pherc0846b_wsmv3_hand --edge $A/20250804142305-9.362um-1.2m-113keV-masked.zarr/0 --rim .08
$L set3/pherc0358-siteb-e.zarr 14744,7783,7783 pherc0358_siteB_X5c --zmax 9317 --edge $A/20250821151737-9.362um-1.2m-113keV-masked.zarr/0 --rim .08
$L set3/pherc0306b-demeij.zarr 15898,8849,8849 pherc0306b_demeij_w040 --rim .08
