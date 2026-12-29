The way from a laid strip to ink pictures, a search and a list of columns (docs/labels.md). Work folder ~/inkgen/atlas: strips/ID and new/ID; the programs run from there, copied to strips/ (airt.py to new/).
way.py in ID STOP | follow ID JOB | outer ID CM,..   the way itself; the head of the file says what each does
published.py, upcount.py, compare.py, pair.py, rowst.py   the organisers' own surfaces and ink maps of the same scroll laid on our strip: do both count the same turns, do both mark the same places; one piece of both over each other
sidecheck.py     is the side called "core" the inner face: by the centre line and, without it, by the direction of the fibres
search1.py, nextturn.py, colsD.py   rows and shapes as a search for writing
cols.py, sheets2.py, edges.py, step   columns marked by eye: their list, sheets, edges
fine.py          a piece of a strip at 2.4 um a voxel on a rented card, read by the organisers' canonical net
remote.py        maps and volumes from the store straight to ash2txt by a rented machine
whole8.py, grades.py, pics.py, piece.py, win.py, getspot.py, pdone.py, twoscan.py, airt.py   parts
*.tpl, extra.json   the READMEs of the public folders and what is known of each scroll
clear.py ID [N]        the clearest places of a strip: windows of 20 x 15 mm by the length of thin, clear strokes on clean ground; SIDE=outer: the control
sheet.py ID OUT cm:row,..   such places side by side as one picture (SIDE=outer too)
variants.py make|look ID JOB   places of a strip read in other ways (surface moved in or out, another scan, flips, half steps): boxes for the cards on one common strip, and the maps laid back on the strip's own raster
clearrow.py ID LEFTCM RIGHTCM SCALE OUT   the same strokes, and how well their heights fall on lines of one step; other steps are the control
From a laid strip to a running ink list, by itself (28 December 2026):
  laid.sh       runs day and night; a line in win/spot/in/laid.tsv (ID, tab, the strip's public folder) goes to lay.sh once; strips/laid.done says what became of it
  lay.sh        ID ADDRESS STOP [RANK]: way.py in (plan, held-out places, box files), job.py, way.py follow; one strip at a time
  job.py        ID STOP [RANK] [go]: the rented job after PHerc0191's: TOP, SCAN, stop at 1.45 times $.00005 a piece and $.0017 a chunk; refuses private scrolls, reserved boxes in an open list, a contest strip without its slab, packages that were not looked at
  joblinks.py   links of a job's new results from spot.py's list, seconds instead of minutes
  remote.py     finished boxes from the store to ash2txt over a verified machine; BACK=1 begins at the other end, so two runs share the work (4 connections 5 MB/s, 14 about 30)
  judgechk.py   a judge list's boxes home and checked: only the slab's z, nothing taught, volumes against maps
  loose.py, even.py   loose sheets side by side as a small strip: even step of 8 voxels, checks, plan, box files
A strip's pictures without the laptop's line (28 December 2026; way.py follow does so while strips/FAR is there):
  far.py        ID [--draw-only]: a verified rented machine fetches the public maps, draws (fardraw.py) and sends the pictures; home come only the small overview and far.json. PHerc0814: 427 maps, 3.2 GB, 7.5 minutes, the overview as the laptop drew it
Loose sheets of a stack of layers (PHerc0608p):
  stackin.py    ID SCROLL VOLUME UM SET: the sheets side by side as one strip, plan, box files; stackfollow.sh brings the maps, stackout.py lays them back sheet by sheet, both faces
The private store: storecheck.py (storechk.py on the machine): are the maps and volumes in finished results the same as their public copies; what passes may go from the store
eta.py          ID:JOB ..: how far each list is, what it will cost, hours left
  farplan.py    ID STOP [--test]: way.py's first step on a verified rented machine, while strips/FARPLAN is there: the map fetched and laid open, the plan, the box files made and sent. At home only the air threshold is measured, on 30 small pieces; 11 MB come home. PHerc0125: the same plan and the same pieces as on the laptop
agree.py        ID [N]: the places on a stack's sheets where the three nets agree best, to look at
mapsgone.py, keepchk.py: local maps, or files kept in the store, against their public copies (hashed there by a rented machine)
Looks at places, all on a laying machine (29 December 2026: no maps or full pictures over the laptop's line, small pictures under 5 MB only):
  clos.py       ID OUT WINDOWS SMEAR: close-ups at full size with a ruler, where one, two or all three nets mark, the nets one by one, the best squares of 2 cm for hand labels
  block.py      OUT NAME CM0:CM1 TOP0:TOP1: a block at twice the size, plain and with the ground's level taken off, each net alone. nearup.py puts such pictures up, readyup.py any folder that lies ready there
  scancut.py    cuts through the scan at places of a strip. reach.py: where on a strip the published hand labels of a scroll lie
  shiftm.py, shift2.py   a strip's whole map at 56 um a pixel; are the columns above a crack those below it, or a turn further on?
  to24.py       a window of a strip carried into a second scan of the same scroll by the published registration, and how far the two scans are apart there (PHerc0841).
  fadecheck.py  map files with rims (tools/atlas/fade.py) against the public ones without: the same ground, the step at the seams before and after
  farov.py      ID ADDRESS OUT: the overview alone, of a strip whose maps are public; it stays on the machine, the small one comes home. ovup.py sends it from there into the unwrap's ink folder
  lay1.py       'command' [machine]: a command of our own there. freestore.sh: results that are public go on the list of what may leave the store
