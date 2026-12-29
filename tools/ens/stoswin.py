"""stoswin.py OUT.lst N PIECES.tsv ..: N windows on the team's scribble labels (stosset.py) for the mixed part, cubes of 1024 voxels of 2.4 um at the scan's own voxels, for that is where the lines were drawn; PHerc0500P2, whose 2.2 um scan has no copy at q 1 and wants a bigger box than the card holds, at its level 2
The papyri get QUOTA of the list (near the weights the team trained stos with, the small ones a little more), spread evenly over it; within one, two windows of three on cubes that hold ink, each cube once before one comes again, set off by up to 200 voxels at random. No window ends over its scan's bar (BARS: reserved.tsv,judge-thirds.tsv)"""
import sys,os,random; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import passes; BZ=passes.bars(os.environ["BARS"].split(","))
QUOTA={"PHerc1667":.35,"PHerc0139":.30,"PHercParis4":.20,"PHerc0814":.06,"PHerc0009B":.05,"PHerc0500P2":.04}; F="-fast-q1-c64-v0.3.2.vcd3d.zarr/0"; S="/root/scans/"
SCAN={"PHerc1667":("20251217075048-2.399um-0.2m-78keV-masked"+F,2.399),"PHerc0139":("20260102150214-2.399um-0.2m-78keV-masked"+F,2.399),"PHercParis4":("20260411134726-2.400um-0.2m-78keV-masked"+F,2.4),"PHerc0814":("20260309142202-2.399um-0.2m-78keV-masked"+F,2.399),"PHerc0009B":("20250820154339-2.401um-0.3m-77keV-masked"+F,2.401),"PHerc0500P2":("20250526151718-2.215um-0.4m-111keV-masked.zarr/2",2.215)}
o,n=sys.argv[1],int(sys.argv[2]); R=random.Random(29); P={}
for f in sys.argv[3:]:
    for l in open(f): s,z,y,x,i,b=l.split(); P.setdefault(s,[[],[]])[int(i)==0].append((tuple(map(int,(z,y,x))),int(i),int(b)))
L=[]
for s,(I,B) in P.items():
    B=[b for b in B if b[2]>=20000]; [R.shuffle(v) for v in (I,B)]; m=max(round(n*QUOTA[s]),1); c,um=SCAN[s]; W=[]; top=BZ[c[:14]]; I,B=([b for b in v if b[0][0]+(1024*2.4/um)/2+200<=top] for v in (I,B))
    while len(W)<m:
        i=len(W); v=I if I and (i%3<2 or not B) else B; w,k=v[(i-i//3 if v is I and B else i//3 if B else i)%len(v)],0; q=[t+R.randint(-200,200) for t in w[0]]
        if c.endswith("/2"): side=int(-(-1024*2.4/(um*4)//1)+23)//16*16+64; a=[max(round(((t-1.5)/4-side/2)/2)*2,0) for t in q]; W.append("%d %d %d %d %s%s - %g /root/lab/set/stos-%s.zarr 4 0 0 1.5 0 4 0 1.5 0 0 4 1.5"%(*a,side,S,c,um*4,s))
        else: side=1104; a=[max(round((t-side/2)/2)*2,0) for t in q]; W.append("%d %d %d %d %s%s - %g /root/lab/set/stos-%s.zarr 1 0 0 0 0 1 0 0 0 0 1 0"%(*a,side,S,c,um,s))
    L+=[((i+R.random())/m,w) for i,w in enumerate(W)]; print(f"{s}: {len(I)} cubes with ink, {len(B)} with blank alone; {m} windows")
L.sort(); open(o,"w",newline="\n").writelines(w+"\n" for _,w in L); print(len(L),"windows")
