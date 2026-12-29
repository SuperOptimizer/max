"""wallnote.py ID...: a strip that was read before the scan's own wall was marked on it: the unwrap's wall.npz goes beside the ink maps (strips/ID/up/live) and the README there gets a paragraph with its area, after the state. Sends nothing. way.py keeps the paragraph (strips/ID/WALL.txt) when it writes the README anew."""
import sys,os,shutil,urllib.request,numpy as np
H=os.path.expanduser("~").replace(chr(92),"/"); os.chdir(H+"/inkgen/atlas"); sys.path.insert(0,H+"/max-wt/atlas/tools/atlas/way")
def put(s,t):   # the paragraph t after the line that begins with State:
    if "**On the scan's own wall.**" in s: return s
    L=s.split("\n"); k=[n for n,l in enumerate(L) if l.startswith("State:")]; assert len(k)==1; return "\n".join(L[:k[0]+1]+["",t]+L[k[0]+1:])
def note(i):
    import way; J=way.spec(i); f=f"strips/{i}/wall.npz"; os.path.exists(f) or way.get(J["url"]+"/wall.npz",f); w=np.load(f,allow_pickle=False)["wall"]>0; g=f"new/{i}/s.g.u8"; assert os.path.getsize(g)==w.size
    a=np.memmap(g,"u1","r",shape=w.shape)>1; cm=(8e-4*J["um"])**2; n=float((w&a).sum()*cm); p=100*n/float(a.sum()*cm)
    F="wall-RESERVED-ground.npz" if J["R"] else "wall.npz"   # (pub.py: a reserved part's files say so)
    t=f"**On the scan's own wall.** {n:.0f} cm2 of the ground read here ({p:.1f} %) are no papyrus but the thin shell that the scan's mask left round the scroll. It was found after the nets had read it. What the maps"+("" if J["R"] or J["nolabels"] else " and the label volumes")+f" say there, ink or no ink, is worth nothing: leave it out. `{F}` marks these places, a node of the unwrap's map a value (1: wall)."
    open(f"strips/{i}/WALL.txt","w",encoding="utf8",newline="\n").write(t); s=urllib.request.urlopen(way.W+J["maps"]+"/README.md",timeout=60).read().decode("utf8"); s=put(s,t)
    os.makedirs(f"strips/{i}/up/live",exist_ok=True); [open(f"strips/{i}/{d}/README.md","w",encoding="utf8",newline="\n").write(s) for d in ("live","up/live")]; shutil.copy(f,f"strips/{i}/up/live/{F}"); print(i,"%.1f cm2, %.2f %%"%(n,p),J["maps"],flush=True)
if __name__=="__main__": [note(i) for i in sys.argv[1:]]
