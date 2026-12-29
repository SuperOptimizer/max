"""faultlist.py: the lists for training, from pts/ and deep/ (folder list/)
false-on-NET.tsv: places of .1 mm2 or more where all three teachers call the sheet blank and our net says ink within 3 layers (28 um) of it
false-off-NET.tsv: the same, ink only 4 to 7 layers off the sheet (38 to 66 um)
missed-NET.tsv: all three teachers sure of ink, our net under .2 in all layers -6..6
windows.tsv: a line for each window of 2.46 mm: its middle and the mm2 of each kind
z y x: voxels of the scan's finest level, at the place itself (for false ink: in the layer where our net is strongest)"""
import glob,os,numpy as np,scipy.ndimage as ndi
SC={}
for l in open('windows.tsv'): f=l.rstrip().split('\t'); SC[f"{f[1]}.{f[0]}"]=f
os.makedirs('list',exist_ok=True); F={}
for n in ('n24','n96'):
    for t in ('false-on','false-off','missed'): F[n,t]=open(f'list/{t}-{n}.tsv','w',newline='\n'); F[n,t].write('scan\tz\ty\tx\tmm2\tours\tlayer\tv3\tv4\tstudio\thand_blank\thand_ink\twindow\n')
R=[]
for f in sorted(glob.glob('deep/*.npz')):
    k=os.path.basename(f)[:-4]; z=np.load(f'pts/{k}.npz'); d=np.load(f); g=SC[k]; um=float(g[3]); fine=um<4; us=4*um if fine else um; a=z['mm'].astype(float)**2; tb=(z['v3']<.28)&(z['v4']<.28)&(z['st']<.21); ti=(z['v3']>.70)&(z['v4']>.57)&(z['st']>.85); r=[a[tb].sum(),a[ti].sum()]; top=0
    for n in ('n24','n96'):
        if n not in d.files: r+=[np.nan]*3; continue
        L=d[n].astype(np.float32); L=np.where(L>0,1/(1+np.exp(-(L-128)/16)),0); M=np.concatenate([L[:1],(L[:-2]+L[1:-1]+L[2:])/3,L[-1:]]); on=M[4:11].max(0); off=M[[0,1,2,3,11,12,13,14]].max(0); al=M[1:14].max(0); K={'false-on':tb&(on>=.5),'false-off':tb&(on<.5)&(off>=.5),'missed':ti&(al<.2)}
        for t,m in K.items():
            r.append(a[m].sum()); top=max(top,r[-1]); lay=(M[4:11].argmax(0)-3) if t=='false-on' else M.argmax(0)-7
            for s in np.unique(z['sheet'][m]):
                q=np.flatnonzero(m&(z['sheet']==s)); ij=z['ij'][q].astype(int); o=ij.min(0); G=np.zeros(ij.max(0)-o+1,int); G[tuple((ij-o).T)]=q+1; B,c=ndi.label(G>0,np.ones((3,3)))
                for i in range(1,c+1):
                    p=G[B==i]-1; A=float(a[p].sum())
                    if A<.1: continue
                    e=z['pos'][p]; b=p[np.linalg.norm(e-e.mean(0),axis=1).argmin()]; ly=int(np.median(lay[p])) if t!='missed' else 0; c_=z['pos'][b]+d['normal'][b]*ly*9.6/us; c_=c_*4+1.5 if fine else c_; h=z['hand'][p]
                    F[n,t].write('\t'.join([g[2],*('%.0f'%v for v in c_),'%.2f'%A,'%.2f'%{'false-on':on,'false-off':off,'missed':al}[t][p].mean(),str(ly),*('%.2f'%z[u][p].mean() for u in ('v3','v4','st')),'%.2f'%(h==1).mean(),'%.2f'%(h==2).mean(),k])+'\n')
    c=np.array(g[4:7],float); c=c*4+1.5 if fine else c; R.append((top,'\t'.join([g[2],*('%.0f'%v for v in c),*('-' if v!=v else '%.2f'%v for v in r),k])))
with open('list/windows.tsv','w',newline='\n') as o:
    o.write('scan\tz\ty\tx\tsure_blank\tsure_ink\tfalse_on_n24\tfalse_off_n24\tmissed_n24\tfalse_on_n96\tfalse_off_n96\tmissed_n96\twindow\n'); o.writelines(l+'\n' for _,l in sorted(R,key=lambda v:-v[0]))
for v in F.values(): v.close()
for v in sorted(os.listdir('list')): print(v,sum(1 for _ in open('list/'+v))-1)
