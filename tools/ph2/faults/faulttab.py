"""faulttab.py [NET n24|n96] : the tables of docs/ink-train.md, "Where our nets and the teachers part", from pts/*.npz (faults.py count), and the two lists false-NET.tsv, missed-NET.tsv"""
import sys,os,glob,collections,numpy as np,scipy.ndimage as ndi
NETS=[a for a in sys.argv[1:] if a[0]=='n'] or ['n24','n96']; SC={}
for l in open('windows.tsv'): f=l.rstrip().split('\t'); SC[f"{f[1]}.{f[0]}"]=f
dif=lambda a,b:np.abs((a-b+90)%180-90)
def back(ij,sh,v,fill=0):
    """points of one sheet as a raster again"""
    o=ij.min(0); g=np.full(ij.max(0)-o+1,fill,np.asarray(v).dtype); g[tuple((ij-o).T)]=v; return g,o
def moved(z,k,e,s,name):
    """share of the points e whose lines run along the scan's, the scan moved by s mm along and across the row"""
    n=t=0
    for sh in np.unique(z['sheet'][e]):
        q=z['sheet']==sh; mm=float(z['mm'][q][0]); d=int(round(s/mm)); A,o=back(z['ij'][q],sh,z['a_ct'][q],np.nan); Cc,_=back(z['ij'][q],sh,z['c_ct'][q],0.); w=q&e&(z['c_'+name]>.3); ij=z['ij'][w]-o; a=z['a_'+name][w]
        for dy,dx in ((0,0),) if s==0 else ((d,0),(-d,0),(0,d),(0,-d)):
            y,x=ij[:,0]+dy,ij[:,1]+dx; u=(y>=0)&(x>=0)&(y<A.shape[0])&(x<A.shape[1]); b,c=A[y[u],x[u]],Cc[y[u],x[u]]; g=np.isfinite(b)&(c>.3); n+=int((dif(a[u][g],b[g])<20).sum()); t+=int(g.sum())
    return n,t
for net in NETS:
    T=collections.defaultdict(lambda:np.zeros(24)); D=collections.defaultdict(lambda:np.zeros(6)); W=collections.defaultdict(list); fl=open(f'false-{net}.tsv','w',newline='\n'); ms=open(f'missed-{net}.tsv','w',newline='\n')
    for f in (fl,ms): f.write('set\tscan\tz\ty\tx\tmm2\tv3\tv4\tstudio\tn24\tn96\thand_ink\thand_blank\n')
    for f in sorted(glob.glob('pts/*.npz')):
        z=dict(np.load(f)); k=os.path.basename(f)[:-4]; s,w=k.rsplit('.',1); a=z['mm'].astype(float)**2; v=z[net]
        if np.isnan(v).all(): continue   # (not read by this net)
        ink=v>=.5; low=v<.2; tb=(z['v3']<.28)&(z['v4']<.28)&(z['st']<.21); ti=(z['v3']>.70)&(z['v4']>.57)&(z['st']>.85); F=ink&tb; Mi=low&ti; h=z['hand']; S=lambda m:float(a[m].sum())
        r=np.zeros(24); r[:12]=S(tb|True),S(tb),S(ti),S(ink),S(F),S(Mi),S(F&(h==1)),S(F&(h==2)),S(Mi&(h==1)),S(Mi&(h==2)),S(tb&(h>0)),S(tb&(h==1)); r[20:24]=S(ti&(h>0)),S(ti&(h==2)),S(ink&(h>0)),S(ink&(h==1))
        for q,(m,nm) in enumerate(((F,net),(ti&ink,net))): r[12+4*q:14+4*q]=moved(z,k,m,0,nm); r[14+4*q:16+4*q]=moved(z,k,m,1.,nm)
        if w[0]=='R': T[s]+=r; T['ALL, by lot']+=r; W[s].append((S(tb),S(F),S(ti),S(Mi)))
        else: T[s+' H']+=r
        if s.split('.')[0] in ('P139r','P9b','P814','P1667'): T['hand labels, all windows']+=r
        if w[0]=='R':
            c=z['c_ct']>.3; an=z['a_ct']
            for d,m in (('along the row',c&((an<30)|(an>150))),('across',c&(np.abs(an-90)<30)),('oblique',c&(((an>=30)&(an<=60))|((an>=120)&(an<=150)))),('no lines',~c)): D[d]+=S(m&tb),S(m&F),S(m&ti),S(m&Mi),S(m),S(m&ink)
        for m,fo in ((F,fl),(Mi,ms)):
            for sh in np.unique(z['sheet'][m]):
                q=np.flatnonzero(m&(z['sheet']==sh)); g,o=back(z['ij'][q],sh,q+1); L,n=ndi.label(g>0,np.ones((3,3)))
                for i in range(1,n+1):
                    p=g[L==i]-1; A=float(a[p].sum())
                    if A<.1: continue
                    c=z['pos'][p]; c=c[np.linalg.norm(c-c.mean(0),axis=1).argmin()]; um=float(SC[k][3]); c=c*4+1.5 if um<4 else c   # (level 2's voxel in level 0's)
                    fo.write('\t'.join([s,SC[k][2],*('%.0f'%x for x in c),'%.2f'%A,*('%.2f'%z[t][p].mean() for t in ('v3','v4','st','n24','n96')),'%.2f'%(h[p]==2).mean(),'%.2f'%(h[p]==1).mean()])+'\n')
    R=lambda x,y:'%.3f'%(x/y) if y>0 else '-'
    print(f'\n{net}: set | windows | ground, blank and ink by the teachers, mm2 | FALSE of blank | MISSED of ink | our ink that is FALSE | FALSE: hand label knows, calls blank | MISSED: hand knows, calls ink | blank: hand agrees | ink: hand agrees | FALSE along the scan\'s lines, moved | right ink, moved')
    for s,r in T.items():
        n=len([1 for k in glob.glob('pts/*.npz')if os.path.basename(k).startswith(s.replace(' H','')+('.H' if s.endswith(' H') else '.R'))]) if s in W or s.endswith(' H') else ''
        print(f"{s} | {n} | {r[0]:.0f}, {r[1]:.0f}, {r[2]:.0f} | {R(r[4],r[1])} | {R(r[5],r[2])} | {R(r[4],r[3])} | {r[6]+r[7]:.1f} mm2 {R(r[6],r[6]+r[7])} | {r[8]+r[9]:.1f} mm2 {R(r[9],r[8]+r[9])} | {R(r[11],r[10])} | {R(r[21],r[20])} | {R(r[12],r[13])}, {R(r[14],r[15])} | {R(r[16],r[17])}, {R(r[18],r[19])}")
    print('direction of the scan\'s lines (by lot): share of the ground | FALSE of blank | MISSED of ink | our ink of the ground'); t=sum(v[4] for v in D.values())
    for d,v in D.items(): print(f'{d} | {v[4]/t:.2f} | {R(v[1],v[0])} | {R(v[3],v[2])} | {R(v[5],v[4])}')
    for s,v in W.items(): v=np.array(v); x=v[:,1]/np.maximum(v[:,0],1e-9); print(s,'windows by share of FALSE, highest five:',np.sort(x)[::-1][:5].round(3),'windows with none: %.2f'%(v[:,1]<.02).mean())
    fl.close(); ms.close(); print(net,'lines:',sum(1 for _ in open(f'false-{net}.tsv'))-1,sum(1 for _ in open(f'missed-{net}.tsv'))-1)
