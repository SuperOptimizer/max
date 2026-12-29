# pic.py NAME Z [Y X SIDE]: a section of the packed volume over the scan -> /root/dn/pic-NAME-Z.jpg (left the scan; right with ink red by its value, blank papyrus blue, unknown papyrus grey as it is, air dark)
import sys,os,glob,json,numpy as np; sys.path.insert(0,"/root/dn/max/tools"); os.environ["MAX_BOX"]="/root/dn/max/out/box"; from zr import read; from PIL import Image
n=sys.argv[1]; z=int(sys.argv[2]); D="/root/dn/"+n; V=glob.glob(f"/root/dn/out/{n}/*-ink3d-v1.zarr")[0]+"/0"; Q=np.loadtxt(D+"/tiles.txt",int)*128; q=Q[(Q[:,0]<=z)&(Q[:,0]+256>z)]; 
if len(sys.argv)>3: y,x,s=map(int,sys.argv[3:6]); h=w=s
else: y,x=q[:,1].min(),q[:,2].min(); h,w=q[:,1].max()+256-y,q[:,2].max()+256-x
C=read(D+"/ct",z,y,x,1,h,w)[0].astype("f4"); L=read(V,z,y,x,1,h,w)[0]; g=np.clip((C-40)/180,0,1); A=np.repeat(g[...,None],3,2); B=A.copy(); k=L==1; B[k]=.45*A[k]+.55*np.array([.15,.35,.9]); k=L==2; B[k]=A[k]*.55; k=L>2; t=np.clip((L[k].astype("f4")-1)/254,0,1)[:,None]; B[k]=.35*A[k]+.65*(t*np.array([1,.1,.05])+(1-t)*np.array([.95,.85,.35]))
print("section",z,y,x,h,w,"share of papyrus with a word %.3f, ink over .56 %.4f"%(((L>0)&(L!=2)).sum()/max((C>=90).sum(),1),(L>=143).sum()/max((C>=90).sum(),1)))
I=Image.fromarray((255*np.concatenate([A,np.ones((h,12,3)),B],1)).clip(0,255).astype("u1")); m=max(I.size)
if m>5200: I=I.resize((I.size[0]*5200//m,I.size[1]*5200//m),Image.LANCZOS)
I.save(f"/root/dn/pic-{n}-{z}{'-c' if len(sys.argv)>3 else ''}.jpg",quality=88)
