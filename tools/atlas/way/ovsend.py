"""ovsend.py ID: live/overview.jpg with no side over 7,800 pixels and under 4.8 MB -> strips/ID/overview-send.jpg (for sending over a slow line; not part of the public folder)"""
import sys,os; from PIL import Image; Image.MAX_IMAGE_PIXELS=None
i=sys.argv[1]; f=f"strips/{i}/overview-send.jpg"; im=Image.open(f"strips/{i}/live/overview.jpg"); k=min(1,7800/max(im.size)); s=(int(im.width*k),int(im.height*k)); q=im.resize(s,Image.LANCZOS)
for Q in (90,84,78,72,65,55):
    q.save(f,quality=Q)
    if os.path.getsize(f)<4.8e6: break
print(im.size,"->",s,"quality",Q,os.path.getsize(f)//1000,"kB")
