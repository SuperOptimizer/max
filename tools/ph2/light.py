"""light.py CKPT OUT.nwc: a save's averaged weights alone (tensors ema.*), a third of the file: what infer, first24 score and reach24 read; no training goes on from it"""
import struct,sys,os,hashlib; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/.."); from ckcheck import raw,rd
b=raw(rd(sys.argv[1])); n=struct.unpack("<I",b[12:16])[0]; p=16; out=[]
for _ in range(n):
    a=p; k=struct.unpack("<I",b[p:p+4])[0]; name=b[p+4:p+4+k].decode(); p+=4+k; rk=struct.unpack("<I",b[p+4:p+8])[0]; sh=struct.unpack(f"<{rk}q",b[p+8:p+8+8*rk]); p+=8+8*rk; c=1
    for v in sh: c*=v
    p+=4*c
    if name.startswith("ema."): out.append(b[a:p])
w=b[:12]+struct.pack("<I",len(out))+b"".join(out)+b[p:]; open(sys.argv[2],"wb").write(w); print(sys.argv[2],len(out),"of",n,"tensors,",len(w),"bytes, md5",hashlib.md5(w).hexdigest(),";",len(b)-p,"bytes after them")
