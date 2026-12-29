"""fresh.py CKPT OUT.nwc: a save without its attention blocks (tensors 10000 to 19999, with their averages): given to --from, they begin anew, adding nothing"""
import re,struct,sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/.."); from ckcheck import raw,rd
b=raw(rd(sys.argv[1])); n=struct.unpack("<I",b[12:16])[0]; p=16; out=[]; no=0
for _ in range(n):
    a=p; k=struct.unpack("<I",b[p:p+4])[0]; name=b[p+4:p+4+k].decode(); p+=4+k; rk=struct.unpack("<I",b[p+4:p+8])[0]; sh=struct.unpack(f"<{rk}q",b[p+8:p+8+8*rk]); p+=8+8*rk; c=1
    for v in sh: c*=v
    p+=4*c
    if re.match(r"(ink|ema)\.1\d{4}(\.|$)",name): no+=1
    else: out.append(b[a:p])
open(sys.argv[2],"wb").write(b[:12]+struct.pack("<I",len(out))+b"".join(out)+b[p:]); print(sys.argv[2],len(out),"tensors kept,",no,"left out;",len(b)-p,"bytes after them")
