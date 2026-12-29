"""split6.py: up6/files in two: src.lst (programs, scripts, notes: no zero byte in them, under 2 MB, and not a list of crops or numbers), which goes through the names washing at home, and data.lst; left out: CLAUDE.md, .gitignore, docs, tests' data"""
import os,re,collections
S=[];D=[];C=collections.Counter(); drop=re.compile(r"(^|/)(CLAUDE\.md|\.gitignore|\.github|docs?|\.claude)(/|$)|\.pyc$|/__pycache__/")
for l in open("/root/up6/files"):
    p=l.rstrip("\n")
    if drop.search(p) and not p.startswith("arm/"): C["dropped"]+=1; continue
    if p.endswith(".pyc"): continue
    if not os.path.isfile("/root/"+p): C["gone"]+=1; continue
    n=os.path.getsize("/root/"+p); b=open("/root/"+p,"rb").read(1<<16); prog=n<2<<20 and b"\0" not in b and not re.search(r"\.(lst|tsv|chunks|places|blocks|bin)$",p)
    (S if prog else D).append(p); C["src" if prog else "data"]+=n
open("/root/up6/src.lst","w").write("\n".join(S)+"\n"); open("/root/up6/data.lst","w").write("\n".join(D)+"\n"); print(len(S),len(D),dict(C))
