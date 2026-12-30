"""deadlinks.py [SCROLL ..]: every link in the READMEs of our ink folders (segments/*/ink/*/ and representations/predictions/ink/*/) that does not answer 200, and READMEs that still say "partial" """
import sys,re,urllib.request as u,urllib.error
from concurrent.futures import ThreadPoolExecutor as T
W="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"
def get(a,head=False):
    for i in range(4):
        try:
            with u.urlopen(u.Request(a,method="HEAD" if head else "GET"),timeout=40) as r: return 200 if head else r.read().decode("utf8","replace")
        except urllib.error.HTTPError as e: return e.code if head else ""
        except Exception: pass
    return -1 if head else ""
ls=lambda a: [x for x in re.findall(r'href="([^"?/]+/)"',get(a))]
S=[x+"/" for x in sys.argv[1:]] or ls(W)
def folders(s):
    F=[W+s+"representations/predictions/ink/"+x for x in ls(W+s+"representations/predictions/ink/")]
    for g in ls(W+s+"segments/"): F+=[W+s+"segments/"+g]+[W+s+"segments/"+g+"ink/"+x for x in ls(W+s+"segments/"+g+"ink/")]
    return F
with T(16) as P:
    F=sum(P.map(folders,S),[]); R=dict(zip(F,P.map(lambda f:get(f+"README.md"),F))); print(len(S),"scrolls,",sum(bool(r) for r in R.values()),"READMEs in",len(F),"folders",flush=True)
    L={}
    for f,r in R.items():
        for l in set(re.findall(r"\((https?://[^)\s]+)\)",r)): L.setdefault(l,[]).append(f)
    A=dict(zip(L,P.map(lambda l:get(l,True),L))); print(len(L),"links")
    for l,c in sorted(A.items()):
        if c!=200: print(c,l); [print("    in",f[len(W):]) for f in L[l]]
    for f,r in R.items():
        m=re.search(r"partial[^\n]{0,60}",r)
        if m: print("PARTIAL",f[len(W):],m[0])
