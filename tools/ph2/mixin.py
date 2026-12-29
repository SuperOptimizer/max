"""mixin.py MIX.lst MORE.lst SEED: MORE's windows into MIX's order at random places (seeded); the rest keeps its order"""
import sys,numpy as np
a=open(sys.argv[1]).read().split("\n")[:-1]; b=open(sys.argv[2]).read().split("\n")[:-1]; r=np.random.default_rng(int(sys.argv[3])); n=len(a)+len(b); at=set(r.permutation(n)[:len(b)].tolist()); i=iter(a); j=iter(r.permutation(len(b)).tolist()); o=[b[next(j)] if k in at else next(i) for k in range(n)]
assert len(o)==n and sorted(o)==sorted(a+b); open(sys.argv[1]+".t","w").write("\n".join(o)+"\n"); print(len(a),"+",len(b),"=",n,"windows in",sys.argv[1]+".t")
