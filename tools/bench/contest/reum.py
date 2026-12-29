"""reum.py ROOT UM FILE ..: adapt.py's change of 9.362 um into the scan's own, on files put in later"""
import sys, re
R,um=sys.argv[1],float(sys.argv[2])
for f in sys.argv[3:]:
    p=f"{R}/max/tools/bench/p3/{f}"; t=open(p,encoding="utf-8").read(); u=re.sub(r"(?<![\d.])\.0749(?!\d)",f"{8e-3*um:.5f}",re.sub(r"(?<![\d.])\.018724(?!\d)",f"{2e-3*um:.6f}",re.sub(r"(?<![\d.])18\.724(?=e-)",f"{2*um:.4f}",re.sub(r"(?<![\d.])9\.362(?=e-|\b(?!um))",f"{um:.4f}",t)))); print(f,"changed" if u!=t else "same"); u==t or open(p,"w",encoding="utf-8").write(u)
