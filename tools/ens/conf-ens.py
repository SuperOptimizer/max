# conf-ens.py: the ensemble arm: every inked surface with its maps (cells by soft/ens1.py), the same number of windows a papyrus; half of a scroll's windows from its 2.4 um scan where it has one beside the coarse one, as in the mix
import os,sys
exec(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])),"conf.py")).read())
def _sub(f,n=700): k=_np.load(f); return k[_np.random.default_rng(7).permutation(len(k))[:n]]   # (160 windows need no more places than that)
N=2560; SEED=20261226; _C=os.path.expanduser("~/ink/ph2/soft/cells/ens-"); _B=dict(ITEMS); ITEMS={}; _q=1/16
def _e(set_,lab,um,read,hold=(),level=0,share=_q): ITEMS["ens-"+set_]=_i(_sub(_C+set_+".npy"),"ens-"+set_,lab,um,read,hold,level,share=share)
def _as(set_,k,share=_q): b=_B[k]; ITEMS["ens-"+set_]=dict(cells=_sub(_C+set_+".npy"),lab="ens-"+set_,scan=b["scan"],um=b["um"],read=b["read"],hold=b["hold"],share=share)
_as("P139r","0139"); ITEMS["ens-P139r"]["hold"]=_B["pherc0139-w"]["hold"]
_as("P172","pherc0172-s45",_q/2); _as("P172b","pherc0172-s17",_q/2)
_as("P1667","1667"); _as("P9b","0009b"); _as("P1447","1447"); _as("P814","0814")
for _s,_v in (("PHerc1585p","20261205015902"),("cass94snumero","20261205154307"),("PHerc1592p","20261204170816"),("PHerc1756p","20261205132653"),("PHerc0525","20261202220017"),("PHerc1482p","20261201174606")):
    _p=_n(_s,_v+"-8.139um-1.65m-99keV"); _e(_s,_p,8.139,[(_p,8.139,"own",None)])
for _x,_s,_o,_um,_v in (("E0125","PHerc0125","20250821151825-9.362um-1.2m-113keV",9.362,"20261223220532"),("E0211","PHerc0211","20250821151803-9.362um-1.2m-113keV",9.362,"20261223201402"),("E0813","PHerc0813","20250821151723-9.362um-1.2m-113keV",9.362,"20261223203449"),("E0800","PHerc0800","20250521135224-8.640um-1.2m-116keV",8.64,None)):
    _e(_x,_n(_s,_o),_um,[(_n(_s,f"{_v}-{_o.split('-',1)[1]}-vctomo-pag1000"),_um,"vct",_t(_s,_v,_o[:14])) if _v else O(_s,_o,_um)],["holdout-pherc0211-fl.tsv"] if _x=="E0211" else [])
