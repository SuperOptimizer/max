"""scoutlist.py SCOUT.tsv LIST.txt OUT.txt: the job's list in the order of scout.py; names and lines stay as they are"""
import sys
R={l.split("\t")[0]:n for n,l in enumerate(open(sys.argv[1]).read().splitlines())}; L=[l for l in open(sys.argv[2]).read().splitlines() if l]; L.sort(key=lambda l:R.get(l.split("\t")[0][4:],1e9)); open(sys.argv[3],"w",newline="\n").write("\n".join(L)+"\n"); print(len(L),"boxes;",sum(l.split("\t")[0][4:] not in R for l in L),"without a mark; first",[l.split("\t")[0] for l in L[:4]])
