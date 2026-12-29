"""readyup.py READY DEST: a folder that lies ready on the second laying machine (/root/a80a/ready/READY), straight from there to DEST on ash2txt; the login goes over ssh's stdin into pub.py's memory"""
import sys,os,subprocess; sys.path.insert(0,"strips"); import far
r_,dest=sys.argv[1:3]; m=[x for x in far.machines() if x[0].startswith("max-spot-lay2")][0]
with open(os.path.expanduser("~/ash2txt"),"rb") as k: r=subprocess.run(far.ssh(m)+[f"cd /root/a80a && exec v/bin/python -u pub.py /root/a80a/ready/{r_} {dest} -n 4 --readall"],stdin=k,capture_output=True,text=True)
print(r.stdout.strip().split("\n")[-1][-400:],r.stderr[-300:] if r.returncode else ""); assert r.returncode==0 and " 0 faults" in r.stdout
