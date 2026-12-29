"""rdme.py ID "STATE": strips/ID/README.tpl and conf.json -> live/README.md, for the scrolls whose text was written by hand (0211, 1447)"""
import json,re,sys,os
i,st=sys.argv[1:3]; D=f"strips/{i}/"; J=json.load(open(D+"conf.json",encoding="utf8")); J.setdefault("FOLDER","reader-v3-v4-studio-"+J["UNWRAP"]); J.setdefault("SIDES",""); s=open(D+"README.tpl",encoding="utf8").read()
for k,v in {**J,"STATE":st}.items(): s=s.replace("@"+k+"@",str(v))
assert not re.search(r"@[A-Z0-9]+@",s),re.findall(r"@[A-Z0-9]+@",s); assert not re.search(os.path.basename(os.path.expanduser("~"))+"|[Ff]irst letters(?! emerge)|C:/|/root",s); open(D+sys.argv[3] if len(sys.argv)>3 else D+"live/README.md","w",encoding="utf8",newline="\n").write(s)
