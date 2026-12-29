import sys,json,os
O=sys.argv[1]; J=json.load(open(O+"/OK.json")) if os.path.exists(O+"/OK.json") else json.load(open(O+".OK.json")); F={os.path.relpath(os.path.join(a,f),O) for a,_,b in os.walk(O) for f in b}-{"OK.json"}; print("files",len(F),"listed",len(J["files"]),"missing",sorted(set(J["files"])-F)); 
for f in sorted(F-set(J["files"])): print("stale, removed:",f); os.remove(O+"/"+f)
print("sizes right:",all(os.path.getsize(O+"/"+f)==v["bytes"] for f,v in J["files"].items()))
