"""trypage.py SITE OUT [steps.js]: the page in a browser without a window (Edge), with a data base of its own that remembers what is saved: draws lines, reads back what was saved, takes a picture. OUT/{saved.json, shot.png}; SHOW: steps before the picture is taken (click("next") and the like), WIN: its size."""
import base64, html, json, os, re, subprocess, sys, zlib
import numpy as np
E = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"; S, O = [os.path.abspath(a) for a in sys.argv[1:3]]; os.makedirs(O, exist_ok=True)
MOCK = """<script>try{localStorage.clear()}catch{}const LOG=[],KEEP=%s;window.claude={use:async n=>({doc:p=>({set:async d=>{LOG.push([p,JSON.parse(JSON.stringify(d))])}}),collection:c=>({onSnapshot:f=>setTimeout(()=>f({docs:Object.entries(KEEP).map(([k,d])=>({id:k,data:()=>d})),metadata:{fromCache:false}}),300)})})};</script>"""
RUN = """<script>addEventListener("load",()=>setTimeout(async()=>{const s=document.getElementById("stage"),r=s.getBoundingClientRect(),ev=(t,x,y,o={})=>s.dispatchEvent(new PointerEvent(t,{pointerId:1,pointerType:"mouse",clientX:r.left+x,clientY:r.top+y,bubbles:true,cancelable:true,button:0,...o})),w=m=>new Promise(q=>setTimeout(q,m)),W=r.width,H=r.height,key=(k,o={})=>dispatchEvent(new KeyboardEvent("keydown",{key:k,...o})),$=i=>document.getElementById(i),k=Math.min(W,H)/1536*.97,X=x=>(W-1536*k)/2+x*k,Y=y=>(H-1536*k)/2+y*k,line=p=>{ev("pointerdown",X(p[0]),Y(p[1]));for(let i=2;i<p.length;i+=2)ev("pointermove",X(p[i]),Y(p[i+1]));ev("pointerup",X(p[p.length-2]),Y(p[p.length-1]))},click=i=>$(i).click(),set=(i,v)=>{const e=$(i);e.value=v;e.oninput();if(e.onchange)e.onchange()};
const out=[];try{%s;await w(2600);out.push($("state").textContent,$("sum").textContent)}catch(e){out.push("ERR "+e.stack)}
const d=document.createElement("pre");d.id="res";d.textContent=JSON.stringify([out,LOG]);d.hidden=true;document.body.append(d)},3000))</script>"""
def browse(steps, keep, *a):
    t = open(S + "/index.html", encoding="utf-8").read(); t = t.replace("<script>\nconst PIECES", MOCK % json.dumps(keep).replace("<", "\\u003c") + "<script>\nconst PIECES").replace("</body>", RUN % steps + "</body>"); f = S + "/try.html"; open(f, "w", encoding="utf-8").write(t)
    r = subprocess.run([E, "--headless=new", "--disable-gpu", "--allow-file-access-from-files", "--user-data-dir=" + O + "/edge", "--virtual-time-budget=20000", *a, "file:///" + f.replace("\\", "/")], capture_output=True, timeout=240); os.remove(f); return r.stdout.decode("utf-8", "replace")
def unpack(s): return np.bitwise_xor.accumulate(np.frombuffer(zlib.decompress(base64.b64decode(s)), "u1").reshape(1536, 1536), 0)
def result(t):
    m = re.search(r'<pre[^>]*id="res"[^>]*>(.*?)</pre>', t, re.S); assert m, t[-2000:]; o, L = json.loads(html.unescape(m[1])); assert not [v for v in o if v.startswith("ERR")], o; return o, L
if __name__ == "__main__":
    st = open(sys.argv[3], encoding="utf-8").read() if len(sys.argv) > 3 else 'line([300,400,700,420,900,600]);key("2");line([300,900,1100,910]);key("3");line([500,1200,600,1300])'
    o, L = result(browse(st, {}, "--window-size=1500,1000", "--dump-dom")); print(o); keep = {p.split("/")[1]: d for p, d in L}; json.dump(keep, open(O + "/saved.json", "w"))
    for k, d in keep.items(): m = unpack(d["marks"]); print(k, {a: b for a, b in d.items() if a not in ("lines", "marks", "edits", "format")}, "bytes", len(json.dumps(d)), "marks", np.bincount(m.ravel(), minlength=6).tolist()); print("  lines", [(l["k"], l["w"], len(l["p"]) // 2) for l in json.loads(zlib.decompress(base64.b64decode(d["lines"])))])
    browse(os.environ.get("SHOW", "await w(500)"), keep, "--window-size=%s" % os.environ.get("WIN", "1500,1000"), "--screenshot=" + O + "/shot.png"); print("picture", os.path.getsize(O + "/shot.png"))
