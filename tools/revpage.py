"""revpage.py: review/index.html from review/meta (tools/revrender.py) and the checks' tables (out/ov*.txt, out/ls*.txt); one file beside its pictures, opened from the disk. tools/revbuild.py turns the verdicts into a training list."""
import glob, html, json, os, re
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/"); h = html.escape
STUDIO = "Priyank Aranke (Studio), each canvas approved by a person"; OV = "Vesuvius Challenge annotation team"; MAPS = "models' maps: the team's canonical 2 um model, Aranke's 814/841/9B baseline, Expanded 9um, PS48"; NR = "not recorded which map was looked at"
# key, scroll and source, painter, over what, class, share of the tests' crops, status, what the picture beside it is, doubts
SETS = [
 ("0841-studio", "PHerc0841, Studio", STUDIO, MAPS, "c", "33% in tests A, C and D; 50% in B", "in the tests", "the team's 2 um ink map of another scan", "Largest real set in the tests, and the least checked: most canvases have no map to compare with. PS48's own training data are unpublished."),
 ("0814-studio", "PHerc0814, Studio (less what lies within 8 voxels of 46527)", STUDIO, MAPS, "c", "0, never trained on", "held out: the judge", "the team's 2 um ink map of another scan", "Judges the tests, yet it was painted over models' maps: a net that errs like those models scores well. w052 disagrees with the team's map."),
 ("0814-46527", "PHerc0814, segment 46527, label set 20260918", OV, NR, "b/c?", "0, never trained on", "held out", "the team's 2 um ink map of another scan", "Small: 2 canvases."),
 ("0009b-studio", "PHerc0009B, Studio", STUDIO, MAPS, "c", "17%; 25% in B", "in the tests", "the team's 2 um ink map of another scan", "As 0841. Two small canvases agree poorly with the map (scores .30 and .38)."),
 ("1667-org", "PHerc1667, label set 20260918, 5 segments", OV, NR, "b/c?", "11%; 17% in B", "in the tests", "the team's 2 um ink map", "The team refined its strokes 'through iterative pseudo-labeling'."),
 ("0139-org9", "PHerc0139, the team's labels on 5 windings", OV, NR, "b?", "6%; 8% in B", "in the tests", "the team's 2 um ink map of another scan", "None found so far."),
 ("p4-org", "PHercParis4, label set 20260918, 7 segments", OV, NR, "b/c?", "0 (the tests' Paris 4 share, 33% or none, used two models' maps, not these)", "ready", "v3-78k's 3D ink map, only in the seven boxes fetched", "First drawn on another scan's pictures and carried over. The map covers part of each segment only; grey is not fetched."),
 ("0500p2-ir", "PHerc0500P2, a fragment's surface", "the photograph's ink mask, by the Vesuvius Challenge team", "an infrared photograph (1050 nm)", "a", "0", "ready", "the infrared photograph", "The scan shows no contrast under the paint. The masks had to be carried over from another scan by our own registration."),
 ("frag3-ir", "PHercParis1Fr34 (fragment 3)", "the photograph's ink mask, by EduceLab / Vesuvius Challenge", "an infrared photograph", "a", "0", "ready", "the infrared photograph", "DLS scan at 54 keV: its dark rims round papyrus are far stronger than in the scrolls."),
 ("frag1-ir", "PHercParis2Fr47 (fragment 1)", "the photograph's ink mask, by EduceLab / Vesuvius Challenge", "an infrared photograph", "a", "0", "ready", "the infrared photograph", "As fragment 3. In the bottom right quarter the scan shows nothing under the paint."),
 ("frag4-ir", "PHercParis1Fr39 (fragment 4)", "the photograph's ink mask, by EduceLab / Vesuvius Challenge", "an infrared photograph", "a", "0", "not released", "the infrared photograph", "As fragment 3, and the faintest: the bottom right quarter runs the other way (darker under the paint)."),
 ("frag2-ir", "PHercParis2Fr143 (fragment 2)", "the photograph's ink mask, by EduceLab / Vesuvius Challenge", "an infrared photograph", "a", "0", "not released", "the infrared photograph", "As fragment 3; the largest of the four."),
 ("0358-tschudi", "PHerc0358, H87 and H91", "Yohann Tschudi", "proposed by Studio and reader-v3, accepted cell by cell", "c", "0", "ready", "", "Only the part below the reserved floor is in the set; the rest is shown yellow. No map to compare with. 'Blank' are patches between lines."),
 ("0846a-prize", "PHerc0846A, Chen's prize sheet", "Jeff Chen, David Chen", "Studio's maps", "c", "0", "ready", "", "The author on line 1 (12 signs): 'may or may not be correct'. No map to compare with."),
 ("0846b-chen", "PHerc0846B", "Jeff Chen, David Chen", "Studio's maps", "c", "0", "ready", "", "Small. No map to compare with.")]
OVF = {"0841-studio": "ov0841", "0814-studio": "ov0814", "0814-46527": "ov46527", "0009b-studio": "ov0009b", "1667-org": "ov1667", "0139-org9": "ov0139", "p4-org": "ovp4"}
POS = {"p4-org": ".58 to .80, median .68 on 7 canvases, but only where the seven boxes of the map reach; how much of the ink that is was not counted", "0500p2-ir": ".62 against the team's 2 um map in place, .12 moved 1 mm", "frag3-ir": "scan's contrast under the paint best at no shift: .17 sd, .02 moved", "frag1-ir": "scan's contrast under the paint best at no shift: .11 sd, .01 moved", "frag2-ir": "scan's contrast under the paint best at no shift: .10 sd, .01 moved", "frag4-ir": "scan's contrast under the paint best at no shift: .06 sd, 0 moved; weakest of the three", "0358-tschudi": "not overlaid; papyrus edge at our face .94 to .98", "0846a-prize": "not overlaid; papyrus edge at our face .91", "0846b-chen": "not overlaid; papyrus edge at our face .93"}
def short(g):
    """a link's name: the winding or the segment's own part"""
    s, n = g.split("/"); return re.sub(r"^full-\d+b?-(native-acw-\d+-|grown-9b-native-(auto-)?)|-legacyuv20-v1$", "", n) or s
def scores(k):
    o = {}; f = f"{R}/out/{OVF.get(k)}.txt"
    if k in OVF and os.path.exists(f):
        for l in open(f, encoding="utf8", errors="replace"):
            m = re.match(r"\S+ (\S+) (\d+) (\d+) (\S+) \|", l)
            if m and m[4] != "nan": b = re.search(r"best turn (-?\d+), shift (\S+) (\S+) mm: (\S+)", l); o[m[1]] = (float(m[4]), int(m[2]), b.groups() if b else None)
    return o
def scans(k):
    o = {}; f = f"{R}/out/ls{k.split('-')[0]}.txt"
    if os.path.exists(f):
        for l in open(f): 
            m = re.match(r"(\S+) ink cells (\d+) in place (\S+) moved (\S+) \+- (\S+) z (\S+)", l)
            if m: o[m[1]] = (float(m[3]), float(m[4]), float(m[6]))
    return o
MINE = json.load(open(R + "/review/marks.json", encoding="utf8")) if os.path.exists(R + "/review/marks.json") else {"top": [], "canvas": {}}
NET = json.load(open(R + "/review/net.json")) if os.path.exists(R + "/review/net.json") else {}
FIT = {"0009b-studio": (.841, .732), "0841-studio": (.781, .664), "0139-org9": (.705, .546), "1667-org": (.683, .525), "0814-studio": (.646, .594), "0814-46527": (.629, .575)}   # the ink training's tests, 2026-12-24
D, T = [], []
for k, scroll, by, over, cl, share, status, beside, doubt in SETS:
    f = f"{R}/review/meta/{k}.json"
    if not os.path.exists(f): continue
    J = json.load(open(f)); O = {n: v for n, v in scores(k).items() if n in J}; L = scans(k); C = []; big = {n: v for n, v in O.items() if v[1] >= 500}
    for n, v in J.items():
        q, s, d = O.get(n), L.get(n), []; w = 0; mine = MINE["canvas"].get(f"{k}/{n}")
        if mine: d.append(mine); w += 5
        if k in OVF:
            if not q: d.append("No map to compare with: place and ink are not checked against another scan."); w += 2
            elif q[1] < 500: d.append(f"The map is thin here ({q[1]} ink points): its score says little."); w += 1
            if q and q[0] < .6: d.append(f"Paint and map disagree on what is ink (score {q[0]:.2f})."); w += 4
        if s and s[2] < 0: d.append("The scan's own contrast is no better under the paint than beside it (weak test)."); w += 1
        out = v["ink_out"] / max(v["ink"], 1e-6)
        ho = v.get("hole", 0)
        if ho > .3: d.append(f"{ho:.0%} of the paint lies on dark places of the scan: holes, cracks, or the picture is off the sheet there."); w += 3
        if out > .7: d.append(f"{out:.0%} of the paint is unknown to the training set: " + ("beyond the reserved floor, or no written face found." if k == "0358-tschudi" else "no written face found there.")); w += 1
        if v["other_ink"] > .02: d.append(f"Another canvas of the set paints ink on {v['other_ink']:.2f} cm2 that this one calls blank."); w += 2
        if v["other_blank"] > .04: d.append(f"Another canvas of the set calls {v['other_blank']:.2f} cm2 of this one's ink blank."); w += 2
        net = NET.get(f"{k}/{n}", [])
        if net: d.append("The tests' net disagrees strongly with the labels here (boxes; the net's picture is at the end of this canvas)."); w += 3 if min(x["c"] for x in net) < .3 else 2
        C.append(dict(n=n, net=net, i=round(v["ink"], 2), b=round(v["blank"], 2), o=round(out, 2), q=[q[0], q[1]] + list(q[2] or []) if q else None, s=s, d=d, w=w, r=v["regions"], c=v["cuts"], m=1 if mine else 0))
    C.sort(key=lambda c: (-c["w"], -c["i"])); I = sum(v["ink"] for v in J.values()); B = sum(v["blank"] for v in J.values()); ov = sum(v["ink"] for n, v in J.items() if n in O)
    s = sorted(v[0] for v in big.values()); pos = POS.get(k) or (f"{s[0]:.2f} to {s[-1]:.2f}, median {s[len(s) // 2]:.2f} on {len(s)} canvas{"es" if len(s) > 1 else ""} with 500 or more of the map's ink points; {ov / max(I, 1e-6):.0%} of the ink lies on canvases with a map" if s else "")
    T.append(dict(k=k, fit=" / ".join(f"{x:.2f}" for x in FIT[k]) if k in FIT else "", scroll=scroll, by=by, over=over, cl=cl, share=share, status=status, beside=beside, doubt=doubt, i=round(I, 1), b=round(B, 1), used=1 - sum(v["ink_out"] for v in J.values()) / max(I, 1e-6), pos=pos, n=len(C), nomap=sum(1 for n in J if n not in O) if k in OVF else 0)); D.append(C)
CSS = """
:root{--bg:#17191c;--pan:#202328;--line:#3a3f47;--fg:#e9e7e2;--dim:#a9adb5;--ink:#ff5a5a;--bl:#6fa4ff;--un:#ffd21f;--acc:#7fd1b9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 "Segoe UI",system-ui,sans-serif}
main,header{padding:0 24px;max-width:1900px;margin:auto}h1{font-size:28px;margin:28px 0 4px}h2{font-size:21px;margin:36px 0 8px}p,li{max-width:95ch}a{color:var(--bl)}.dim{color:var(--dim)}
table{border-collapse:collapse;font-size:14px;line-height:1.4}td,th{border-bottom:1px solid var(--line);padding:7px 10px 7px 0;text-align:left;vertical-align:top}th{color:var(--dim);font-weight:600}.num{text-align:right;font-variant-numeric:tabular-nums}.wrap{overflow-x:auto}
#bar{position:sticky;top:0;z-index:5;background:var(--pan);border-block:1px solid var(--line);padding:8px 24px;display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;font-size:14px;margin-top:28px}
button,select,input{font:inherit;font-size:14px;background:#2b2f36;color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:5px 11px}button{cursor:pointer}button[aria-pressed=true]{background:var(--acc);color:#10221d;border-color:var(--acc)}:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.key i{display:inline-block;width:20px;height:0;border-top:3px solid;vertical-align:middle;margin:0 5px 0 12px}
.cv{border-top:1px solid var(--line);padding:18px 0 22px;scroll-margin-top:110px}.cv h3{margin:0;font-size:16px;overflow-wrap:anywhere}.cv.keep h3{color:var(--acc)}.cv.drop h3{color:var(--ink)}.cv.unsure h3{color:var(--un)}
.doubt{margin:6px 0;padding:0 0 0 18px}.v{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0;align-items:center}.v input{flex:1 1 280px;max-width:560px}
.reg{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}figure{margin:0;max-width:100%}figcaption{font-size:13px;color:var(--dim)}.st{position:relative;overflow:hidden;background:#555;max-width:100%}.st img{position:absolute;inset:0;width:100%;height:100%;display:block}.st.pa .ct{visibility:hidden}.st:not(.pa) .in{display:none}
body.nolab .lab,body:not(.showunk) .unk{display:none}.box{position:absolute;border:2px dashed #7fd1b9;color:#7fd1b9;font-size:12px;line-height:1;padding:2px;text-shadow:0 0 3px #000,0 0 3px #000;pointer-events:none}body.nolab .box{display:none}.cut{max-width:min(100%,1536px);display:block}"""
JS = """
const K='ink-label-review-1';let V={};try{V=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}
const $=s=>document.querySelector(s),el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e};let z=1,pal=0,cur=null;
function save(){try{localStorage.setItem(K,JSON.stringify(V))}catch(e){$('#msg').textContent='This browser does not store: export before you close the page.'}count()}
function count(){let n=0,a=0,o={keep:0,drop:0,unsure:0};T.forEach((s,i)=>D[i].forEach(c=>{a++;const v=(V[s.k+'/'+c.n]||{}).v;if(v){n++;o[v]++}}));$('#cnt').textContent=n+' of '+a+' judged: '+o.keep+' keep, '+o.drop+' drop, '+o.unsure+' unsure'}
function stack(r,kind){const f=el('figure'),s=el('div','st'+(kind=='paint'?' pa':''));s.dataset.w=r.w;s.style.width=r.w*z+'px';s.style.aspectRatio=r.w+'/'+r.h;
 const im=(x,c)=>{const i=el('img',c);i.loading='lazy';i.decoding='async';i.alt='';i.src='img/'+r.b+x;s.append(i)};
 if(kind=='ct'){im('-ct.jpg','ct');im('-ink.png','in')}else if(kind=='paint')im('-ink.png','in');else im('-'+kind+'.jpg','ct');im('-lab.png','lab');im('-unk.png','unk');f.append(s);f.append(el('figcaption','',{ct:'scan',paint:'paint alone',map:'ink map',photo:'infrared photograph'}[kind]));return f}
function card(s,c){const id=s.k+'/'+c.n,d=el('article','cv');d.id=id;d.tabIndex=-1;const set=()=>{const v=(V[id]||{}).v;d.className='cv '+(v||'');d.querySelectorAll('.v button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.v==v))};
 d.append(el('h3','',c.n));let t='Ink '+c.i.toFixed(2)+' cm\\u00b2, blank '+c.b.toFixed(2)+' cm\\u00b2, '+Math.round(c.o*100)+'% of the paint unknown to training.';if(c.q)t+=' Map score '+c.q[0].toFixed(2)+' ('+c.q[1]+' ink points)'+(c.q.length>2?', best place '+c.q[3]+', '+c.q[4]+' mm and '+c.q[2]+' degrees off':'')+'.';if(c.s)t+=' Scan contrast under the paint '+c.s[0].toFixed(3)+', moved '+c.s[1].toFixed(3)+'.';d.append(el('div','dim',t));
 if(c.d.length){const u=el('ul','doubt');c.d.forEach(x=>u.append(el('li','',x)));d.append(u)}
 const v=el('div','v');['keep','drop','unsure'].forEach(k=>{const b=el('button','',k[0].toUpperCase()+k.slice(1));b.dataset.v=k;b.onclick=()=>{const o=V[id]||{};o.v=o.v==k?'':k;V[id]=o;save();set()};v.append(b)});const n=el('input');n.placeholder='Note';n.setAttribute('aria-label','Note on '+c.n);n.value=(V[id]||{}).t||'';n.oninput=()=>{const o=V[id]||{};o.t=n.value;V[id]=o;save()};v.append(n);d.append(v);
 c.r.forEach((r,ri)=>{const g=el('div','reg');g.append(stack(r,'ct'));if(r.map)g.append(stack(r,'map'));if(r.photo)g.append(stack(r,'photo'));g.append(stack(r,'paint'));c.net.filter(x=>x.r==ri).forEach(x=>g.querySelectorAll('.st').forEach(s=>{const b=el('div','box',x.f.replace(/\\.jpg$/,''));b.style.cssText='left:'+x.x[0]+'%;top:'+x.x[1]+'%;width:'+x.x[2]+'%;height:'+x.x[3]+'%';s.append(b)}));d.append(g)});
 c.c.forEach(x=>{const f=el('figure'),i=el('img','cut');i.loading='lazy';i.alt='';i.width=1536;i.height=384;i.style.height='auto';i.src='img/'+x.f;f.append(i,el('figcaption','','Cut across the scroll (plain, with labels) and along it, about 1.2 mm wide, at voxel z y x '+x.at.join(' ')+'. Red: ink as trained. Blue: blank on the written face. Green: blank only by its place.'));d.append(f)});
 c.net.filter((x,i)=>c.net.findIndex(y=>y.f==x.f)==i).forEach(x=>{const f=el('figure'),i=el('img','cut');i.loading='lazy';i.alt='';i.style.width='1000px';i.src='img/net/'+x.f;f.append(i,el('figcaption','',x.f.replace(/\\.jpg$/,'')+': the tests\\' net against the labels in a cube of 1.8 mm. Left the scan, middle the labels, right the net (dark: ink). Score '+x.c.toFixed(2)+' (.5 is chance); p4-1, which never saw the labels, '+x.p.toFixed(2)+'. The net\\'s mean on labelled ink '+x.i.toFixed(2)+', on labelled blank '+x.b.toFixed(2)+'.'));d.append(f)});
 set();d.onfocus=d.onpointerdown=()=>{cur=d};return d}
function show(){const s=$('#set').value,f=$('#fil').value,L=$('#list');L.replaceChildren();cur=null;const i=T.findIndex(t=>t.k==s),t=T[i];const c=D[i].filter(c=>f=='all'||(f=='todo'&&!(V[t.k+'/'+c.n]||{}).v)||(f=='doubt'&&c.w>=2)||(f=='nomap'&&!c.q)||(V[t.k+'/'+c.n]||{}).v==f);
 L.append(el('h2','',t.scroll));L.append(el('p','','Painted by '+t.by+'. Over: '+t.over+'. '+t.doubt+(t.beside?' Beside the scan: '+t.beside+'.':'')));L.append(el('p','dim',c.length+' of '+t.n+' canvases, most doubtful first, then largest.'));c.forEach(x=>L.append(card(t,x)))}
function go(s,n){$('#set').value=s;$('#fil').value='all';show();const e=n&&document.getElementById(s+'/'+n);(e||$('#bar')).scrollIntoView();if(e)cur=e}
function file(){let o='set\\tcanvas\\tverdict\\tnote\\n';for(const k in V){const i=k.indexOf('/'),v=V[k];if(v.v||v.t)o+=k.slice(0,i)+'\\t'+k.slice(i+1)+'\\t'+(v.v||'')+'\\t'+(v.t||'').replace(/\\s+/g,' ')+'\\n'}return o}
T.forEach(t=>$('#set').append(new Option(t.scroll+' ('+t.n+')',t.k)));$('#set').onchange=$('#fil').onchange=()=>{show();$('#bar').scrollIntoView()};
const lab=()=>{const o=document.body.classList.toggle('nolab');$('#lab').setAttribute('aria-pressed',!o)};$('#lab').onclick=lab;const unk=()=>{const o=document.body.classList.toggle('showunk');$('#unk').setAttribute('aria-pressed',o)};$('#unk').onclick=unk;
$('#zoom').onchange=e=>{z=+e.target.value;document.querySelectorAll('.st').forEach(s=>s.style.width=s.dataset.w*z+'px')};
$('#exp').onclick=()=>{const a=el('a');a.href=URL.createObjectURL(new Blob([file()],{type:'text/tab-separated-values'}));a.download='verdicts.tsv';a.click();$('#msg').textContent='Saved as verdicts.tsv in the downloads folder.'};
$('#imp').onchange=async e=>{const x=await e.target.files[0].text();x.split('\\n').slice(1).forEach(l=>{const p=l.replace(/\\r$/,'').split('\\t');if(p.length>2)V[p[0]+'/'+p[1]]={v:p[2],t:p[3]||''}});save();show();e.target.value=''};
document.querySelectorAll('[data-go]').forEach(a=>a.onclick=e=>{e.preventDefault();const p=a.dataset.go.split('/');go(p[0],p.slice(1).join('/'))});
document.onkeydown=e=>{if(/INPUT|SELECT/.test(e.target.tagName)||e.ctrlKey||e.metaKey||e.altKey)return;if(e.key=='l')lab();if(e.key=='y')unk();const k={k:'keep',d:'drop',u:'unsure'}[e.key];const a=[...document.querySelectorAll('.cv')];const near=()=>a.find(x=>x.getBoundingClientRect().bottom>160);if(k){const c=near();if(c)c.querySelector('[data-v='+k+']').click()}if(e.key=='n'||e.key=='p'){const c=near(),j=a.indexOf(c)+(e.key=='n'?1:-1);if(a[j]){a[j].scrollIntoView();e.preventDefault()}}};
count();show();"""
rows = "".join(f'<tr><td><a href="#" data-go="{t["k"]}">{h(t["scroll"])}</a></td><td>{h(t["by"])}</td><td>{h(t["over"])}</td><td>{t["cl"]}</td><td class=num>{t["n"]}</td><td class=num>{t["i"]}</td><td class=num>{t["b"]}</td><td class=num>{t["used"]:.0%}</td><td>{h(t["share"])}</td><td>{h(t["pos"])}</td><td class=num>{t["fit"]}</td><td>{h(t["doubt"])}</td><td>{t["status"]}</td></tr>' for t in T)
top = "".join(f'<li>{h(x["t"])} ' + " ".join(f'<a href="#" data-go="{h(g)}">{h(short(g))}</a>' for g in x["go"]) + "</li>" for x in MINE["top"][:10])
open(R + "/review/index.html", "w", encoding="utf8", newline="\n").write(f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ink labels to review</title><style>{CSS}</style>
<header><h1>Ink labels to review</h1><p>{sum(t["n"] for t in T)} canvases in {len(T)} sets, {sum(t["i"] for t in T):.0f} cm² of painted ink. No training starts before this is reviewed.</p>
<h2>What most needs your eye</h2><ol>{top}</ol>
<h2>All sets</h2><div class=wrap><table><tr><th>Scroll, source<th>Painted by<th>Over what<th>Class<th class=num>Canvases<th class=num>Ink cm²<th class=num>Blank cm²<th class=num>Paint known to training<th>Share of the tests' crops<th>Position check<th class=num>Net C / p4-1<th>Known doubts<th>Status</tr>{rows}</table></div>
<p class=dim>Class a: an infrared photograph. b: by hand. c: by hand over a model's map. A question mark: not recorded. Areas are what is painted on the canvases; canvases of a set can overlap. Position score: the share of the map's ink that falls in the paint, less the share of its blank that does; 0 is chance, 1 is perfect. The map may come from a net that saw some of these labels, so a good score vouches for the place, not for the ink. Net C / p4-1: how well the best test's net and the older p4-1 tell the set's ink from its blank (.5 is chance). C trained on these sets, the two of PHerc0814 excepted, so it shows how well it fits them, not that they are right; p4-1 never saw them. Studio's paint follows models' maps, so there it may be models agreeing with models.</p>
<h2>How to read the pictures</h2><p>The scan is flattened along the written face, seen from the reader's side. Ink rarely shows in it at 9 um: judge the shapes, the papyrus under them and the map. At a hole or a torn edge the paint has nothing under it.</p>
<p class=key><i style="color:var(--ink)"></i>paint<i style="color:var(--bl)"></i>edge of what was called blank<i style="color:var(--un)"></i>marked, but unknown to the training set (switch it on: Unknown to training)<br>Outside the blue line nothing was said. In the ink map white is ink, black is blank and grey is no map.</p>
<p>Verdicts stay in this browser. Export them when you are done; the file is read back into the sets. Keys: K keep, D drop, U unsure (the canvas at the top of the window), N next, P previous, L outlines, Y unknown.</p></header>
<div id=bar><label>Set <select id=set></select></label><label>Show <select id=fil><option value=all>all</option><option value=todo>not judged</option><option value=doubt>doubtful</option><option value=nomap>no map</option><option value=keep>keep</option><option value=drop>drop</option><option value=unsure>unsure</option></select></label><button id=lab aria-pressed=true>Outlines</button><button id=unk aria-pressed=false>Unknown to training</button><label>Size <select id=zoom><option value=.5>half</option><option value=1 selected>normal</option><option value=1.5>1.5</option><option value=2>double</option></select></label><span id=cnt role=status></span><button id=exp>Export verdicts</button><label>Read back <input id=imp type=file accept=.tsv></label><span id=msg role=status></span></div>
<main id=list></main><script>const T={json.dumps(T)},D={json.dumps(D)};{JS}</script></html>""")
print(len(T), "sets", sum(t["n"] for t in T), "canvases; index.html", os.path.getsize(R + "/review/index.html") // 1024, "KB")
