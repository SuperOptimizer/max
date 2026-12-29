{
const $=i=>document.getElementById(i),UM=9.362,VETO=40/UM,T=512,ST=8192,DOC=4096,CP=32,st=$("stage"),A=$("ct"),B=$("ov"),a=A.getContext("2d"),b=B.getContext("2d");
const mem={get(k){try{return localStorage.getItem("ism-"+k)}catch{return null}},set(k,v){try{localStorage.setItem("ism-"+k,v);return true}catch{return false}}};
const INK=[37,185,255],NO=[255,210,60],UN=[201,139,255],NET=[255,75,51],COL=["",...[INK,NO,UN].map(c=>`rgba(${c},.95)`)];
/* Z: the strip on show {id, scroll, unwrap, url, ix: its index, WD, HD: pixels, packs: heads of its files, g: ground, by stretch}. All places are the strip's own pixels: X from the core outwards, Y from the lowest row; the picture shows it mirrored, as one looks at the written side.
   S: the lines {k: 1 ink, 2 no ink, 3 not sure; w: width; p: X, Y, X, Y ..; c, l, r, s: from which answer on ink grows, up to which no ink, how far, whose answer; g: 1 open ground, 3 test ground; u: the surface it was drawn on}. cells: by "i,j", 512 pixels square: C what the lines cover (1 to 3) and what grew (4 ink, 5 no ink), O the same from the small pieces */
let Z=null,S=[],cells=new Map(),old=[],tool=1,scale=.35,tx=0,ty=0,W=1,H=1,dpr=1,hide=false,orig=false,mx=-99,my=-99,undo=[],redo=[],tv=1,clock=0,busy=0,whole=false,been=[];
const turned={},turn=()=>!!Z&&(turned[Z.id]??!!Z.turn),sx=()=>turn()?scale:-scale,sy=()=>turn()?-scale:scale,im=(x,y)=>[(x-tx)/sx(),(y-ty)/sy()];
const width=()=>.04*Math.pow(12.5,$("size").value/100)*1000/UM,now=()=>({w:Math.round(width()*2)/2,c:+$("cut").value,l:+$("low").value,r:+$("reach").value,s:$("src").value}),R=q=>q.r*10/UM;
const docs={},dirty=new Set(),todo=[];let db=null,answered=false,saving=false,timer=0,ver=0;

/* tiles: one of layer n and level l lies in the file of stretch k, row y, place q */
const tiles=new Map(),wants=new Map(),file=(z,k)=>`${z.url}/${z.ix.done[k].file||"k"+String(k).padStart(4,"0")+".flat"}`;
function head(k){let p=Z.packs.get(k);if(!p){const d=Z.ix.done[k],z=Z;p=(async()=>{const r=await fetch(file(z,k),{headers:{Range:`bytes=0-${d.head-1}`}});if(!r.ok)throw Error(r.status);const h=JSON.parse(new TextDecoder().decode((await r.arrayBuffer()).slice(17,d.head))),m={};let o=d.head;for(const[n,l]of Object.entries(h.lens)){m[n]={l,o:l.map(v=>{const q=o;o+=v;return q})}}return m})();Z.packs.set(k,p);p.catch(()=>z.packs.delete(k))}return p}
const wide=l=>Math.max(1,16>>l),name=(n,l,k,y,q)=>`${n}${l}/${k}/${y}/${q}`;
function tile(n,l,k,y,q,ask=true){const i=name(n,l,k,y,q),t=tiles.get(i);if(t){t.used=++clock;return t.ok?t:null}if(ask&&Z.ix.done[k])wants.set(i,[n,l,k,y,q]);return null}
async function load(run){   /* tiles that lie one after another in a file, in one request */
  const z=Z,[n,l,k,y,q0]=run[0],ids=run.map(v=>name(...v));for(const i of ids)tiles.set(i,{ok:false,used:++clock});
  try{
    const m=(await head(k))[n+l],i0=y*wide(l)+q0,o=m.o[i0],e=i0+run.length-1,len=m.o[e]+m.l[e]-o;let u=null;
    if(len){const r=await fetch(file(z,k)+"?"+o,{headers:{Range:`bytes=${o}-${o+len-1}`}})   /* (a name of its own for each: the browser keeps them side by side) */
   ;if(r.status!==206)throw Error(r.status);u=await r.arrayBuffer()}
    if(z!==Z)return;
    for(let j=0;j<run.length;j++){const s=m.o[i0+j]-o,L=m.l[i0+j],t={ok:true,used:++clock,img:null,raw:null};if(L){t.img=await createImageBitmap(new Blob([u.slice(s,s+L)],{type:"image/webp"}));t.w=t.img.width;t.h=t.img.height;if(n==="n"){const c=document.createElement("canvas");c.width=t.w;c.height=t.h;const g=c.getContext("2d",{willReadFrequently:true});g.drawImage(t.img,0,0);t.raw=g.getImageData(0,0,t.w,t.h).data;t.img.close();t.img=null}}if(z===Z)tiles.set(ids[j],t)}
  }catch(x){for(const i of ids)tiles.delete(i);setTimeout(draw,1500);if(z===Z)tip("Some of the picture did not load. Trying again.");return}
  if(tiles.size>900){const L=[...tiles].filter(v=>v[1].ok).sort((p,q)=>p[1].used-q[1].used);for(const[i,t]of L.slice(0,250)){t.img&&t.img.close&&t.img.close();tiles.delete(i)}}
}
function pump(){
  while(busy<8&&wants.size){
    const v=wants.values().next().value,run=[v],[n,l,k,y,q]=v;wants.delete(name(...v));for(let j=q+1;j<wide(l)&&run.length<6;j++){const i=name(n,l,k,y,j);if(!wants.has(i))break;run.push(wants.get(i));wants.delete(i)}
    busy++;load(run).finally(()=>{busy--;if(todo.length)settle();draw();pump()});
  }
}
/* the readers' answers in red, at the level they came in */
function red(t){
  if(t.tv===tv)return t.red;t.tv=tv;const n=t.w*t.h;if(!t.red){t.red=document.createElement("canvas");t.red.width=t.w;t.red.height=t.h}const g=t.red.getContext("2d"),q=g.createImageData(t.w,t.h),D=new Uint32Array(q.data.buffer),r=t.raw,al=$("alpha").value/100,rgba=x=>((Math.round(x*255)<<24)|(NET[2]<<16)|(NET[1]<<8)|NET[0])>>>0,net=rgba(al),dim=rgba(al*.4),dis=$("dis").checked,s=$("src").value,c=$("cut").value*2.54;
  for(let i=0,j=0;i<n;i++,j+=4){const u=r[j],v=r[j+1],w=r[j+2];if(!u){D[i]=0;continue}const p=s==="m"?(u+v+w)/3:r[j+ +s],m=dis&&Math.max(u,v,w)>=128&&Math.min(u,v,w)<=97;D[i]=m?((i%t.w+(i/t.w|0))%6<3?net:p>=c?dim:0):p>=c?net:0}
  g.putImageData(q,0,0);return t.red;
}

/* ground: cells of 32 pixels: 0 nothing counted, 1 open, 2 barred, 3 test */
const code=(X,Y)=>{if(X<0||Y<0||X>=Z.WD||Y>=Z.HD)return-1;const k=X/ST|0,g=Z.g[k];return!Z.ix.done[k]||!g?-1:g.v[(Y/CP|0)*g.w+((X-k*ST)/CP|0)]??0};
async function ground(z,k,u){
  const i=new Image();i.src=u;await i.decode();const c=document.createElement("canvas");c.width=i.width;c.height=i.height;const g=c.getContext("2d",{willReadFrequently:true});g.drawImage(i,0,0);const d=g.getImageData(0,0,i.width,i.height),v=new Uint8Array(i.width*i.height),D=new Uint32Array(d.data.buffer);
  for(let j=0;j<v.length;j++){v[j]=Math.round(d.data[4*j]/80);const x=j%i.width,y=j/i.width|0;D[j]=v[j]===2?((x+y)%4<2?0xc0908a8a:0x90706a6a)>>>0:v[j]===3&&(x+y)%8<1?0x3cffffff:0}
  g.putImageData(d,0,0);z.g[k]={w:i.width,h:i.height,v,c};
}

/* where the surface is not to be trusted: cells of 32 pixels, 2: no papyrus can lie as it does there, 1: other sheets pressed against it */
async function trust(z,k,u){
  const i=new Image();i.src=u;await i.decode();const c=[1,2].map(()=>{const c=document.createElement("canvas");c.width=i.width;c.height=i.height;return c}),g=c[0].getContext("2d",{willReadFrequently:true});g.drawImage(i,0,0);const d=g.getImageData(0,0,i.width,i.height),v=new Uint8Array(i.width*i.height);for(let j=0;j<v.length;j++)v[j]=Math.round(d.data[4*j]/80);
  for(const n of[1,2]){const q=new ImageData(i.width,i.height),D=new Uint32Array(q.data.buffer);for(let j=0;j<v.length;j++)if(v[j]===n)D[j]=n===2?0x3c7fd08a:0x30b0d8b8;c[n-1].getContext("2d").putImageData(q,0,0)}
  z.t[k]={w:i.width,h:i.height,v,c};
}
const doubt=(X,Y)=>{const k=X/ST|0,g=Z.t[k];return g?g.v[(Y/CP|0)*g.w+((X-k*ST)/CP|0)]||0:0};
/* what a line runs over: 1 pressed sheets, 2 ground whose surface no papyrus could have, 3 both */
function over(s){let o=0;for(let i=0;i<s.p.length;i+=2){const j=Math.max(0,i-2),x=s.p[j],y=s.p[j+1],n=Math.max(1,Math.ceil(Math.hypot(s.p[i]-x,s.p[i+1]-y)/12));for(let q=0;q<=n;q++)o|=doubt(x+(s.p[i]-x)*q/n,y+(s.p[i+1]-y)*q/n)}return o}

/* drawing. Tiles end on whole pixels of the screen, so that no seam shows */
function lay(g,img,X0,Y0,X1,Y1,s){const u=sx(),v=sy(),p=(tx+u*X0)*dpr,q=(tx+u*X1)*dpr,r=(ty+v*Y0)*dpr,t=(ty+v*Y1)*dpr,L=Math.round(Math.min(p,q)),e=Math.round(Math.max(p,q)),o=Math.round(Math.min(r,t)),f=Math.round(Math.max(r,t));if(e<=0||f<=0||L>=W*dpr||o>=H*dpr||e<=L||f<=o)return;g.setTransform(u<0?-1:1,0,0,v<0?-1:1,u<0?e:L,v<0?f:o);s?g.drawImage(img,...s,0,0,e-L,f-o):g.drawImage(img,0,0,e-L,f-o)}
function seen(){const p=im(0,0),q=im(W,H);return[Math.max(0,Math.min(p[0],q[0])),Math.max(0,Math.min(p[1],q[1])),Math.min(Z.WD,Math.max(p[0],q[0])),Math.min(Z.HD,Math.max(p[1],q[1]))]}
/* every tile of a layer in the window; where one is not there yet, a coarser one that is */
function sheet(w,n,l,top,f){
  const s=T<<l;
  for(let k=w[0]/ST|0;k*ST<w[2];k++){if(!Z.ix.done[k])continue;const u=Math.max(0,w[0]-k*ST),v=Math.min(ST,w[2]-k*ST);
    for(let y=w[1]/s|0;y*s<w[3];y++)for(let q=Math.min(wide(l)-1,u/s|0);q<wide(l)&&q*s<v;q++){
      const t=tile(n,l,k,y,q);if(t){if(t.w)f(t,k*ST+q*s,y*s,k*ST+q*s+(t.w<<l),y*s+(t.h<<l));continue}
      for(let m=l+1;m<=top;m++){const d=m-l,Q=Math.min(q>>d,wide(m)-1),Y=y>>d,p=tile(n,m,k,Y,Q,m===top);if(!p)continue;if(p.w){const c=T>>d,x0=(q-(Q<<d))*c,y0=(y-(Y<<d))*c;if(x0<p.w&&y0<p.h){const cw=Math.min(c,p.w-x0),ch=Math.min(c,p.h-y0);f(p,k*ST+q*s,y*s,k*ST+q*s+(cw<<m),y*s+(ch<<m),[x0,y0,cw,ch])}}break}
    }}
}
let due=false;const draw=()=>{if(!due){due=true;requestAnimationFrame(paint)}};let shown="";
function paint(){
  due=false;if(!Z||!Z.ix)return;wants.clear();keep();const w=seen(),k=scale*dpr,l=Math.min(5,Math.max(0,Math.floor(Math.log2(1/k)+.3))),n="edsba"[+$("depth").value];
  a.setTransform(1,0,0,1,0,0);a.fillStyle="#101010";a.fillRect(0,0,A.width,A.height);a.imageSmoothingEnabled=k<4;a.imageSmoothingQuality="high";
  for(let q=w[0]/ST|0;q*ST<w[2];q++)if(!Z.ix.done[q]){const x=(tx+sx()*q*ST)*dpr,x1=(tx+sx()*Math.min(Z.WD,(q+1)*ST))*dpr,y=ty*dpr,y1=(ty+sy()*Z.HD)*dpr;a.fillStyle="#4a4a4a";a.fillRect(Math.min(x,x1),Math.min(y,y1),Math.abs(x1-x),Math.abs(y1-y))}
  const put=(t,...r)=>lay(a,t.img,...r);if(n!=="s"&&l<=3)sheet(w,n,Math.max(1,l),3,put);else sheet(w,"s",l,5,put);
  b.setTransform(1,0,0,1,0,0);b.clearRect(0,0,B.width,B.height);
  if(!hide){
    b.imageSmoothingEnabled=k<2;if($("alpha").value>0)sheet(w,"n",Math.max(1,l),5,(t,...r)=>{if(t.raw)lay(b,red(t),...r)});
    b.imageSmoothingEnabled=false;for(const q in Z.g){const g=Z.g[q];if(q*ST<w[2]&&(+q+1)*ST>w[0]&&Z.ix.done[q])lay(b,g.c,q*ST,0,q*ST+g.w*CP,g.h*CP)}
    if(!orig)for(const q in Z.t){const g=Z.t[q];if(q*ST<w[2]&&(+q+1)*ST>w[0]&&Z.ix.done[q])for(const n of[1,2])if($(n===2?"bad":"near").checked)lay(b,g.c[n-1],q*ST,0,q*ST+g.w*CP,g.h*CP)}
    if(!orig){
      for(const[p,q]of Z.crust||[])if(p<w[2]&&q>w[0]){const u=tx+sx()*Math.max(p,w[0]),v=tx+sx()*Math.min(q,w[2]),y=ty+sy()*w[1],e=ty+sy()*w[3],L=Math.min(u,v);b.setTransform(dpr,0,0,dpr,0,0);b.fillStyle="rgba(226,168,92,.13)";b.fillRect(L,Math.min(y,e),Math.abs(u-v),Math.abs(e-y));if(Math.abs(u-v)>150){b.font="14px Archivo,Arial,sans-serif";b.textAlign="center";b.fillStyle="#000a";b.fillRect((u+v)/2-68,Math.min(y,e)+10,136,24);b.fillStyle="#f0c48a";b.fillText("crust, not letters",(u+v)/2,Math.min(y,e)+27)}}
      b.imageSmoothingEnabled=k<2;for(const c of cells.values()){const X=c.i*T,Y=c.j*T;if(X>=w[2]||X+T<=w[0]||Y>=w[3]||Y+T<=w[1])continue;coat(c);if(!c.n)continue;b.globalCompositeOperation="destination-out";lay(b,c.mask,X,Y,X+T,Y+T);b.globalCompositeOperation="source-over";lay(b,c.col,X,Y,X+T,Y+T)}
      b.setTransform(sx()*dpr,0,0,sy()*dpr,tx*dpr,ty*dpr);for(const s of S)if(!s.done)trace(s);if(line)trace(line);
    }
  }
  b.setTransform(dpr,0,0,dpr,0,0);
  if(mx>-50&&!st.classList.contains("pan")){const r=tool===4?6:width()/2*scale;for(const[u,c]of[[3.5,"#000a"],[1.5,"#fff"]]){b.lineWidth=u;b.strokeStyle=c;b.beginPath();b.arc(mx,my,Math.max(r,2.5),0,7);b.stroke()}}
  const mm=1000/UM*scale,u=[.1,.2,.5,1,2,5,10,20].find(v=>v*mm>60)||20;$("bar").style.width=u*mm+"px";$("bar").textContent=u+" mm";
  $("test").hidden=code(...im(mx>-50?mx:W/2,my>-50?my:H/2))!==3;$("where").textContent=(Math.max(0,Math.min(Z.WD,im(W/2,0)[0]))*UM/1e4).toFixed(1)+" cm from the core";
  const v=[w[0],w[2],Z.done,S.length,old.length,H].join();if(v!==shown){shown=v;road()}
  pump();
}
function trace(s){if(!s.p.length)return;b.lineWidth=s.w;b.lineCap=b.lineJoin="round";b.strokeStyle=COL[s.k];b.beginPath();b.moveTo(s.p[0],s.p[1]);for(let i=2;i<s.p.length;i+=2)b.lineTo(s.p[i],s.p[i+1]);if(s.p.length===2)b.lineTo(s.p[0]+.01,s.p[1]);b.stroke()}
/* a cell's marks as two pictures: where the red goes, and the marks */
function coat(c){
  if(!c.stale)return;c.stale=false;if(!c.col){c.col=document.createElement("canvas");c.mask=document.createElement("canvas");c.col.width=c.col.height=c.mask.width=c.mask.height=T}
  const g=c.col.getContext("2d"),q=g.createImageData(T,T),D=new Uint32Array(q.data.buffer),m=c.mask.getContext("2d"),e=m.createImageData(T,T),F=new Uint32Array(e.data.buffer),rgba=(v,x)=>((Math.round(x*255)<<24)|(v[2]<<16)|(v[1]<<8)|v[0])>>>0,L=[0,rgba(INK,.95),rgba(NO,.95),rgba(UN,.95),rgba(INK,.42),rgba(NO,.3)];
  c.n=0;for(let i=0;i<T*T;i++){const v=c.C[i]||(c.O?c.O[i]:0);if(v){D[i]=L[v];F[i]=0xff000000;c.n++}}g.putImageData(q,0,0);m.putImageData(e,0,0);
}
const cell=(i,j)=>{const k=i+","+j;let c=cells.get(k);if(!c)cells.set(k,c={i,j,C:new Uint8Array(T*T),O:null,n:0,stale:true,sum:new Float64Array(6)});return c};

/* the whole strip in one row */
function road(){
  const c=$("wc"),w=$("way").clientWidth,h=$("way").clientHeight,g=c.getContext("2d");if(c.width!==w*dpr||c.height!==h*dpr){c.width=w*dpr;c.height=h*dpr}g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h);if(!Z)return;
  const x=X=>turn()?X/Z.WD*w:w-X/Z.WD*w,top=8,low=h-20;g.fillStyle="#4a4a4a";g.fillRect(0,top,w,low-top);
  for(const k in Z.ix.done){const d=Z.ix.done[k],p=x(k*ST),q=x(Math.min(Z.WD,(+k+1)*ST));g.fillStyle="#262626";g.fillRect(Math.min(p,q)-.3,top,Math.abs(p-q)+.6,low-top);g.fillStyle="#ff4b33";d.ink.forEach((v,i)=>{const u=x(k*ST+i*512),e=x(k*ST+(i+1)*512),y=Math.min(1,v/.2)*(low-top);g.fillRect(Math.min(u,e),low-y,Math.max(.6,Math.abs(u-e)),y)})}
  g.fillStyle="rgba(226,168,92,.35)";for(const[p,q]of Z.crust||[])g.fillRect(Math.min(x(p),x(q)),top,Math.abs(x(p)-x(q)),low-top);
  g.fillStyle="#25b9ff";for(const s of S)g.fillRect(x(s.p[0])-1,1,2,6);for(const o of old)g.fillRect(x(o.left+768)-1,1,2,6);
  const v=seen(),p=Math.min(x(v[0]),x(v[2])),q=Math.max(x(v[0]),x(v[2]));g.strokeStyle="#fff";g.lineWidth=2;g.strokeRect(p,top-1,Math.max(3,q-p),low-top+2);
  g.fillStyle="#bbb";g.font="12px Archivo,Arial,sans-serif";g.textAlign="center";const m=Z.WD*UM/1e6;for(let i=0;i<=m;i+=m>4?1:.5)g.fillText(i+" m",Math.min(w-14,Math.max(14,x(i*1e6/UM))),h-6);
  $("way").setAttribute("aria-valuenow",Math.round((v[0]+v[2])/2/Z.WD*100));
}
const crust=X=>(Z.crust||[]).some(c=>X>=c[0]&&X<c[1]);
const mid=X=>{tx=W/2-sx()*X;draw()};
{let on=false;const w=$("way"),f=e=>{const r=w.getBoundingClientRect(),u=Math.min(1,Math.max(0,(e.clientX-r.left)/r.width));if(Z&&Z.ix)mid((turn()?u:1-u)*Z.WD)};w.onpointerdown=e=>{on=true;w.setPointerCapture(e.pointerId);f(e)};w.onpointermove=e=>{if(on)f(e)};w.onpointerup=w.onpointercancel=()=>{on=false}}

/* the view stays on the strip */
function keep(){
  const u=Z.WD*scale,v=Z.HD*scale,p=Math.min(tx,tx+sx()*Z.WD),q=Math.min(ty,ty+sy()*Z.HD),P=u<W?(W-u)/2:Math.min(W*.5,Math.max(W*.5-u,p)),Q=v<H?(H-v)/2:Math.min(24,Math.max(H-v-24,q));tx+=P-p;ty+=Q-q;
}
function zoom(f,x,y){const s=Math.min(16,Math.max(Math.min(.05,H/Z.HD*.9),scale*f)),p=im(x,y);scale=s;tx=x-sx()*p[0];ty=y-sy()*p[1];whole=false;ui();draw()}
function fit(){const p=im(W/2,H/2);whole=!whole;scale=whole?H/Z.HD*.97:W/5341;tx=W/2-sx()*p[0];ty=H/2-sy()*p[1];ui();draw()}
let first=true;const ro=new ResizeObserver(()=>{const c=Z&&Z.ix?im(W/2,H/2):null;W=st.clientWidth;H=st.clientHeight;dpr=Math.min(2,devicePixelRatio||1);for(const q of[A,B]){q.width=W*dpr;q.height=H*dpr}if(c&&!first){tx=W/2-sx()*c[0];ty=H/2-sy()*c[1]}shown="";if(Z&&Z.ix&&!first)paint()});ro.observe(st);

/* where a tube round a line lies: f(index) for every pixel of the window within r of it */
function tube(p,r,w,f){
  const N=w[2]-w[0];
  for(let i=0;i<p.length;i+=2){
    const x0=p[i],y0=p[i+1],j=i+2<p.length?i+2:i,x1=p[j],y1=p[j+1];if(i&&j===i)break;
    const X0=Math.max(w[0],Math.floor(Math.min(x0,x1)-r)),X1=Math.min(w[2],Math.ceil(Math.max(x0,x1)+r)+1),Y0=Math.max(w[1],Math.floor(Math.min(y0,y1)-r)),Y1=Math.min(w[3],Math.ceil(Math.max(y0,y1)+r)+1),dx=x1-x0,dy=y1-y0,l=dx*dx+dy*dy||1,q=r*r;
    for(let y=Y0;y<Y1;y++)for(let x=X0;x<X1;x++){const t=Math.min(1,Math.max(0,((x+.5-x0)*dx+(y+.5-y0)*dy)/l)),u=x+.5-x0-t*dx,v=y+.5-y0-t*dy;if(u*u+v*v<=q)f((y-w[1])*N+x-w[0])}
  }
}
const span=(p,r)=>{let k=[1e9,1e9,0,0];for(let i=0;i<p.length;i+=2){k[0]=Math.min(k[0],p[i]);k[1]=Math.min(k[1],p[i+1]);k[2]=Math.max(k[2],p[i]);k[3]=Math.max(k[3],p[i+1])}return wider(k,r)};
const wider=(k,r)=>[Math.max(0,Math.floor(k[0]-r)),Math.max(0,Math.floor(k[1]-r)),Math.min(Z.WD,Math.ceil(k[2]+r)+1),Math.min(Z.HD,Math.ceil(k[3]+r)+1)],meet=(k,m)=>k[0]<m[2]&&m[0]<k[2]&&k[1]<m[3]&&m[1]<k[3];
/* the answers of the nets named in need in a window: each half-size pixel's, carried up straight between the middles of four; 0 where its own was not read. null: not all here yet, and asked for */
function answers(w,need){
  const h=[w[0]-2>>1,w[1]-2>>1,(w[2]+3>>1)+1,(w[3]+3>>1)+1],nx=h[2]-h[0],ny=h[3]-h[1],F={};let miss=false;for(const s of need)F[s]=new Float32Array(nx*ny);const got=new Uint8Array(nx*ny);
  for(let i=Math.max(0,h[0])>>9;i<<9<h[2]&&i<<10<Z.WD;i++)for(let j=Math.max(0,h[1])>>9;j<<9<h[3]&&j<<10<Z.HD;j++){
    const k=i>>3;if(!Z.ix.done[k])continue;const t=tile("n",1,k,j,i&7);if(!t){miss=true;continue}if(!t.raw)continue;const r=t.raw;
    for(let y=Math.max(h[1],j<<9);y<Math.min(h[3],(j<<9)+t.h);y++)for(let x=Math.max(h[0],i<<9);x<Math.min(h[2],(i<<9)+t.w);x++){const q=((y&511)*t.w+(x&511))*4,o=(y-h[1])*nx+x-h[0];got[o]=r[q]?1:0;for(const s of need)F[s][o]=s==="m"?(r[q]+r[q+1]+r[q+2])/3:r[q+ +s]}}
  if(miss)return null;const N=w[2]-w[0],M=w[3]-w[1],P={};
  for(const s of need){const f=F[s],p=P[s]=new Float32Array(N*M);for(let y=0;y<M;y++){const Y=(y+w[1]+.5)/2-.5-h[1],y0=Math.floor(Y),v=Y-y0,gy=(y+w[1]>>1)-h[1];for(let x=0;x<N;x++){const X=(x+w[0]+.5)/2-.5-h[0],x0=Math.floor(X),u=X-x0,o=y0*nx+x0;if(got[gy*nx+(x+w[0]>>1)-h[0]])p[y*N+x]=(1-v)*((1-u)*f[o]+u*f[o+1])+v*((1-u)*f[o+nx]+u*f[o+nx+1])}}}
  return P;
}
/* lines and growth anew inside a window. From every pixel of a line to its neighbours, on and on, over ground where the nets agree with the line, at most r far along that ground; steps cost 5 and 7 (1 and 1.4 pixels). Growth keeps 40 um from lines of another kind and stays on its own kind of ground */
function grow(want){
  let far=0;for(const s of S)far=Math.max(far,R(s));const w=wider(want,far+3),L=S.filter(s=>meet(span(s.p,s.w/2+VETO),w)),P=answers(w,new Set(L.filter(s=>s.k<3).map(s=>s.s)));if(!P)return false;
  const nx=w[2]-w[0],ny=w[3]-w[1],n=nx*ny,m=new Uint8Array(n),V=new Uint8Array(n),G=new Uint8Array(n),I=new Int16Array(n).fill(-1);
  for(const s of L){const bit=s.k===1?2:s.k===2?1:3;tube(s.p,s.w/2+VETO,w,i=>{V[i]|=bit})}const K=new Map();
  for(const s of L){const e=s.k>2?0:[s.k,s.c,s.l,s.r,s.s,s.g].join();if(e&&!K.has(e))K.set(e,[K.size,s]);const q=e?K.get(e)[0]:-1;tube(s.p,s.w/2,w,i=>{m[i]=s.k;I[i]=q})}
  for(const[id,s]of[...K.values()].sort((p,q)=>p[1].k-q[1].k)){
    const D=Math.round(R(s)*5),d=new Uint16Array(n).fill(65535),F=Array.from({length:D+1},()=>[]),p=P[s.s],c=s.c*2.54,l=s.l*2.54+1,k=s.k,g=s.g;for(let i=0;i<n;i++)if(I[i]===id){d[i]=0;F[0].push(i)}
    for(let t=0;t<=D;t++)for(const j of F[t]){
      if(d[j]!==t)continue;const x=j%nx,y=(j-x)/nx;
      for(let v=-1;v<2;v++)for(let u=-1;u<2;u++){if(!u&&!v)continue;const X=x+u,Y=y+v;if(X<0||Y<0||X>=nx||Y>=ny)continue;const o=t+(u&&v?7:5),q=Y*nx+X;if(o>D||o>=d[q]||m[q]||V[q]&k||!(p[q]>0)||(k===1?p[q]<c:p[q]>l))continue;const z=code(X+w[0],Y+w[1]);if(z!==g&&z!==0)continue;d[q]=o;F[o].push(q)}
    }
    for(let i=0;i<n;i++)if(d[i]!==65535&&d[i]>0)G[i]=k+3;
  }
  for(let i=want[0]>>9;i<<9<want[2];i++)for(let j=want[1]>>9;j<<9<want[3];j++){
    const x0=Math.max(want[0],i<<9),x1=Math.min(want[2],(i<<9)+T),y0=Math.max(want[1],j<<9),y1=Math.min(want[3],(j<<9)+T);let any=cells.has(i+","+j);if(!any)for(let y=y0;y<y1&&!any;y++)for(let x=x0;x<x1;x++){const q=(y-w[1])*nx+x-w[0];if(m[q]||G[q]){any=true;break}}if(!any)continue;
    const c=cell(i,j);let ch=false;for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){const q=(y-w[1])*nx+x-w[0],o=(y&511)*T+(x&511),v=m[q]||G[q];if(c.C[o]!==v){c.sum[c.C[o]]--;c.sum[v]++;c.C[o]=v;ch=true}}if(ch){c.stale=true;dirty.add(i>>3)}
  }
  return true;
}
/* windows that wait for the nets' answers */
function anew(s,w=s.w){todo.push({w:wider(span(s.p,w/2+VETO+2),Math.max(100,s.r)*10/UM+4),s})}
function settle(){for(let i=0;i<todo.length;){const t=todo[i];if(grow(t.w)){t.s.done=true;todo.splice(i,1)}else i++}pump();if(!todo.length)ui();draw()}

/* a line under way */
let line=null;
function start(x,y){const g=code(x,y);if(g===-1)return tip("This stretch is not drawn yet."),false;if(g===2)return tip("Held back: nobody draws here."),false;line={k:tool,p:[],g:g||0,u:Z.ix.surface||"laid",...now()};more(x,y);return true}
function more(x,y){const p=line.p,n=p.length;x=Math.round(x*2)/2;y=Math.round(y*2)/2;if(line.stop)return;const g=code(x,y);if(g===2||g===-1||(g&&line.g&&g!==line.g)){line.stop=true;tip(g===2?"Held back: the line ends here.":g===-1?"Not drawn yet: the line ends here.":"The line ends where the test ground begins or ends.");return}if(g&&!line.g)line.g=g;if(n&&Math.hypot(x-p[n-2],y-p[n-1])<2)return;p.push(x,y);draw()}
function thin(p){   /* points that lie less than half a pixel off the line of the others go (Douglas and Peucker) */
  const n=p.length/2,k=new Uint8Array(n),Q=[[0,n-1]];k[0]=k[n-1]=1;
  while(Q.length){const[i,j]=Q.pop();let m=.5,at=-1;const x=p[2*i],y=p[2*i+1],dx=p[2*j]-x,dy=p[2*j+1]-y,l=dx*dx+dy*dy||1;for(let q=i+1;q<j;q++){const t=Math.min(1,Math.max(0,((p[2*q]-x)*dx+(p[2*q+1]-y)*dy)/l)),e=Math.hypot(p[2*q]-x-t*dx,p[2*q+1]-y-t*dy);if(e>m){m=e;at=q}}if(at>0){k[at]=1;Q.push([i,at],[at,j])}}
  return p.filter((_,i)=>k[i>>1]);
}
const home=s=>s.p[0]/DOC|0,add=(s,i=S.length)=>{S.splice(i,0,s);s.done=false;dirty.add(home(s));anew(s);settle()},drop=s=>{const i=S.indexOf(s);if(i>=0)S.splice(i,1);dirty.add(home(s));anew(s);settle();return i};
function end(){const s=line;line=null;if(!s||!s.p.length)return;s.p=thin(s.p);s.g=s.g||1;delete s.stop;add(s);did({t:"add",s})}
function take(x,y){   /* the line nearest to a place goes */
  let m=null,e=Math.max(14/scale,6);for(const s of S)for(let i=0;i<s.p.length;i+=2){const j=Math.min(i+2,s.p.length-2),x0=s.p[i],y0=s.p[i+1],dx=s.p[j]-x0,dy=s.p[j+1]-y0,l=dx*dx+dy*dy||1,t=Math.min(1,Math.max(0,((x-x0)*dx+(y-y0)*dy)/l)),q=Math.hypot(x-x0-t*dx,y-y0-t*dy)-s.w/2;if(q<=e){e=q;m=s}}
  if(m){const i=drop(m);did({t:"del",s:m,i})}else{const c=cells.get((x>>9)+","+(y>>9));if(c&&c.O&&c.O[(y&511)*T+(x&511)])tip("This line was drawn on a small piece. Change it there.")}
}
const did=u=>{undo.push(u);if(undo.length>300)undo.shift();redo=[];touch();ui()};
const wear=(s,v)=>{const o=Math.max(s.w,v.w);Object.assign(s,v);dirty.add(home(s));anew(s,o);settle()};
function step(f,t,back){
  if(line)return;const u=f.pop();if(!u)return;
  if(u.t==="set")wear(u.s,back?u.a:u.b);else if((u.t==="add")===back)u.i=drop(u.s);else add(u.s,u.i<0?undefined:u.i);
  const p=u.s.p,w=seen();if(p[0]<w[0]||p[0]>w[2]||p[1]<w[1]||p[1]>w[3]){tx=W/2-sx()*p[0];ty=H/2-sy()*p[1]}
  t.push(u);touch();ui();
}

/* pointers */
const pt=new Map();let pinch=null,pan=null,last=null,isPen=false,space=false;
const at=e=>{const r=st.getBoundingClientRect();return[e.clientX-r.left,e.clientY-r.top]};
st.addEventListener("contextmenu",e=>e.preventDefault());
st.addEventListener("pointerdown",e=>{
  e.preventDefault();if(document.activeElement&&document.activeElement.blur)document.activeElement.blur();try{st.setPointerCapture(e.pointerId)}catch{}const p=at(e);pt.set(e.pointerId,p);if(e.pointerType==="pen")isPen=true;[mx,my]=p;if(!Z||!Z.ix)return;
  if(pt.size===2){line=null;last=pan=null;const[u,v]=[...pt.values()];pinch=[Math.hypot(u[0]-v[0],u[1]-v[1]),(u[0]+v[0])/2,(u[1]+v[1])/2];return}
  if(pt.size>2)return;
  if(space||e.button===1||e.button===2||(isPen&&e.pointerType==="touch")){pan=p;return}
  if(e.button)return;const q=im(...p);if(tool===4){take(...q);return}if(start(...q))last=q;draw();
});
st.addEventListener("pointermove",e=>{
  const p=at(e);if(e.pointerType!=="touch"||pt.has(e.pointerId))[mx,my]=p;
  if(pt.has(e.pointerId)){
    pt.set(e.pointerId,p);
    if(pinch&&pt.size>=2){const[u,v]=[...pt.values()],d=Math.hypot(u[0]-v[0],u[1]-v[1]),x=(u[0]+v[0])/2,y=(u[1]+v[1])/2;tx+=x-pinch[1];ty+=y-pinch[2];zoom(d/(pinch[0]||1),x,y);pinch=[d,x,y];return}
    if(pan){tx+=p[0]-pan[0];ty+=p[1]-pan[1];pan=p}
    else if(last&&line)for(const c of(e.getCoalescedEvents&&e.getCoalescedEvents().length?e.getCoalescedEvents():[e]))more(...im(...at(c)));
  }
  draw();
});
const up=e=>{pt.delete(e.pointerId);if(pt.size<2)pinch=null;if(!pt.size){pan=null;if(last){last=null;end()}}if(e.pointerType==="touch"){mx=-99;draw()}};
st.addEventListener("pointerup",up);st.addEventListener("pointercancel",up);st.addEventListener("pointerleave",()=>{if(!pt.size){mx=-99;draw()}});
st.addEventListener("wheel",e=>{e.preventDefault();if(!Z||!Z.ix||line)return;const m=e.deltaMode?30:1;if(e.ctrlKey||e.metaKey)zoom(Math.exp(-Math.max(-60,Math.min(60,e.deltaY*m))/(Math.abs(e.deltaY)<40?110:300)),...at(e));else{tx-=(e.shiftKey&&!e.deltaX?e.deltaY:e.deltaX)*m;ty-=e.shiftKey&&!e.deltaX?0:e.deltaY*m;draw()}},{passive:false});
{let g=1;st.addEventListener("gesturestart",e=>{e.preventDefault();g=1});st.addEventListener("gesturechange",e=>{e.preventDefault();if(pt.size<2&&Z&&Z.ix){zoom(e.scale/g,...at(e));g=e.scale}});st.addEventListener("gestureend",e=>e.preventDefault())}   /* (Safari's pinch) */

/* controls */
let told=0;function tip(t){$("tip").textContent=t;$("tip").hidden=false;clearTimeout(told);told=setTimeout(()=>{$("tip").hidden=true},2600)}
function pick(t){if(line)return;tool=t;ui();draw()}
const mm2=n=>{const v=n*UM*UM/1e6;return v<10?v.toFixed(1):v.toFixed(0)};
function ui(){
  for(const q of document.querySelectorAll(".tools button"))q.setAttribute("aria-pressed",+q.dataset.t===tool);
  $("sizeo").textContent=(width()*UM/1000).toFixed(2)+" mm";$("reacho").textContent=($("reach").value/100).toFixed(2)+" mm";$("cuto").textContent=$("cut").value+" %";$("lowo").textContent=$("low").value+" %";$("alphao").textContent=$("alpha").value+" %";$("cono").textContent=$("con").value+" %";
  $("deptho").textContent=["56 µm above","28 µm above","at the surface","28 µm below","56 µm below"][$("depth").value];
  $("undo").disabled=!undo.length;$("redo").disabled=!redo.length;$("hide").setAttribute("aria-pressed",hide);$("hide").textContent=hide?"Show":"Hide";$("turn").setAttribute("aria-pressed",turn());$("fit").textContent=whole?"Rows":"Fit";
  const n=[0,0,0,0,0,0];for(const c of cells.values())for(let i=1;i<6;i++)n[i]+=c.sum[i];
  $("sum").textContent=S.length?`${S.length} ${S.length===1?"line":"lines"} on this strip. Ink: ${mm2(n[1])} mm² drawn, ${mm2(n[4])} grown. No ink: ${mm2(n[2])} drawn, ${mm2(n[5])} grown.`:"No line on this strip yet.";
}
$("pens").onclick=e=>{const q=e.target.closest("button");if(q)pick(+q.dataset.t)};
$("depth").oninput=()=>{ui();draw()};$("alpha").oninput=$("dis").onchange=()=>{tv++;ui();draw()};$("bad").onchange=$("near").onchange=()=>draw();$("con").oninput=()=>{A.style.filter=`contrast(${$("con").value/100})`;ui()};
/* the four sliders and the choice of net: the last line drawn follows them, at the pace of the screen */
let from=null,slow=0;const follow=()=>{slow=0;if(from)wear(from.s,now())},slide=()=>{tv++;ui();draw();const u=undo[undo.length-1],s=u&&u.t!=="del"?u.s:null;if(!s)return;if(!from||from.s!==s){const{w,c,l,r,s:q}=s;from={s,a:{w,c,l,r,s:q}}}if(!slow)slow=requestAnimationFrame(follow)},rest=()=>{if(slow){cancelAnimationFrame(slow);follow()}if(from){const f=from;from=null;did({t:"set",s:f.s,a:f.a,b:now()})}};
for(const i of["size","cut","low","reach"]){$(i).oninput=slide;$(i).onchange=rest}$("src").onchange=()=>{slide();rest()};
$("undo").onclick=()=>step(undo,redo,true);$("redo").onclick=()=>step(redo,undo,false);$("fit").onclick=fit;$("hide").onclick=()=>{hide=!hide;ui();draw()};
$("turn").onclick=()=>{const c=im(W/2,H/2);turned[Z.id]=!turn();tx=W/2-sx()*c[0];ty=H/2-sy()*c[1];shown="";ui();draw()};
/* the next place where the nets see most, best first, none where lines are */
function next(){
  if(!Z||!Z.ix)return;const L=[];for(const k in Z.ix.done){const v=Z.ix.done[k].ink;for(let i=1;i<15;i++){const X=k*ST+(i+.5)*512;if(!crust(X)&&!crust(X-2000)&&!crust(X+2000))L.push([(v[i-1]+v[i]+v[i+1])/3,X])}}L.sort((p,q)=>q[0]-p[0]);const lines=[...S.map(s=>s.p[0]),...old.map(o=>o.left+768)];let t=L.find(q=>q[0]<.35&&!been.some(x=>Math.abs(x-q[1])<3500)&&!lines.some(x=>Math.abs(x-q[1])<2500));if(!t){been=[];t=L[0]}if(!t)return;been.push(t[1]);mid(t[1]);
}
$("next").onclick=next;
addEventListener("keydown",e=>{
  if(e.target.closest&&e.target.closest("select")||(e.metaKey&&e.key!=="z"))return;const k=e.key.toLowerCase(),r=e.target.type==="range";if(!Z||!Z.ix)return;
  if(k===" "){if(e.target.tagName!=="BUTTON"&&e.target.tagName!=="SUMMARY"&&e.target.type!=="checkbox"){space=true;st.classList.add("pan");draw();e.preventDefault()}}
  else if("1234".includes(k)&&!e.ctrlKey)pick(+k);else if(k==="["||k==="]"){$("size").value=+$("size").value+(k==="["?-4:4);slide();rest()}
  else if(k==="z"){e.preventDefault();e.shiftKey?step(redo,undo,false):step(undo,redo,true)}else if(k==="y"){e.preventDefault();step(redo,undo,false)}
  else if((k==="+"||k==="="||k==="-")&&!e.ctrlKey)zoom(k==="-"?.8:1.25,W/2,H/2);
  else if((k==="arrowleft"||k==="arrowright")&&!r){e.preventDefault();tx+=(k==="arrowleft"?1:-1)*W*.25;draw()}
  else if(e.repeat||e.ctrlKey)return;
  else if(k==="h"){hide=true;ui();draw()}else if(k==="o"){orig=true;draw()}else if(k==="n")next();else if(k==="f")fit();else if(k==="t")$("turn").click();
  else if((k==="arrowup"||k==="arrowdown")&&!r){e.preventDefault();$("depth").value=+$("depth").value+(k==="arrowup"?-1:1);$("depth").oninput()}
});
addEventListener("keyup",e=>{const k=e.key.toLowerCase();if(k===" "){space=false;st.classList.remove("pan");draw()}if(k==="h"){hide=false;ui();draw()}if(k==="o"){orig=false;draw()}});
addEventListener("blur",()=>{space=false;st.classList.remove("pan");if(orig){orig=false;draw()}});

/* packing: a picture: each row xor the one above, zlib, base64; the lines: JSON, zlib, base64 */
const pipe=async(u,F)=>new Uint8Array(await new Response(new Blob([u]).stream().pipeThrough(F)).arrayBuffer());
const b64=z=>{let s="";for(let i=0;i<z.length;i+=8192)s+=String.fromCharCode(...z.subarray(i,i+8192));return btoa(s)},un64=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
async function pack(e,N){const x=e.slice();for(let i=x.length-1;i>=N;i--)x[i]^=e[i-N];return b64(await pipe(x,new CompressionStream("deflate")))}
async function unpack(s,N){const x=await pipe(un64(s),new DecompressionStream("deflate"));for(let i=N;i<x.length;i++)x[i]^=x[i-N];return x}
const zip=async t=>b64(await pipe(new TextEncoder().encode(t),new CompressionStream("deflate"))),unzip=async s=>new TextDecoder().decode(await pipe(un64(s),new DecompressionStream("deflate")));

/* saving: a document for every 4,096 columns that a line or its ground touches */
const say=(t,bad)=>{$("state").textContent=t;$("state").className=bad?"bad":""},stem=z=>`${z.scroll}.${z.unwrap}.x`;
function touch(){ver++;say("Not saved yet");clearTimeout(timer);timer=setTimeout(save,1200)}
async function save(){
  clearTimeout(timer);timer=0;if(!dirty.size||!Z)return;if(saving||!answered||line||todo.length){timer=setTimeout(save,500);if(todo.length)settle();return}
  saving=true;say("Saving");const z=Z,v=ver;
  for(const k of[...dirty]){
    dirty.delete(k);const L=S.filter(s=>home(s)===k).map(o=>{const{k,w,p,c,l,r,s,g,u}=o;return{k,w,p,c,l,r,s,g,u,t:o.t??(Object.keys(z.t).length?over(o):undefined)}}),M=[],id=stem(z)+String(k).padStart(4,"0"),n=[0,0,0,0,0,0],mine=[...cells.values()].filter(c=>c.i>>3===k&&c.C.some(x=>x));
    try{
      for(const c of mine){for(let i=1;i<6;i++)n[i]+=c.sum[i];M.push([c.i*T,c.j*T,await pack(c.C,T)])}
      const d={id,form:"scribble 2",format:"places are the strip's pixels (9.362 um, node x 8): X from the core, Y from its first row; lines: JSON [{k 1 ink 2 no ink 3 not sure, w width, p X Y X Y .., c ink grows from this % of the net's answer, l no ink up to this %, r hundredths of a mm at most, s whose answer (m mean of three, 0 V3, 1 V4, 2 Studio), g 1 open ground 3 test ground, u the surface it was drawn on, t what it runs over by the geometry check of that surface: 1 sheets pressed together, 2 ground where no papyrus could lie as the surface does, 3 both}], zlib, base64, those that begin in these columns; cells: [X, Y, 512 x 512 marks: 0 no word, 1 ink, 2 no ink, 3 not sure (drawn by a person), 4 ink, 5 no ink (grown from the lines), rows xor the row above, zlib, base64]",scroll:z.scroll,unwrap:z.unwrap,surface:z.ix.surface||"laid",scan:z.ix.scan,um:UM,left:k*DOC,size:[z.HD,DOC],lines:await zip(JSON.stringify(L)),cells:M,veto_mm:.04,n:L.length,drawn_px:n.slice(1,4),grown_px:n.slice(4),test:L.some(s=>s.g===3),saved:new Date().toISOString()};
      if(db)await db.doc("labels/"+id).set(d);else if(!mem.set(id,JSON.stringify(d)))throw Error("no room in this browser");docs[id]=d;
    }catch(x){dirty.add(k);say("Could not save: "+(x&&x.message||"unknown error")+". Trying again.",true);timer=setTimeout(save,8000);saving=false;return}
  }
  saving=false;if(dirty.size||v!==ver){say("Not saved yet");timer=setTimeout(save,800)}else say(db?"Saved":"Saved in this browser only",!db);ui();
}
addEventListener("visibilitychange",()=>{if(document.hidden)save()});addEventListener("beforeunload",e=>{if(dirty.size||saving)e.preventDefault()});
/* what is stored of this strip, on to the map; the small pieces at their places */
async function apply(z){
  for(const d of Object.values(docs)){
    if(d.form==="scribble 2"&&d.id.startsWith(stem(z))){const L=JSON.parse(await unzip(d.lines)),M=[];for(const[X,Y,s]of d.cells)M.push([X,Y,await unpack(s,T)]);if(z!==Z)return;for(const s of L)S.push({...s,done:true});for(const[X,Y,m]of M){const c=cell(X/T,Y/T);c.C=m;c.sum.fill(0);for(let i=0;i<m.length;i++)c.sum[m[i]]++;c.stale=true}}
    else if(d.form==="scribble 1"&&z.small[d.id]&&d.n){const[top,left]=z.small[d.id],N=d.size||1536,m=await unpack(d.marks,N);if(z!==Z)return;old.push({id:d.id,left});for(let y=0;y<N;y++)for(let x=0;x<N;x++){const v=m[y*N+x];if(!v)continue;const X=left+N-1-x,Y=top+y,c=cell(X>>9,Y>>9);c.O=c.O||new Uint8Array(T*T);c.O[(Y&511)*T+(X&511)]=v;c.stale=true}}
  }
  shown="";ui();draw();
}
async function index(z){const r=await fetch(z.url+"/index.json",{cache:"no-store"});if(!r.ok)throw Error(r.status);const x=await r.json();if(z!==Z)return false;const q=await fetch(`${z.id}.json`,{cache:"no-store"}),g=q.ok?await q.json():{ground:{},small:{}};z.small=g.small;for(const k in g.ground)if(!z.g[k])await ground(z,k,g.ground[k]);for(const k in g.trust||{})if(!z.t[k])await trust(z,k,g.trust[k]);$("doubt").hidden=!g.trust;for(const k in x.done)if(!z.g[k])delete x.done[k];z.WD=x.width;z.HD=x.height;z.done=Object.keys(x.done).length;z.ix=x;return z===Z}
async function open(i){
  if(Z&&dirty.size){await save();if(dirty.size){say("These lines could not be saved yet, so the page stays here",true);$("scroll").value=Z.i;return}}
  const z=Z={...STRIPS[i],i,packs:new Map(),g:{},t:{},small:{},ix:null};$("scroll").value=i;tiles.clear();wants.clear();cells=new Map();S=[];old=[];undo=[];redo=[];been=[];from=null;mem.set("last",z.id);$("wait").hidden=false;$("wait").textContent="Loading the strip";
  try{if(!await index(z))return}catch(x){$("wait").textContent="The strip did not load. Reload the page to try again.";return}
  $("wait").hidden=true;$("info").textContent=`${z.scroll}, ${(z.WD*UM/1e6).toFixed(2)} m long, ${(z.HD*UM/1e3).toFixed(0)} mm high, seen from its written side; the core is on the right. The red is what Reader V3, Reader V4 and Studio predict; none of it is taught by itself.`;
  scale=W/5341;whole=false;first=false;if(answered)await apply(z);let v=null;try{v=JSON.parse(mem.get("pos-"+z.id))}catch{}if(v&&v.length===3){scale=v[2];tx=W/2-sx()*v[0];ty=H/2-sy()*v[1]}else{ty=H/2-sy()*z.HD/2;if(z.start&&z.ix.done[z.start/ST|0])mid(z.start);else next()}ui();draw();
}
const place=()=>{if(Z&&Z.ix&&!first){const p=im(W/2,H/2);mem.set("pos-"+Z.id,JSON.stringify([p[0],p[1],scale]))}};setInterval(place,2000);addEventListener("pagehide",place);
setInterval(async()=>{if(!Z||!Z.ix||document.hidden||line)return;const n=Z.done;try{if(await index(Z)&&Z.done!==n){shown="";draw()}}catch{}},60000);
$("scroll").innerHTML=STRIPS.map((s,i)=>`<option value="${i}">${s.scroll}</option>`).join("");$("scroll").onchange=()=>open(+$("scroll").value);
async function begin(){
  const stop=setTimeout(()=>{if(!answered)say("Still loading your lines")},10000);try{db=await(window.claude&&window.claude.use?window.claude.use("db"):null)}catch{db=null}
  if(!db){clearTimeout(stop);answered=true;say("Your lines stay in this browser only",true);if(Z&&Z.ix)apply(Z);return}
  db.collection("labels").onSnapshot(s=>{if(answered)return;for(const q of s.docs)docs[q.id]=q.data();answered=true;clearTimeout(stop);say(dirty.size?"Not saved yet":"Your lines save by themselves");if(Z&&Z.ix)apply(Z)},x=>{say("Your lines could not be loaded, so nothing is saved now. Reload the page: "+(x&&x.message||"unknown error"),true)});
}
window.scribbleMap={view:()=>({scale,tx,ty,sx:sx(),sy:sy(),lines:S.length,todo:todo.length,tiles:tiles.size,busy,dirty:dirty.size}),go:(X,Y,s)=>{scale=s||scale;tx=W/2-sx()*X;ty=H/2-sy()*Y;draw()},at:(X,Y)=>[tx+sx()*X,ty+sy()*Y],code};
$("con").oninput();ui();open(Math.max(0,STRIPS.findIndex(s=>s.id===mem.get("last"))));begin();
}
