"""mkmap.py: map.html, the page of whole strips, out of page.html (its look and its words) and map.js (its engine); run it after a change to either"""
import os
H=os.path.dirname(os.path.abspath(__file__))
# map.html out of page.html's head and controls, with a new engine
p=open(H+"/page.html",encoding="utf-8").read()
css=p[p.index("<style>"):p.index("</style>")]
css=css.replace("#stage{position:relative;","#stage{position:relative;grid-column:1;").replace("grid-template:auto minmax(0,1fr)/minmax(0,1fr) 324px","grid-template:auto minmax(0,1fr) 74px/minmax(0,1fr) 324px").replace("aside{border-left","aside{grid-column:2;grid-row:2/4;border-left")
css=css.replace(" body{grid-template:auto minmax(0,1fr) minmax(0,42%)/minmax(0,1fr)}"," body{grid-template:auto minmax(0,1fr) 64px minmax(0,38%)/minmax(0,1fr)}aside{grid-column:1;grid-row:4}")
i=css.index("#list{display:grid"); j=css.index("p{margin:0;color:var(--soft)"); css=css[:i]+css[j:]
css=css.replace(" #list{grid-template-columns:repeat(6,1fr)}\n","").replace("#list{grid-template-columns:repeat(4,1fr)}","")
css+="""#way{position:relative;grid-column:1;background:#1b1b1b;cursor:pointer;touch-action:none;user-select:none;-webkit-user-select:none}#way canvas{position:absolute;inset:0;width:100%;height:100%}
#tip{position:absolute;left:50%;top:14px;transform:translateX(-50%);background:#000c;color:#fff;font-size:14px;padding:7px 12px;border-radius:6px;pointer-events:none}
header select{min-width:150px}
.sw{display:inline-block;width:13px;height:13px;border-radius:3px;margin-right:8px;vertical-align:-2px}#doubt p{margin:0 0 10px}
"""
html="""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Ink scribbles: whole strips</title>
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
"""+css+"""</style>
</head>
<body>
<header>
 <h1>Ink scribbles</h1>
 <span id="state" role="status">Loading your lines</span>
 <select id="scroll" aria-label="Scroll"></select><span id="where"></span><button id="next" class="main">Next writing</button>
</header>
<div id="stage"><canvas id="ct"></canvas><canvas id="ov"></canvas><div id="wait">Loading the strip</div><div id="tip" role="status" hidden></div><div id="bar">1 mm</div></div>
<div id="way" role="slider" aria-label="Place along the strip" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" tabindex="0"><canvas id="wc"></canvas></div>
<aside>
 <p>Draw a line along ink, or over bare papyrus. Ground that the nets agree with grows from it. Where nothing grows, your line still counts.</p>
 <div id="pens" class="tools" role="group" aria-label="Lines">
  <button data-t="1" style="--c:var(--mine)"><i></i>Ink line<kbd>1</kbd></button>
  <button data-t="2" style="--c:var(--no)"><i></i>No-ink line<kbd>2</kbd></button>
  <button data-t="3" style="--c:var(--un)"><i></i>Not sure<kbd>3</kbd></button>
  <button data-t="4" style="--c:var(--soft)"><i></i>Remove line<kbd>4</kbd></button>
 </div>
 <div class="row"><button id="undo">Undo</button><button id="redo">Redo</button><button id="hide" aria-pressed="false">Hide</button><button id="fit" title="The whole height of the strip, or its rows">Fit</button><button id="turn" aria-pressed="false" title="Turn the strip upside down: it changes only what you see">Turn</button></div>
 <p id="sum" role="status"></p>
 <label for="reach">Grows at most this far<output id="reacho"></output><input id="reach" type="range" min="15" max="100" step="5" value="30"></label>
 <label for="cut">Ink grows from a net's<output id="cuto"></output><input id="cut" type="range" min="20" max="95" value="50"></label>
 <label for="low">No ink grows up to a net's<output id="lowo"></output><input id="low" type="range" min="20" max="45" value="28"></label>
 <label for="size">Pen width<output id="sizeo"></output><input id="size" type="range" min="0" max="100" value="36"></label>
 <p>These four hold for the last line you drew and for all you draw next.</p>
 <p id="test" hidden>Test ground: lines here will test our net. It is never taught with them.</p>
 <section id="view"><h2>What you see</h2>
 <label for="depth">Depth in the sheet<output id="deptho"></output><input id="depth" type="range" min="0" max="4" value="2"></label>
 <label for="alpha">Red of the nets<output id="alphao"></output><input id="alpha" type="range" min="0" max="100" value="38"></label>
 <label for="con">Papyrus contrast<output id="cono"></output><input id="con" type="range" min="60" max="260" value="100"></label>
 <label class="tick" for="dis"><input id="dis" type="checkbox" checked>Stripes where the three nets disagree</label>
 <div id="doubt" hidden><label class="tick" for="bad"><input id="bad" type="checkbox" checked><span><i class="sw" style="background:#8ad07f"></i>Surface not to be trusted here</span></label>
 <label class="tick" for="near"><input id="near" type="checkbox"><span><i class="sw" style="background:#b8d8b0"></i>Sheets pressed together here</span></label>
 <p>On shaded ground our surface lies as no papyrus can, so what you see there may be two sheets mixed. You can draw there; the line keeps a note of it.</p></div>
 <label for="src">Predictions from<select id="src"><option value="m">Average of the three nets</option><option value="0">Reader V3</option><option value="1">Reader V4</option><option value="2">Studio</option></select></label></section>
 <p id="info"></p>
 <details><summary>Keys and gestures</summary>
 <p>Scroll or drag two fingers to move. Pinch, or Ctrl + wheel, to zoom; + and - do the same. Drag with the space bar, the right or the middle button to move. [ and ] change the pen. Hold H to hide all marks, hold O to see only the nets. Up and down go through the depths, left and right along the strip. Z undoes, Y redoes, N goes to the next writing.</p>
 <p>The row under the picture is the whole strip: its bars show where the nets see most ink, blue marks are your lines. Press on it to go there.</p>
 <p>On a touch screen one finger draws and two fingers move and zoom. With a pen, the pen draws and a finger moves.</p>
 <p><a href="/">The small pieces</a> are still there. Lines drawn on them show here at their place and are changed there.</p></details>
</aside>
<script>
const STRIPS=/*STRIPS*/[];
"""+open(H+"/map.js",encoding="utf-8").read()+"""</script>
</body>
</html>
"""
open(H+"/map.html","w",encoding="utf-8",newline="\n").write(html)
