"""Tiny local box-labelling tool to review the Lima test set (only listens on 127.0.0.1).

    python training/etiquetar.py [--dir training/data/lima_mapillary] [--port 8765]
    -> open http://127.0.0.1:8765

Drag = new box; click inside a box = delete it; → / Enter = save and next; ← = previous; V = save as "no potholes".
Pre-labels (*.txt.pre) are shown in orange until the image is saved; saved labels (*.txt) are the ground truth.
"""
import argparse
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))

PAGE = r"""<!doctype html><meta charset=utf-8><title>Etiquetar baches</title>
<style>body{margin:0;font:14px system-ui;background:#111;color:#eee}#bar{padding:8px 12px;display:flex;gap:12px;align-items:center}
canvas{display:block;margin:0 auto;cursor:crosshair;max-width:100vw}button{padding:4px 10px}</style>
<div id=bar><b id=pos></b><span id=name></span><span id=st></span>
<button onclick=prev()>← anterior</button><button onclick=next()>guardar y siguiente →</button>
<button onclick="boxes=[];draw();next()">sin baches (V)</button>
<span style="opacity:.7">arrastrar = caja · clic en caja = borrar</span></div><canvas id=c></canvas>
<script>
let files=[],i=0,boxes=[],pre=false,img=new Image(),drag=null;const c=document.getElementById('c'),x=c.getContext('2d');
async function load(){files=await (await fetch('/api/list')).json();i=Math.max(0,files.findIndex(f=>!f.done));show()}
async function show(){const f=files[i];if(!f)return;const r=await (await fetch('/api/label/'+f.name)).json();boxes=r.boxes;pre=r.pre;
img.onload=()=>{const s=Math.min(1,(innerWidth-20)/img.width,(innerHeight-60)/img.height);c.width=img.width*s;c.height=img.height*s;draw()};img.src='/img/'+f.name;
document.getElementById('pos').textContent=(i+1)+'/'+files.length+' ('+files.filter(f=>f.done).length+' revisadas)';
document.getElementById('name').textContent=f.name;document.getElementById('st').textContent=f.done?'✓ revisada':(pre?'pre-etiqueta':'');}
function draw(){x.drawImage(img,0,0,c.width,c.height);x.lineWidth=2;for(const b of boxes){x.strokeStyle=pre?'#f90':'#0f6';
x.strokeRect((b[0]-b[2]/2)*c.width,(b[1]-b[3]/2)*c.height,b[2]*c.width,b[3]*c.height)}
if(drag&&drag.w){x.strokeStyle='#0cf';x.strokeRect(drag.x,drag.y,drag.w,drag.h)}}
c.onmousedown=e=>{drag={x:e.offsetX,y:e.offsetY,w:0,h:0}};
c.onmousemove=e=>{if(drag){drag.w=e.offsetX-drag.x;drag.h=e.offsetY-drag.y;draw()}};
c.onmouseup=e=>{const d=drag;drag=null;if(Math.abs(d.w)<4&&Math.abs(d.h)<4){const u=d.x/c.width,v=d.y/c.height;
const k=boxes.findIndex(b=>Math.abs(u-b[0])<=b[2]/2&&Math.abs(v-b[1])<=b[3]/2);if(k>=0)boxes.splice(k,1)}
else{const x1=Math.min(d.x,d.x+d.w)/c.width,y1=Math.min(d.y,d.y+d.h)/c.height,w=Math.abs(d.w)/c.width,h=Math.abs(d.h)/c.height;boxes.push([x1+w/2,y1+h/2,w,h])}draw()};
async function save(){await fetch('/api/label/'+files[i].name,{method:'POST',body:JSON.stringify(boxes)});files[i].done=true}
async function next(){await save();if(i<files.length-1)i++;show()}function prev(){if(i>0)i--;show()}
onkeydown=e=>{if(e.key=='ArrowRight'||e.key=='Enter')next();else if(e.key=='ArrowLeft')prev();else if(e.key=='v'||e.key=='V'){boxes=[];next()}};load();
</script>"""


def make_handler(base):
    img_dir, lab_dir = os.path.join(base, "images"), os.path.join(base, "labels")
    ok_name = re.compile(r"^[\w.\-]+$")

    def read(p):
        return [[float(v) for v in l.split()[1:5]] for l in open(p).read().splitlines() if l.strip()]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else body.encode()
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)

        def name(self, prefix):
            n = self.path[len(prefix):]
            return n if ok_name.match(n) and os.path.exists(os.path.join(img_dir, n)) else None

        def do_GET(self):
            if self.path == "/":
                return self.send(200, PAGE, "text/html; charset=utf-8")
            if self.path == "/api/list":
                fs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
                return self.send(200, json.dumps([{"name": f, "done": os.path.exists(os.path.join(lab_dir, os.path.splitext(f)[0] + ".txt"))} for f in fs]))
            if self.path.startswith("/img/") and (n := self.name("/img/")):
                return self.send(200, open(os.path.join(img_dir, n), "rb").read(), "image/jpeg")
            if self.path.startswith("/api/label/") and (n := self.name("/api/label/")):
                lab = os.path.join(lab_dir, os.path.splitext(n)[0] + ".txt")
                if os.path.exists(lab):
                    return self.send(200, json.dumps({"boxes": read(lab), "pre": False}))
                return self.send(200, json.dumps({"boxes": read(lab + ".pre") if os.path.exists(lab + ".pre") else [], "pre": True}))
            self.send(404, "{}")

        def do_POST(self):
            n = self.name("/api/label/") if self.path.startswith("/api/label/") else None
            if not n:
                return self.send(404, "{}")
            boxes = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"[]")
            rows = []
            for b in boxes:
                x, y, w, h = (min(1.0, max(0.0, float(v))) for v in b[:4])
                if w > 0 and h > 0:
                    rows.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
            open(os.path.join(lab_dir, os.path.splitext(n)[0] + ".txt"), "w").write("".join(rows))
            self.send(200, "{}")

    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data", "lima_mapillary"))
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.dir, "labels"), exist_ok=True)
    print(f"Abrir http://127.0.0.1:{a.port}  (Ctrl+C para salir)")
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.dir)).serve_forever()
