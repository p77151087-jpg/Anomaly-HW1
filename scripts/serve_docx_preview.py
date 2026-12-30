"""Serve only the homework DOCX and local renderer assets for visual review."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import mimetypes
import argparse

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--document', default='output/AD_HW1_Report.docx')
args = parser.parse_args()
report_path = (ROOT / args.document).resolve()
if not report_path.is_relative_to(ROOT):
    raise ValueError('Preview must remain inside the homework workspace')
deps = ROOT/'tmp'/'docx-render'/'node_modules'
jszip = next((deps/'.pnpm').glob('jszip@*/node_modules/jszip/dist/jszip.min.js'))
docxjs = deps/'docx-preview'/'dist'/'docx-preview.min.js'
html = b'''<!doctype html><meta charset="utf-8"><title>HW1 report layout review</title>
<style>body{margin:0;background:#ddd}nav{position:fixed;right:12px;top:12px;z-index:10;background:white;padding:10px}button{margin:3px}section.docx{box-shadow:none!important}.docx-wrapper{padding:10px!important}.hidden{display:none!important}</style>
<nav><span id="status">Loading</span><div id="buttons"></div></nav><div id="doc"></div>
<script src="/jszip.js"></script><script src="/docx.js"></script>
<script>
fetch('/report.docx').then(r=>r.blob()).then(b=>docx.renderAsync(b,document.querySelector('#doc'),null,{breakPages:true,ignoreLastRenderedPageBreak:false,renderFooters:true})).then(()=>{
const pages=Array.from(document.querySelectorAll('section.docx'));
document.querySelector('#status').textContent=pages.length+' pages';
pages.forEach((page,i)=>{page.id='page'+(i+1);const btn=document.createElement('button');btn.textContent='Page '+(i+1);btn.onclick=()=>{pages.forEach((p,j)=>p.classList.toggle('hidden',j!==i));window.scrollTo(0,0)};document.querySelector('#buttons').append(btn)});
}).catch(e=>document.querySelector('#status').textContent=e.toString());
</script>'''

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/':
            data,typ=html,'text/html; charset=utf-8'
        else:
            mapping={'/report.docx':report_path,'/jszip.js':jszip,'/docx.js':docxjs}
            path=mapping.get(self.path)
            if path is None or not path.is_file():
                self.send_error(404);return
            data=path.read_bytes()
            typ=mimetypes.guess_type(str(path))[0] or 'application/octet-stream'
        self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass

print('DOCX preview on http://127.0.0.1:8765',flush=True)
HTTPServer(('127.0.0.1',8765),Handler).serve_forever()
