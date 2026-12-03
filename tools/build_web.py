import base64
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
def encoded(path):
    return base64.b64encode(path.read_bytes()).decode()
models = {p.stem:encoded(p) for p in [root/'models'/name for name in ('gru64-kd-qat-noise0.pico2','gru64-kd-qat-noise1.pico2','pilot-7-64-aux0.pico2','pilot-7-64-aux1.pico2')]}
assets = 'const wasm='+json.dumps(encoded(root/'runtime/wasm/pico2.wasm'))+',models='+json.dumps(models)+';'
html = (root/'web/template.html').read_text(encoding='utf-8-sig').replace('/*ENGINE*/',(root/'runtime/wasm/pico2_loader.js').read_text()).replace('/*ASSETS*/',assets)
(root/'web/index.html').write_text(html,encoding='utf-8')
