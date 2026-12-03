"""Compare recurrent trajectory logits to Torch after INT4 export."""
import ctypes as c
import json
import subprocess
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
dll = c.CDLL(str(root/'runtime/c/pico2.dll'))
dll.model_buffer.restype = c.c_void_p
for fun in (dll.observation,dll.logits):
    fun.restype = c.POINTER(c.c_float)
records = []
for path in sorted((root/'models').glob('*.pico2')):
    data = path.read_bytes()
    ref = np.load(root/'evidence'/f'{path.stem}-parity.npz')
    c.memmove(dll.model_buffer(),data,len(data))
    assert dll.load(len(data)) == 0
    native = []
    for obs in ref['obs']:
        c.memmove(dll.observation(),obs.ctypes.data,obs.nbytes)
        dll.step()
        native.append(dll.logits()[:4])
    js = subprocess.run(['node',str(root/'tests/wasm.cjs'),str(path)],input=json.dumps(ref['obs'].tolist()),text=True,capture_output=True,check=True)
    for backend,raw in [('native',native),('wasm',json.loads(js.stdout))]:
        out = np.array(raw)
        err = float(abs(out-ref['logits']).max())
        agree = float((out.argmax(1)==ref['logits'].argmax(1)).mean())
        assert err < 1e-4 and agree == 1
        records.append(dict(model=path.stem,backend=backend,max_error=err,agreement=agree,steps=len(out)))
    assert dll.load(len(data)-1) < 0 and dll.step() < 0
    corrupt = bytearray(data)
    corrupt[22] ^= 1
    c.memmove(dll.model_buffer(),bytes(corrupt),len(data))
    assert dll.load(len(data)) < 0
(root/'evidence/parity.json').write_text(json.dumps(records,indent=2))
print(len(records),'backend/model comparisons passed')
