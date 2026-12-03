"""Exercise the packaged Windows CLI and the WASM gated filter on identical inputs."""
import ctypes as c,json,subprocess,tempfile,zipfile
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
ref=np.load(R/'evidence/gru64-kd-qat-noise0-parity.npz')
x=ref['obs'].copy()
sensors=x[:,:50];mask=np.random.default_rng(111).random(sensors.shape)<.05
sensors[mask]=1-sensors[mask]
name='gru64-kd-qat-noise0.pico2'
with zipfile.ZipFile(R/'dist/pico2-windows.zip') as z:
    assert z.read('pico2.exe')==(R/'runtime/c/pico2.exe').read_bytes()
    assert z.read(name)==(R/'models'/name).read_bytes()
run=subprocess.run([str(R/'runtime/c/pico2.exe'),str(R/'models'/name),'--gated'],input='\n'.join(' '.join(map(str,row)) for row in x),text=True,capture_output=True,check=True)
native=list(map(int,run.stdout.split()))
js="""const fs=require('fs');(async()=>{const rt=(await WebAssembly.instantiate(fs.readFileSync('runtime/wasm/pico2.wasm'))).instance.exports;
const data=fs.readFileSync('models/gru64-kd-qat-noise0.pico2');new Uint8Array(rt.memory.buffer,rt.model_buffer(),data.length).set(data);
if(rt.load(data.length)!==0)throw Error('load');rt.memory_reset();const actions=[];
for(const row of JSON.parse(fs.readFileSync(0,'utf8'))){new Float32Array(rt.memory.buffer,rt.observation(),55).set(row);rt.memory_observe(rt.observation(),1);actions.push(rt.step())}
if(rt.load(data.length-1)>=0||rt.step()>=0)throw Error('invalid load');console.log(JSON.stringify({actions,memory:rt.memory.buffer.byteLength}));})();"""
wasm=json.loads(subprocess.run(['node','-e',js],cwd=R,input=json.dumps(x.tolist()),capture_output=True,text=True,check=True).stdout)
assert len(native)==16 and native==wasm['actions']
print('Packaged CLI and WASM gated actions agree on all 16 steps. WASM linear memory:',wasm['memory'])
