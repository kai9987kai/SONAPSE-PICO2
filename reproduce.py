"""Pinned PICO task, CPU imitation pilot and direct-packed model exporter."""
import argparse
import hashlib
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "baselines/frozen/src"))
from sonapse_pico.data import expert_dataset, rollout
from sonapse_pico.runtime import PicoAgent

class Policy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.core = nn.Linear(55 + width, width)
        self.head = nn.Linear(width, 4)
        self.belief = nn.Linear(width, 25)

    def step(self, x, h):
        return self.core(torch.cat((x, h), dim=-1)).clamp(-1, 1)

def export(model, path):
    payload = bytearray()
    for layer in (model.core, model.head):
        w = layer.weight.detach().numpy()
        scale = np.maximum(abs(w).max(1), 1e-7) / 7
        q = np.rint(w / scale[:, None]).clip(-8, 7).astype(np.uint8).ravel() & 15
        q = np.pad(q, (0, len(q) % 2))
        payload.extend(scale.astype('<f4').tobytes())
        payload.extend(layer.bias.detach().numpy().astype('<f4').tobytes())
        payload.extend((q[::2] | (q[1::2] << 4)).tobytes())
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(np.rint(w / scale[:, None]).clip(-8, 7) * scale[:, None]))
    header = struct.pack('<4sBBBBH', b'SNP2', 1, 1, 55, 4, model.head.in_features)
    body = header + payload
    path.write_bytes(body + struct.pack('<I', zlib.crc32(body)))

def run(tier, seed, width):
    start = time.perf_counter()
    torch.set_num_threads(1)
    n, epochs = (16, 2) if tier == 'smoke' else (256, 32)
    x, y = expert_dataset(range(n))
    x, y = torch.tensor(x), torch.tensor(y)
    results = []
    for auxiliary in (False, True):
        torch.manual_seed(seed)
        model = Policy(width)
        opt = torch.optim.Adam(model.parameters(), lr=.004)
        for epoch in range(epochs):
            for ix in torch.randperm(n).split(32):
                clean, labels = x[ix], y[ix]
                noisy = clean.clone()
                flips = torch.rand_like(clean[:, :, :50]) < .05
                noisy[:, :, :50] = torch.where(flips, 1-clean[:, :, :50], clean[:, :, :50])
                h = torch.zeros(len(ix), width)
                states = []
                for obs in noisy.unbind(1):
                    h = model.step(obs, h)
                    states.append(h)
                hs = torch.stack(states, 1)
                valid = labels != -100
                loss = nn.functional.cross_entropy(model.head(hs[valid]), labels[valid])
                if auxiliary:
                    loss += .25 * nn.functional.binary_cross_entropy_with_logits(model.belief(hs[valid]), clean[valid][:, :25])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
        name = f'{tier}-{seed}-{width}-aux{int(auxiliary)}'
        path = ROOT / 'models' / (name + '.pico2')
        export(model, path)
        @torch.no_grad()
        def act(obs):
            nonlocal state
            state = model.step(torch.from_numpy(obs), state)
            return model.head(state).argmax(1).numpy()
        for p in (0,.01,.02,.05,.10,.15,.20,.30):
            count = 16 if tier == 'smoke' else 64
            state = torch.zeros(count,width)
            seeds = range(1001000,1001000+count)
            r = rollout(act, seeds, {'noise':p})
            results.append(dict(model=name, noise=p, n=count, success=r['success'].mean(), collected=r['collected_frac'].mean()))
        np.savez(ROOT/'evidence'/f'{name}-parity.npz', obs=x[0,:16].numpy(), logits=model.head(_trajectory(model,x[0,:16],width)).detach().numpy())
    baseline = PicoAgent(ROOT/'baselines/frozen/exports/pico-1/model.pico')
    for p in (0,.05):
        r = rollout(baseline.step,seeds,{'noise':p},reset=baseline.reset)
        results.append(dict(model='PICO1',noise=p,n=count,success=r['success'].mean(),collected=r['collected_frac'].mean()))
    receipt = dict(tier=tier,seed=seed,width=width,episodes=n,epochs=epochs,elapsed=time.perf_counter()-start,results=results)
    (ROOT/'evidence'/f'{tier}-{seed}-{width}.json').write_text(json.dumps(receipt,indent=2))

def _trajectory(model, sequence, width):
    h = torch.zeros(1,width)
    states = []
    for obs in sequence:
        h = model.step(obs[None],h)
        states.append(h)
    return torch.cat(states)

def main():
    import shutil
    import subprocess
    parser = argparse.ArgumentParser()
    parser.add_argument('--tier', choices=['pilot','smoke','standard','confirmatory'], default='smoke')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--width', type=int, choices=[32,64,128], default=64)
    parser.add_argument('--experiment', choices=['occupancy','distill','hybrid','gated','structured','delayed-cue','continual','architecture','action-accuracy','fixed-hybrid','compact-confirmation','parity'])
    parser.add_argument('--resume', action='store_true', help='Skip completed stages with verified receipts and artifacts')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--min-free-mb',type=int,default=64)
    args = parser.parse_args()
    scripts={'distill':'tools/distill.py','hybrid':'tools/hybrid.py','gated':'tools/gated.py','structured':'tools/structured.py','delayed-cue':'tools/delayed_cue.py','continual':'tools/continual.py','architecture':'tools/architecture_screen.py','action-accuracy':'tools/action_accuracy.py','fixed-hybrid':'tools/confirm_hybrid.py','compact-confirmation':'tools/confirm_compact.py','parity':'tests/parity.py'}
    outputs={'distill':'distillation','architecture':'architecture-screen','fixed-hybrid':'confirmed-hybrid'}
    stages=([args.experiment] if args.experiment else ['fixed-hybrid','compact-confirmation'] if args.tier=='confirmatory' else ['occupancy','distill','hybrid','gated','structured','delayed-cue','continual','architecture','action-accuracy','parity'] if args.tier=='standard' else ['occupancy'])
    if args.tier=='confirmatory' and any(i not in ('fixed-hybrid','compact-confirmation') for i in stages):
        parser.error('confirmatory tier supports only the two committed fixed-controller protocols')
    tier='smoke' if args.tier=='smoke' else 'pilot'
    if args.dry_run:
        print(json.dumps(dict(stages=stages,seed=args.seed,width=args.width,minimum_free_mb=args.min_free_mb),indent=2))
        return
    manifest_path=ROOT/'evidence/SHA256.json'
    hashes=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for stage in stages:
        name=f'{tier}-{args.seed}-{args.width}' if stage=='occupancy' else outputs.get(stage,stage)
        required=[f'evidence/{name}.json']
        if stage=='occupancy':
            for aux in (0,1):
                required.extend([f'models/{name}-aux{aux}.pico2',f'evidence/{name}-aux{aux}-parity.npz'])
        if stage=='distill':
            required.extend(f'models/gru64-kd-qat-noise{i}.pico2' for i in (0,1))
        if args.resume and all((ROOT/f).is_file() and hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==hashes.get(f) for f in required):
            print('Verified completed stage:',stage)
            continue
        if shutil.disk_usage(ROOT).free < args.min_free_mb*1024**2:
            raise RuntimeError('insufficient free disk space')
        if stage=='occupancy':run(tier,args.seed,args.width)
        else:subprocess.run([sys.executable,str(ROOT/scripts[stage])],cwd=ROOT,check=True)


if __name__=='__main__':
    main()
