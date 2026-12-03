"""Export a trusted training run from portable NPZ arrays, without pickle."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reproduce import Policy,export
def main(source,destination):
    with np.load(source,allow_pickle=False) as arrays:
        h=arrays['core.bias'].size
        if not 1<=h<=128:raise ValueError('unsupported width')
        model=Policy(h)
        for name,p in model.named_parameters():
            if name.startswith('belief.'):continue
            x=arrays[name]
            if x.shape!=tuple(p.shape) or not np.isfinite(x).all():raise ValueError(name)
            with torch.no_grad():p.copy_(torch.from_numpy(x))
        export(model,Path(destination))
if __name__=='__main__':main(*sys.argv[1:])
