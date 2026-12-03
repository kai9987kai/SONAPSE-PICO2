"""Build offline distributions and reports from completed receipts."""
import hashlib,json,statistics,zipfile,subprocess,platform
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(name):return json.loads((R/'evidence'/name).read_text())
def write(path,text):(R/path).write_text(text+'\n',encoding='utf-8')
def table(cols,rows):
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+ '|'.join(['---']*len(cols))+'|',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def md(path,title,body):write(path,'# '+title+'\n\n'+body)
def run():
    candidate=R/'models/gru64-kd-qat-noise0.pico2'
    exe=R/'runtime/c/pico2.exe'
    out=R/'dist'
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(out/'pico2-windows.zip','w',zipfile.ZIP_DEFLATED) as z:
        for file in [candidate,exe,R/'LICENSE']:
            entry=zipfile.ZipInfo(file.name,(2026,1,1,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(entry,file.read_bytes())
    closed=read('compact-confirmation.json')['results']
    first=read('confirmed-hybrid.json')['results']
    science=table(['Sensor flips','Frozen PICO1','Compact GRU','Compact + gated memory','Paired gain over PICO1 (95% CI)'],[
        [f"{r['noise']:.0%}",*[f'{sum(a)}/320' for a in r['arms']],f"{100*r['effect']:+.1f} pp [{100*r['ci95'][0]:+.1f}, {100*r['ci95'][1]:+.1f}]"] for r in closed])
    stat=f"Primary exact McNemar p = {closed[0]['p']:.4g}. Comparison units are held-out layouts for one frozen checkpoint per controller. The effect includes the algorithmic filter and does not establish a training-method advantage."
    body=science+'\n\n'+stat+'\n\nThe earlier locked study used always-on spatial memory with the original frozen GRU.\n\n'+table(['Flips','Original','Filtered','Paired change'],[[f"{r['noise']:.0%}",sum(r['raw']),sum(r['filtered']),f"{r['effect']:+.1%}"] for r in first])
    accuracy=read('action-accuracy.json')
    body+='\n\n## Teacher-forced validation accuracy\n\n'+table(['Controller','Clean','5% flips'],[[name,*[f"{next(r['action_accuracy'] for r in accuracy if r['name']==name and r['noise']==noise):.2%}" for noise in (0,.05)]] for name in ('PICO1','compact','compact-gated','clipped64','clipped128')])+'\n\n2,373 actions on 64 Mapper trajectories, validation seeds 1004000..1004063. These descriptive results use the expert trajectory throughout. The locked table above measures closed-loop completion.\n\n![Validation dashboard](validation-dashboard.png)'
    md('reports/SCIENTIFIC_REPORT.md','Fixed-policy closed-loop comparison',body)
    d=read('distillation.json')
    delay=read('delayed-cue.json');continual=read('continual.json')
    memory=table(['Architecture','480-step success by seed (7, 17, 27)','Trainable parameters'],[[a,', '.join(f"{r['success']:.1%}" for r in delay if r['arm']==a and r['delay']==480),next(r['parameters'] for r in delay if r['arm']==a)] for a in sorted(set(r['arm'] for r in delay))])
    forgetting=table(['Arm','Final mean accuracy','Mean backward transfer','Replay sample bytes'],[[a,f"{statistics.mean(r['final_average'] for r in continual if r['arm']==a):.1%}",f"{statistics.mean(r['backward_transfer'] for r in continual if r['arm']==a):+.1%}",next(r['replay_sample_payload_bytes'] for r in continual if r['arm']==a)] for a in sorted(set(r['arm'] for r in continual))])
    ab=table(['Validation GRU','Clean completion','5% completion'],[[a,*[f"{next(r['success'] for r in d if r['model']==a and r['noise']==p):.1%}" for p in (0,.05)]] for a in sorted(set(r['model'] for r in d))])
    pilots=[read(f'pilot-{s}-64.json')['results'] for s in (7,17,27)]
    for p in (0,.05):
        diff=np.array([next(r['success'] for r in rs if 'aux1' in r['model'] and r['noise']==p)-next(r['success'] for r in rs if 'aux0' in r['model'] and r['noise']==p) for rs in pilots])
        ab+=f"\n\nOccupancy auxiliary at {p:.0%} flips: three paired training-seed differences {diff.tolist()}. Mean {diff.mean():+.1%}. This reconstructs clean local occupancy; a hidden-map recall benefit is unverified."
    md('reports/ABLATION_REPORT.md','Exploratory ablations',ab+'\n\n'+memory+'\n\nEqual hidden width and training examples; unequal parameters and recurrent computation. GRU and the finite register reached the ceiling. A three-point connectome benefit cannot be resolved here.\n\n'+forgetting+'\n\nReplay bytes exclude Python bookkeeping. Joint training retains all prior data. These tasks use synthetic contextual cues.')
    raw=read('native-gru.json')
    perf=table(['Noise','Spatial filter (Python)','Native steps','Mismatches vs NumPy','Median µs','P95 µs','P99 µs'],[[r['noise'],r['filtered'],r['steps'],r['action_mismatches'],*[round(r['latency_us'][k],1) for k in ('median','p95','p99')]] for r in raw])
    md('reports/PERFORMANCE_REPORT.md','CPU runtime measurements',perf+'\n\nNative timers include the ctypes step call and exclude observation copies and filtering. Runs shared the machine with other experiments. The original evaluator measured {:.1f} µs per batch-one step. Peak resident memory remains unmeasured.'.format(read('pico1-replay.json')['step_latency_us_b1']))
    assets=[candidate,exe,R/'runtime/wasm/pico2.wasm',R/'runtime/wasm/pico2_loader.js',R/'web/index.html',out/'pico2-windows.zip']
    deployment=table(['Asset','Bytes'],[[f.relative_to(R).as_posix(),f.stat().st_size] for f in assets])
    md('reports/DEPLOYMENT_REPORT.md','Deployment footprint',deployment+f'\n\nWindows model and executable total {candidate.stat().st_size+exe.stat().st_size:,} bytes before license or ZIP compression. The offline HTML embeds four models, the loader, WASM, and a playable environment. Host browser and Windows are excluded. Native scalar inference uses packed INT4 and float32 accumulation. The optional spatial evidence grid occupies 36,450 signed bytes, independent of model weights.')
    md('reports/FINAL_MODEL_CARD.md','Compact candidate model card','GRU-64, one initialization (7), 1,024 Mapper demonstrations, 36 epochs, 10 epochs with fake INT4 weights. Clean-teacher soft labels at temperature 2, imitation and auxiliary wall reconstruction. Input is 55 observed values; head emits four navigation logits. Training-only decoder omitted. Use gated memory for the integrated candidate.\n\n'+science)
    par=read('parity.json')
    md('reports/REPRODUCIBILITY_REPORT.md','Reproduction and parity',f"{len(par)} native/WASM model checks across 16 recurrent steps each. Worst absolute logit difference {max(x['max_error'] for x in par):.3g}. Minimum action agreement {min(x['agreement'] for x in par):.0%}. PICO1 replay: 807/1000 clean and 46/500 noisy. The locked compact study records its source commit and per-layout outcomes in evidence/compact-confirmation.json. See README.md for commands.")
    md('research/NEGATIVE_RESULTS.md','Negative and inconclusive outcomes','Always-on filtering reduced clean completion for frozen PICO1 by 45/320. Noise augmentation of the distilled student reduced clean validation completion from 47/64 to 17/64. Modular recurrence tied the dense GRU and register at 480 steps. See reports/ABLATION_REPORT.md for seed-level comparisons.')
    md('research/LIMITATIONS.md','Limitations','The locked primary comparisons concern fixed controllers on a procedural task. New trained GRU replications, independently powered clean noninferiority, mobile-browser coverage, adversarial format fuzzing, and broad cross-environment confirmation remain open. Release kernels support INT4 only. Some additional auxiliary objectives, architectures, pruning, mixed precision, resource budgeting, replay protocols and requested dashboard environments remain pending.')
    md('research/STATISTICAL_ANALYSIS.md','Statistical analysis','The locked primary endpoint for each successive protocol uses a new layout panel, paired exact two-sided McNemar and a paired percentile bootstrap over layouts. Clean results are descriptive. Other probes are exploratory; no multiplicity-adjusted superiority claims. No interval over training seeds is inferred from paired episodes.')
    md('research/HYPOTHESES.md','Research hypotheses','Fixed-policy spatial evidence accumulation may improve completion under bit flips. A disagreement gate may preserve clean observations. Auxiliary denoising and clean-teacher distillation may improve compact policies. Modular recurrence may exceed a dense GRU by three points at long delays. Balanced replay may preserve prior cue tasks. The two locked protocols define the only confirmatory contrasts.')
    md('STATUS.md','SONAPSE-PICO2 status',body+'\n\n## Deployment and verification\n\n'+deployment+'\n\n'+f'{len(par)} trajectory/backend comparisons passed. CPU pilots include three occupancy-ablation seeds, two model widths, nine structured corruptions across three environments, six memory arms and six continual-learning arms. See research/LIMITATIONS.md for outstanding work. Next priority is independent training-seed replication of the distilled GRU with clean noninferiority. No external publication performed.')
    manifest={str(p.relative_to(R).as_posix()):hashlib.sha256(p.read_bytes()).hexdigest() for d in ['models','runtime','reports','evidence','dist','web','evidence_export'] for p in (R/d).rglob('*') if p.is_file() and p.name!='SHA256.json' and '__pycache__' not in p.parts}
    write('evidence/SHA256.json',json.dumps(manifest,indent=2,sort_keys=True))
if __name__=='__main__':run()
