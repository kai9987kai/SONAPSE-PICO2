"""Generate portable NEXUS records without modifying either central bank."""
import hashlib,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1]
titles=['Reproduce PICO1','Auxiliary occupancy supervision','Visited-cell supervision','Frontier prediction','Predictive observation learning','Sensor-noise augmentation','Noise curriculum versus fixed augmentation','Representation consistency','Policy distillation','INT4 quantisation-aware training','Structured pruning','Low-rank recurrence','Multi-timescale recurrent memory','Connectome delayed-cue comparison','Explicit spatial memory','Hybrid neural-algorithmic control','Constrained replay','Continual environmental learning','C99 reference parity','WASM inference parity','Model-size Pareto frontier','Unseen environment generalisation','Structured sensor-failure recovery','Long-horizon memory','Final integrated system confirmation']
receipts={1:'pico1-replay',2:'pilot-7-64',6:'distillation',9:'distillation',10:'distillation',13:'delayed-cue',14:'delayed-cue',15:'hybrid',16:'confirmed-hybrid',17:'continual',18:'continual',19:'parity',20:'parity',21:'pilot-7-128',22:'structured',23:'structured',24:'delayed-cue',25:'compact-confirmation'}
def run():
    registry=[]
    export=R/'evidence_export'
    export.mkdir(exist_ok=True)
    for i,title in enumerate(titles,1):
        path='evidence/'+receipts[i]+'.json' if i in receipts else None
        status='locked fixed-controller comparison' if i in (16,25) else 'exploratory component evaluated' if path else 'pending'
        registry.append(dict(id=f'P2-{i:03}',question=title,status=status,receipt=path))
    (R/'research/EXPERIMENT_REGISTRY.json').write_text(json.dumps(registry,indent=2))
    for i in (16,25):
        name=receipts[i]
        file=R/'evidence'/(name+'.json')
        raw=json.loads(file.read_text())
        primary=raw['results'][0]
        manifest=dict(schema_version='1.0.0',experiment_id='SONAPSE-PICO2-'+name,project_id='SONAPSE-PICO2',programme='cross_research',repository_url='https://github.com/kai9987kai/SONAPSE-PICO2',git_revision=raw['protocol_commit'],protocol='P2-%03d'%i,architecture_identity='GRU + fixed spatial evidence filter',baseline_identity='frozen PICO1 GRU256 QAT',dataset_identity='PICO resource collection',status='completed',runtime_tier='extended',training_steps=0,evaluation_metrics=dict(paired_success_difference=primary['effect'],p_exact=primary['p']),statistical_results=dict(ci95=primary['ci95'],unit='layout conditional on fixed checkpoint',n=320),raw_artifact_refs=['evidence/'+file.name],checkpoint_refs=['models/gru64-kd-qat-noise0.pico2'] if i==25 else ['baselines/frozen/exports/pico-1/model.pico'],integrity_hash=hashlib.sha256(file.read_bytes()).hexdigest(),evidence_quality='controlled_experiment',known_limitations=['Clean performance is a descriptive secondary endpoint.','Training procedure superiority was not tested.'])
        (export/(name+'.json')).write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':run()
