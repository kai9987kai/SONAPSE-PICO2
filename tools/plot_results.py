"""Render the validation dashboard from raw, measured outcomes."""
import os,json
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(name):return json.loads((R/'evidence'/name).read_text())
def draw():
    fig,axes=plt.subplots(2,2,figsize=(11,7.4),layout='constrained')
    fig.suptitle('SONAPSE-PICO2 | Validation experiments',fontsize=17)
    rows=read('action-accuracy.json')
    for name in ('PICO1','compact','compact-gated'):
        r=[a for a in rows if a['name']==name]
        axes[0,0].plot([100*a['noise'] for a in r],[100*a['action_accuracy'] for a in r],'.-',label=name)
    axes[0,0].set(title='Mapper action agreement',xlabel='Sensor bit flips (%)',ylabel='Accuracy (%)')
    rows=read('distillation.json')
    for name in sorted(set(r['model'] for r in rows)):
        r=[a for a in rows if a['model']==name]
        axes[0,1].plot([100*a['noise'] for a in r],[100*a['success'] for a in r],'.-',label='5% training noise' if name.endswith('1') else 'Clean training')
    axes[0,1].set(title='GRU-64 episode completion',xlabel='Sensor bit flips (%)',ylabel='Success (%)')
    rows=read('delayed-cue.json')
    for k in sorted(set(a['arm'] for a in rows)):
        delays=sorted(set(a['delay'] for a in rows))
        axes[1,0].plot(delays,[np.mean([100*a['success'] for a in rows if a['arm']==k and a['delay']==d]) for d in delays],'.-',label=k)
    axes[1,0].set(title='Cue retention across three training seeds',xlabel='Distractor steps',ylabel='Accuracy (%)',xscale='log')
    rows=read('continual.json')
    for k in sorted(set(a['arm'] for a in rows)):
        values=[np.mean([a['accuracy_matrix'][j][:j+1] for a in rows if a['arm']==k])*100 for j in range(3)]
        axes[1,1].plot([1,2,3],values,'.-',label=k)
    axes[1,1].set(title='Mean accuracy on tasks seen so far',xlabel='Tasks learned',ylabel='Accuracy (%)',xticks=[1,2,3])
    for ax in axes.ravel():
        ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
    fig.savefig(R/'reports/validation-dashboard.png',dpi=140)
    plt.close(fig)
if __name__=='__main__':draw()
