"""Create print-sized figures from the completed CNN experiment only."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results-dir',type=Path,default=ROOT/'results'/'improved')
args=parser.parse_args()
RESULTS=args.results_dir
s=json.loads((RESULTS/'summary.json').read_text(encoding='utf-8'))
out=RESULTS/'report_figures'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,
                     'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7})
records=s['experiments']; selected=s['selected_id']
fig,axes=plt.subplots(2,2,figsize=(6.6,4.2))
for row,r in enumerate(records):
    epochs=np.arange(1,r['epochs_ran']+1)
    for col,metric in enumerate(['loss','accuracy']):
        ax=axes[row,col]
        ax.plot(epochs,r['history'][metric],label='Train')
        ax.plot(epochs,r['history']['val_'+metric],label='Validation')
        ax.axvline(r['best_epoch'],color='gray',linestyle=':',label='Best epoch')
        ax.set(title=r['id']+': '+metric,xlabel='Epoch',ylabel=metric.capitalize())
        ax.legend(fontsize=6.7)
fig.tight_layout(pad=0.8);fig.savefig(out/'learning_curves.png',dpi=220);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(6.6,2.5))
ids=[r['id'] for r in records]
colors=['#d97706' if eid==selected else '#2563a6' for eid in ids]
axes[0].bar(ids,[r['validation_loss'] for r in records],color=colors)
axes[0].set(ylabel='Validation loss',title='Loss at best checkpoint')
axes[1].bar(ids,[100*r['validation_accuracy'] for r in records],color=colors)
axes[1].set(ylabel='Accuracy (%)',title='Validation accuracy',ylim=(0,100))
fig.tight_layout(pad=0.8);fig.savefig(out/'validation_comparison.png',dpi=220);plt.close(fig)

old=s['previous']
comparison=[('E0',old['baseline_test']),(old['selected_id'],old['final_test']),(selected,s['final_test'])]
fig,axes=plt.subplots(1,2,figsize=(6.6,2.2))
for ax,metric,title in [(axes[0],'accuracy','Test accuracy (%)'),(axes[1],'loss','Test cross-entropy')]:
    values=[r[metric]*(100 if metric=='accuracy' else 1) for _,r in comparison]
    bars=ax.bar([eid for eid,_ in comparison],values,color=['#64748b','#2563a6','#d97706'])
    ax.set_title(title)
    for b,v in zip(bars,values):
        ax.text(b.get_x()+b.get_width()/2,v,f'{v:.2f}' if metric=='accuracy' else f'{v:.4f}',ha='center',va='bottom',fontsize=8)
    ax.set_ylim(0,110 if metric=='accuracy' else max(values)*1.2)
fig.tight_layout(pad=0.8);fig.savefig(out/'progress_comparison.png',dpi=220);plt.close(fig)

cm=np.array(s['final_test']['confusion_matrix'])
fig,ax=plt.subplots(figsize=(5.3,4.7))
im=ax.imshow(cm,cmap='Blues');fig.colorbar(im,ax=ax,fraction=0.045,pad=0.035)
ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted digit',ylabel='True digit',title=selected+': Test confusion matrix')
for i in range(10):
    for j in range(10):
        ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if cm[i,j]>cm.max()/2 else 'black')
fig.tight_layout(pad=0.8);fig.savefig(out/'confusion_matrix.png',dpi=220);plt.close(fig)

pred=np.load(RESULTS/'test_predictions.npz')
mnist=np.load(ROOT/'data'/'keras'/'datasets'/'mnist.npz')
indices=np.flatnonzero(pred['predicted']!=pred['y_true'])[:10]
fig,axes=plt.subplots(2,5,figsize=(6.6,2.7))
for ax,i in zip(axes.flat,indices):
    ax.imshow(mnist['x_test'][i],cmap='gray')
    ax.set_title(f'True {pred["y_true"][i]} / Pred {pred["predicted"][i]}',fontsize=8)
    ax.axis('off')
for ax in axes.flat[min(10,len(indices)):]: ax.axis('off')
fig.tight_layout(pad=0.7);fig.savefig(out/'errors.png',dpi=220);plt.close(fig)
print(out)
