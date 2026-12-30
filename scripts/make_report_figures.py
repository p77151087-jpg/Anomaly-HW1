"""Render legible report figures from measured results, without retraining."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / 'results' / 'summary.json').read_text(encoding='utf-8'))
dest = ROOT / 'results' / 'report_figures'
dest.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9, 'axes.titlesize':10, 'axes.labelsize':9,
                     'xtick.labelsize':8, 'ytick.labelsize':8, 'legend.fontsize':8})
experiments = data['experiments']
sid = data['selected_id']

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
ids = [r['id'] for r in experiments]
colors = ['#d97706' if i == sid else '#2563a6' for i in ids]
axes[0].bar(ids, [r['validation_loss'] for r in experiments], color=colors)
axes[0].set(ylabel='Validation loss', title='Loss at chosen epoch')
axes[1].bar(ids, [100*r['validation_accuracy'] for r in experiments], color=colors)
axes[1].set(ylabel='Accuracy (%)', title='Accuracy at the same epoch', ylim=(0,100))
for ax in axes:
    ax.tick_params(axis='x', labelsize=7)
fig.tight_layout(pad=0.8)
fig.savefig(dest / 'validation_comparison.png', dpi=220)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.2))
for row, eid in enumerate(['E0',sid]):
    r = next(e for e in experiments if e['id']==eid)
    epochs = np.arange(1,len(r['history']['loss'])+1)
    for col, metric in enumerate(['loss','accuracy']):
        ax = axes[row,col]
        ax.plot(epochs,r['history'][metric],label='Train')
        ax.plot(epochs,r['history']['val_'+metric],label='Validation')
        ax.axvline(r['best_epoch'],color='gray',linestyle=':',label='Chosen epoch')
        ax.set(title=f'{eid}: {metric}',xlabel='Epoch',ylabel=metric.capitalize())
        ax.legend(fontsize=6.7)
fig.tight_layout(pad=0.8)
fig.savefig(dest / 'learning_curves.png', dpi=220)
plt.close(fig)

cm = np.array(data['final_test']['confusion_matrix'])
fig, ax = plt.subplots(figsize=(5.3,4.7))
im=ax.imshow(cm,cmap='Blues')
fig.colorbar(im,ax=ax,fraction=0.045,pad=0.035)
ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted digit',ylabel='True digit',title=f'{sid}: Test confusion matrix')
for i in range(10):
    for j in range(10):
        ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,
                color='white' if cm[i,j]>cm.max()/2 else 'black')
fig.tight_layout(pad=0.8)
fig.savefig(dest / 'confusion_matrix.png',dpi=220)
plt.close(fig)

pred=np.load(ROOT/'results'/'test_predictions.npz')
mnist=np.load(ROOT/'data'/'keras'/'datasets'/'mnist.npz')
indices=np.flatnonzero(pred['predicted']!=pred['y_true'])[:10]
fig,axes=plt.subplots(2,5,figsize=(6.6,2.7))
for ax,i in zip(axes.flat,indices):
    ax.imshow(mnist['x_test'][i],cmap='gray')
    ax.set_title(f'True {pred["y_true"][i]} / Pred {pred["predicted"][i]}',fontsize=8)
    ax.axis('off')
fig.tight_layout(pad=0.7)
fig.savefig(dest/'errors.png',dpi=220)
plt.close(fig)
print(dest)
