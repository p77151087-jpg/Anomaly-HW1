"""Append a reproducible CNN improvement study to the measured MLP notebook."""
import copy
import json
import textwrap
from pathlib import Path
from hw1_diagnostic_cells import make_diagnostic_cells, set_student_identity

ROOT = Path(__file__).resolve().parents[1]
nb = json.loads((ROOT / 'output' / 'AD_HW1.ipynb').read_text(encoding='utf-8'))
set_student_identity(nb)
previous = json.loads((ROOT / 'results' / 'summary.json').read_text(encoding='utf-8'))
start = len(nb['cells'])
cells = []

def md(source):
    cells.append(dict(cell_type='markdown', metadata={}, source=textwrap.dedent(source).strip()))

def code(source):
    cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                      source=textwrap.dedent(source).strip()))

md('''
# 7. 改善實驗：CNN 與驗證集驅動的訓練調整

上半部保留原先十組 MLP 的實測紀錄。以下是新一輪改善，亦可從本節在新 runtime 獨立執行。
目標是同時提高 Accuracy、降低相同定義的 sparse cross-entropy Loss。

固定使用相同 **55,000 訓練 / 5,000 驗證 / 10,000 測試** 和分層切分 seed 42。
新增兩個 CNN 候選，僅由驗證 Loss 選擇模型與 checkpoint，選擇凍結後才測試勝出者。
原版 MNIST 測試結果已在先前分析中看過，因此本節是同一公開 benchmark 的延續，
不能稱為一份全新、從未檢視過的測試集。新候選的設定不以測試結果調整。

C0 採兩層卷積、池化及 Dropout；C1 加入 128 神經元的全連接層並將 Dropout 改成 0.4。
C1 同時改變容量與 Dropout，不能將其差異全部歸因於某一個因素。
兩組皆使用驗證集驅動的 learning-rate reduction 與 early stopping。
''')

code('''
import os, sys, json, time, platform, hashlib
from pathlib import Path
from datetime import datetime, timezone
ROOT = Path.cwd()
os.environ.setdefault('KERAS_HOME', str(ROOT / 'data' / 'keras'))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from IPython.display import display, Markdown

SEED = 42
IMPROVED = ROOT / 'results' / 'improved'
FIGURES = IMPROVED / 'figures'
MODELS = IMPROVED / 'models'
for folder in (IMPROVED, FIGURES, MODELS):
    folder.mkdir(parents=True, exist_ok=True)
try:
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()
environment = dict(python=platform.python_version(), tensorflow=tf.__version__,
    keras=tf.keras.__version__, platform=platform.platform(),
    device='GPU' if tf.config.list_physical_devices('GPU') else 'CPU',
    execution_location='Google Colab' if 'google.colab' in sys.modules or os.environ.get('COLAB_RELEASE_TAG') else 'Local execution',
    executed_at=datetime.now(timezone.utc).isoformat())
print(json.dumps(environment, ensure_ascii=False, indent=2))

(x_raw, y_raw), (x_test_raw, y_test) = tf.keras.datasets.mnist.load_data()
train_idx, val_idx = train_test_split(np.arange(len(y_raw)), test_size=5000,
    stratify=y_raw, random_state=SEED)
x_train = x_raw[train_idx].astype('float32')[..., None] / 255.0
x_val = x_raw[val_idx].astype('float32')[..., None] / 255.0
x_test = x_test_raw.astype('float32')[..., None] / 255.0
y_train, y_val = y_raw[train_idx], y_raw[val_idx]
assert (len(y_train),len(y_val),len(y_test)) == (55000,5000,10000)
assert np.intersect1d(train_idx,val_idx).size == 0
split = dict(train=len(y_train),validation=len(y_val),test=len(y_test))
np.savez_compressed(IMPROVED / 'split_indices.npz', train=train_idx, validation=val_idx)
print('CNN input:', x_train.shape, x_val.shape, x_test.shape)
''')

md('''
## 7.1 MLP 比較基準與候選設定

下方優先讀取 `results/summary.json`，因此「全部執行」會採用前段本次產生的 MLP 結果。
若單獨執行 CNN 章節、且沒有該檔，才使用嵌入的原版真實結果快照。
程式會列印比較基準的來源與執行環境，避免把本機歷史結果當成新的 Colab 結果。
本檔原先保存的輸出來自修訂載入邏輯前的本機實測；此程式變更影響之後的執行，未重製舊輸出。
所有新模型都從頭訓練，沒有使用測試資料更新權重。
''')
code('previous_snapshot = json.loads(' + repr(json.dumps(previous, ensure_ascii=False)) + ')\n' + textwrap.dedent('''
previous_summary_path = ROOT / 'results' / 'summary.json'
if previous_summary_path.is_file():
    previous = json.loads(previous_summary_path.read_text(encoding='utf-8'))
    previous_source = 'results/summary.json (latest saved MLP results)'
else:
    previous = previous_snapshot
    previous_source = 'embedded original MLP snapshot (no results/summary.json)'
print('MLP comparison source:', previous_source)
print('MLP execution environment:', previous.get('environment', {}))
configs = [
    dict(id='C0', label='Compact CNN', dense_units=0, dropout=0.5,
         learning_rate=0.001, batch_size=128, max_epochs=20),
    dict(id='C1', label='CNN with Dense128', dense_units=128, dropout=0.4,
         learning_rate=0.001, batch_size=128, max_epochs=20),
]

def build_cnn(config):
    layers = [
        tf.keras.layers.Input(shape=(28,28,1)),
        tf.keras.layers.Conv2D(32, 3, activation='relu', padding='valid'),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(64, 3, activation='relu', padding='valid'),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Flatten(),
    ]
    if config['dense_units']:
        layers.append(tf.keras.layers.Dense(config['dense_units'], activation='relu'))
    layers.extend([tf.keras.layers.Dropout(config['dropout']),
                   tf.keras.layers.Dense(10,activation='softmax')])
    model=tf.keras.Sequential(layers)
    model.compile(optimizer=tf.keras.optimizers.Adam(config['learning_rate']),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy'])
    return model

def show_table(headers, rows):
    text=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    text.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    display(Markdown('\\n'.join(text)))

for config in configs:
    print(config)
    build_cnn(config).summary()
''').strip())

md('''
## 7.2 訓練兩個 CNN

- Adam 起始 learning rate 0.001，batch size 128，最多 20 epochs。
- `ReduceLROnPlateau`：驗證 Loss 連續 2 輪未明顯改善時，學習率乘 0.5，最低 0.00001。
- `EarlyStopping`：驗證 Loss 連續 5 輪未改善超過 0.0001 時停止。
- `ModelCheckpoint`：保存真正最低 validation loss 的完整模型，包含當時的 optimizer 狀態。

最大 epoch 數相同，實際停止位置可能不同。沒有使用 label smoothing 或正則化罰則改變 Loss 定義。
''')
code('''
class Progress(tf.keras.callbacks.Callback):
    def __init__(self, config):
        super().__init__()
        self.config=config
    def on_epoch_end(self,epoch,logs=None):
        logs=logs or {}
        logs['learning_rate']=float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        record=dict(id=self.config['id'],epoch=epoch+1,**{k:float(v) for k,v in logs.items()})
        (IMPROVED/'progress.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        print(f"{self.config['id']} epoch {epoch+1:02d}: loss={logs['loss']:.5f}, "
              f"acc={logs['accuracy']:.4f}, val_loss={logs['val_loss']:.5f}, "
              f"val_acc={logs['val_accuracy']:.4f}, lr={logs['learning_rate']:.6g}",flush=True)

experiments=[]
for config in configs:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model=build_cnn(config)
    checkpoint=MODELS/f"{config['id']}.keras"
    callbacks=[
        Progress(config),
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint),monitor='val_loss',save_best_only=True,verbose=0),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=2,min_delta=0.0001,min_lr=0.00001),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,min_delta=0.0001),
    ]
    start_time=time.perf_counter()
    history=model.fit(x_train,y_train,validation_data=(x_val,y_val),
        batch_size=config['batch_size'],epochs=config['max_epochs'],shuffle=True,
        callbacks=callbacks,verbose=0)
    elapsed=time.perf_counter()-start_time
    h={key:[float(v) for v in values] for key,values in history.history.items()}
    best_index=int(np.argmin(h['val_loss']))
    row=dict(id=config['id'],parameters=model.count_params(),best_epoch=best_index+1,
        epochs_ran=len(h['loss']),validation_loss=h['val_loss'][best_index],
        validation_accuracy=h['val_accuracy'][best_index],elapsed_seconds=elapsed,history=h)
    experiments.append(row)
    (IMPROVED/'experiments.json').write_text(json.dumps(experiments,indent=2),encoding='utf-8')
    print(f"{config['id']} finished in {elapsed:.1f}s; best epoch {best_index+1}",flush=True)
''')

md('''
## 7.3 固定最終設定並檢查訓練曲線

先依最低驗證 Loss 排序；僅在完全相同的 Loss 下才用驗證 Accuracy 打破平手。
不使用測試結果選擇 C0 或 C1。
''')
code('''
selected=min(experiments,key=lambda e:(e['validation_loss'],-e['validation_accuracy'],e['id']))
selected_id=selected['id']
selection=dict(selected_id=selected_id,selection_rule='minimum validation loss',
    frozen_at=datetime.now(timezone.utc).isoformat(),test_previously_observed=True)
(IMPROVED/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
show_table(['ID','Parameters','Epochs run','Best epoch','Val loss','Val accuracy'],
    [[e['id'],e['parameters'],e['epochs_ran'],e['best_epoch'],f"{e['validation_loss']:.5f}",
      f"{e['validation_accuracy']:.2%}"] for e in experiments])
print('Frozen selection:',selection)

fig,axes=plt.subplots(2,2,figsize=(11,7))
for row,e in enumerate(experiments):
    h=e['history']; epochs=np.arange(1,len(h['loss'])+1)
    for col,metric in enumerate(['loss','accuracy']):
        ax=axes[row,col]
        ax.plot(epochs,h[metric],label='Train')
        ax.plot(epochs,h['val_'+metric],label='Validation')
        ax.axvline(e['best_epoch'],color='gray',linestyle=':',label='Best checkpoint')
        ax.set(title=e['id']+': '+metric,xlabel='Epoch',ylabel=metric.capitalize())
        ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(FIGURES/'learning_curves.png',dpi=170);plt.show()
''')

md('''
## 7.4 最終測試與原版比較

下方載入已固定的勝出者 checkpoint，僅對這個 CNN 做一次測試集預測。
Accuracy 與 sparse cross-entropy Loss 都由同一份原始 softmax 機率計算，定義與原版一致。
''')
code('''
final_model=tf.keras.models.load_model(MODELS/f'{selected_id}.keras',compile=False)
probabilities=final_model.predict(x_test,batch_size=256,verbose=0)
predictions=probabilities.argmax(axis=1)
test_loss=float(tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)(y_test,probabilities).numpy())
test_accuracy=float(np.mean(predictions==y_test))
cm=confusion_matrix(y_test,predictions,labels=np.arange(10))
cr=classification_report(y_test,predictions,labels=np.arange(10),output_dict=True,zero_division=0)
per_class=[dict(digit=i,precision=cr[str(i)]['precision'],recall=cr[str(i)]['recall'],
    f1=cr[str(i)]['f1-score'],support=int(cr[str(i)]['support'])) for i in range(10)]
top=sorted([dict(true=i,pred=j,count=int(cm[i,j])) for i in range(10) for j in range(10)
            if i!=j and cm[i,j]>0],key=lambda r:(-r['count'],r['true'],r['pred']))
final_test=dict(loss=test_loss,accuracy=test_accuracy,correct=int(np.trace(cm)),total=len(y_test),
    confusion_matrix=cm.tolist(),per_class=per_class,top_confusions=top[:10])
old=previous['final_test']
improvement=dict(accuracy_percentage_points=(test_accuracy-old['accuracy'])*100,
    loss_absolute_reduction=old['loss']-test_loss,
    loss_relative_reduction=(old['loss']-test_loss)/old['loss'])
assert cm.sum()==10000 and np.isclose(test_accuracy,np.trace(cm)/10000)
assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1),1,atol=1e-5)
show_table(['Model','Test loss','Test accuracy','Correct'],[
    ['E0 original baseline',f"{previous['baseline_test']['loss']:.5f}",f"{previous['baseline_test']['accuracy']:.2%}",round(previous['baseline_test']['accuracy']*10000)],
    [previous['selected_id']+' previous selected MLP',f"{old['loss']:.5f}",f"{old['accuracy']:.2%}",old['correct']],
    [selected_id+' selected CNN',f'{test_loss:.5f}',f'{test_accuracy:.2%}',final_test['correct']]])
print('Changes relative to previous selected MLP:',improvement)
final_model.summary()

fig,ax=plt.subplots(figsize=(8,7))
im=ax.imshow(cm,cmap='Blues');fig.colorbar(im,ax=ax,fraction=0.045)
ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted digit',ylabel='True digit',title=selected_id+': Test confusion matrix')
for i in range(10):
    for j in range(10):
        ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if cm[i,j]>cm.max()/2 else 'black')
fig.tight_layout();fig.savefig(FIGURES/'confusion_matrix.png',dpi=170);plt.show()
wrong=np.flatnonzero(predictions!=y_test)
fig,axes=plt.subplots(2,5,figsize=(10,4))
for ax,index in zip(axes.flat,wrong[:10]):
    ax.imshow(x_test[index,:,:,0],cmap='gray')
    ax.set_title(f'True {y_test[index]} / Pred {predictions[index]}',fontsize=10);ax.axis('off')
for ax in axes.flat[min(10,len(wrong)):]:
    ax.axis('off')
fig.suptitle('First 10 errors in test-set order')
fig.tight_layout();fig.savefig(FIGURES/'errors.png',dpi=170);plt.show()

np.savez_compressed(IMPROVED/'test_predictions.npz',y_true=y_test,predicted=predictions,probabilities=probabilities)
improved_summary=dict(previous=previous,previous_source=previous_source,environment=environment,seed=SEED,split=split,
    configs=configs,experiments=experiments,selected_id=selected_id,
    selection_rule='minimum validation loss',final_test=final_test,improvement=improvement,
    data_hash=hashlib.sha256((Path(os.environ['KERAS_HOME'])/'datasets'/'mnist.npz').read_bytes()).hexdigest(),
    test_previously_observed=True)
(IMPROVED/'summary.json').write_text(json.dumps(improved_summary,ensure_ascii=False,indent=2),encoding='utf-8')
display(Markdown(f"本輪最終模型 **{selected_id}**：Accuracy **{test_accuracy:.2%}**，Loss **{test_loss:.5f}**。"))
''')
md('''
## 7.5 解讀與限制

CNN 保留二維筆畫鄰近關係，並以共享卷積核學習局部特徵。新版本也加入學習率調整、
更長的 epoch 上限與停止規則，因此與 MLP 的提升是整體方案比較，不能只歸因於 CNN。
訓練僅一次 seed，且原版測試結果已知；改善幅度是這次 benchmark 的實測觀察，未估計多次重跑的變異。
不因為本次測試結果再反覆調整候選或挑選另一個模型。

參考資料：
- [Keras Simple MNIST convnet](https://keras.io/examples/vision/mnist_convnet/)
- [ReduceLROnPlateau](https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/ReduceLROnPlateau)
- [EarlyStopping](https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/EarlyStopping)

本段數值由實際執行產生，並保存完整訓練紀錄、最佳 checkpoint、模型選擇與測試預測。
''')

for i,c in enumerate(cells):
    c['id']=f'cnn-{i:02d}'
    c['source']=c['source'].splitlines(keepends=True)
nb['cells'].extend(cells)
nb['metadata']['cnn_start_cell']=start
nb['metadata']['diagnostics_start_cell']=len(nb['cells'])
nb['cells'].extend(make_diagnostic_cells())
dest=ROOT/'output'/'AD_HW1_Improved.ipynb'
dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('Appended',len(cells),'CNN cells; execution starts at',start)
