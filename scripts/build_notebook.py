"""Create the standalone Colab notebook. Training outputs come from execution."""
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip()})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "source": textwrap.dedent(text).strip(), "execution_count": None, "outputs": []})


md("""
# HW1：MNIST 手寫數字辨識

姓名：________　學號：________　班級：________

本作業以全連接神經網路辨識 0–9，固定使用 **55,000 訓練 / 5,000 驗證 / 10,000 測試**。
以十組設定比較模型容量、深度、激活函數、學習率、batch size、Dropout 與最佳化器。
**先依驗證 loss 決定模型與 epoch，再評估測試集。** 測試結果不參與調參。

## 執行方法
在 Google Colab 上傳本檔，選擇「執行階段 → 全部執行」。使用 TensorFlow 2 / Keras，無需掛載私人雲端硬碟。
第一次執行會從 TensorFlow 官方儲存空間下載 MNIST，並在當前工作目錄建立 `data/` 和 `results/`。
同一硬體、套件版本與 seed 下可重現；不同平台及版本可能產生小幅數值差異。
本檔記錄實際執行環境，不將本機結果標成 Colab 結果。
""")

code("""
import os
from pathlib import Path
ROOT = Path.cwd()
os.environ.setdefault('KERAS_HOME', str(ROOT / 'data' / 'keras'))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import sys, json, time, platform, hashlib, csv
from datetime import datetime, timezone
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from IPython.display import display, Markdown

SEED = 42
EPOCHS = 15
RESULTS = ROOT / 'results'
FIGURES = RESULTS / 'figures'
MODELS = RESULTS / 'models'
for folder in (RESULTS, FIGURES, MODELS):
    folder.mkdir(parents=True, exist_ok=True)
try:
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass  # Colab 若已初始化 runtime，維持既有 thread 設定。
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()
environment = {
    'python': platform.python_version(), 'tensorflow': tf.__version__,
    'keras': tf.keras.__version__, 'platform': platform.platform(),
    'device': 'GPU' if tf.config.list_physical_devices('GPU') else 'CPU',
    'execution_location': 'Google Colab' if 'google.colab' in sys.modules else 'Local execution',
    'executed_at': datetime.now(timezone.utc).isoformat(),
}
print(json.dumps(environment, ensure_ascii=False, indent=2))
""")

md("""
## 1. 資料與前處理

使用分層抽樣保持各數字的比例，切分 seed 固定為 42。驗證集用於選擇模型，測試集保留至最後。
像素除以 255.0 並轉成 float32；標籤維持整數，不必 one-hot encoding。
""")
code("""
(x_all_raw, y_all), (x_test_raw, y_test) = tf.keras.datasets.mnist.load_data()
all_indices = np.arange(len(y_all))
train_indices, val_indices = train_test_split(
    all_indices, test_size=5000, random_state=SEED, stratify=y_all)
x_train = x_all_raw[train_indices].astype('float32') / 255.0
x_val = x_all_raw[val_indices].astype('float32') / 255.0
x_test = x_test_raw.astype('float32') / 255.0
y_train, y_val = y_all[train_indices], y_all[val_indices]
assert (len(y_train), len(y_val), len(y_test)) == (55000, 5000, 10000)
assert len(np.intersect1d(train_indices, val_indices)) == 0
assert np.isfinite(x_train).all() and 0 <= x_train.min() <= x_train.max() <= 1
np.savez_compressed(RESULTS / 'split_indices.npz', train=train_indices, validation=val_indices)
data_path = Path(os.environ['KERAS_HOME']) / 'datasets' / 'mnist.npz'
data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
print('Train:', x_train.shape, 'Validation:', x_val.shape, 'Test:', x_test.shape)
print('MNIST SHA-256:', data_hash)
print('Train class counts:', np.bincount(y_train).tolist())
print('Validation class counts:', np.bincount(y_val).tolist())
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for digit, ax in enumerate(axes.flat):
    index = np.flatnonzero(y_train == digit)[0]
    ax.imshow(x_train[index], cmap='gray')
    ax.set_title(f'Label: {digit}')
    ax.axis('off')
fig.tight_layout()
plt.show()
""")

md("""
## 2. 控制變因與模型設定

基準 E0 為 `Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(10, Softmax)`。
基準使用 Adam、learning rate 0.001、batch size 128，訓練 15 epochs。
E1–E9 各自與 E0 比較。E3 在既有隱藏區塊後增加 Dense(64)，同時增加深度與參數量，
因此其結果不能單獨歸因於「深度」。所有實驗都保留第一個隱藏層後的一個 Dropout。

每一組使用相同切分與 seed，以完整 15 輪觀察訓練趨勢；保存驗證 loss 最低的 epoch。
SGD 與 Adam 在相同學習率、相同訓練預算下比較，這不代表已找到兩者各自的最佳設定。
""")
code("""
base = dict(hidden=[128], activation='relu', dropout=0.2, optimizer='adam',
            learning_rate=0.001, batch_size=128, epochs=EPOCHS)
changes = [
    ('E0', 'Baseline', {}),
    ('E1', '64 neurons', {'hidden': [64]}),
    ('E2', '256 neurons', {'hidden': [256]}),
    ('E3', '128 + 64 neurons', {'hidden': [128, 64]}),
    ('E4', 'Tanh', {'activation': 'tanh'}),
    ('E5', 'ELU', {'activation': 'elu'}),
    ('E6', 'Learning rate 0.0003', {'learning_rate': 0.0003}),
    ('E7', 'Batch size 64', {'batch_size': 64}),
    ('E8', 'Dropout 0.4', {'dropout': 0.4}),
    ('E9', 'SGD', {'optimizer': 'sgd'}),
]
configs = [dict(base, **change, id=exp_id, label=label) for exp_id, label, change in changes]

def build_model(config):
    layers = [tf.keras.layers.Input(shape=(28, 28)), tf.keras.layers.Flatten()]
    for index, units in enumerate(config['hidden']):
        layers.append(tf.keras.layers.Dense(units, activation=config['activation']))
        if index == 0:
            layers.append(tf.keras.layers.Dropout(config['dropout']))
    layers.append(tf.keras.layers.Dense(10, activation='softmax'))
    model = tf.keras.Sequential(layers)
    opt_class = tf.keras.optimizers.Adam if config['optimizer'] == 'adam' else tf.keras.optimizers.SGD
    model.compile(optimizer=opt_class(learning_rate=config['learning_rate']),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                  metrics=['accuracy'])
    return model

def markdown_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    display(Markdown('\\n'.join(lines)))

markdown_table(['ID','Hidden','Activation','Dropout','Optimizer','LR','Batch','Epochs'],
    [[c['id'], c['hidden'], c['activation'], c['dropout'], c['optimizer'],
      c['learning_rate'], c['batch_size'], c['epochs']] for c in configs])
build_model(configs[0]).summary()
""")

md("""
## 3. 訓練所有實驗

以下過程只存取訓練與驗證資料。每組重新初始化模型和亂數 seed。
儲存完整 history 與最佳驗證 checkpoint；每輪輸出 train/validation loss、accuracy。
""")
code("""
class BestValidation(tf.keras.callbacks.Callback):
    def __init__(self, exp_id):
        super().__init__()
        self.exp_id = exp_id
        self.best_loss = float('inf')
        self.best_epoch = 0
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if logs['val_loss'] < self.best_loss:
            self.best_loss = float(logs['val_loss'])
            self.best_epoch = epoch + 1
            self.best_weights = self.model.get_weights()
        print(f"{self.exp_id} epoch {epoch+1:02d}: loss={logs['loss']:.4f}, "
              f"acc={logs['accuracy']:.4f}, val_loss={logs['val_loss']:.4f}, "
              f"val_acc={logs['val_accuracy']:.4f}", flush=True)

experiments = []
for config in configs:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = build_model(config)
    best = BestValidation(config['id'])
    start = time.perf_counter()
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                        epochs=config['epochs'], batch_size=config['batch_size'],
                        shuffle=True, callbacks=[best], verbose=0)
    elapsed = time.perf_counter() - start
    model.set_weights(best.best_weights)
    model.save(MODELS / f"{config['id']}.keras")
    hist = {key: [float(v) for v in values] for key, values in history.history.items()}
    row = {'id': config['id'], 'parameters': model.count_params(),
           'best_epoch': best.best_epoch, 'validation_loss': best.best_loss,
           'validation_accuracy': hist['val_accuracy'][best.best_epoch - 1],
           'elapsed_seconds': elapsed, 'history': hist}
    experiments.append(row)
    (RESULTS / 'experiments.json').write_text(json.dumps(experiments, indent=2), encoding='utf-8')
    print(f"{config['id']} finished: best epoch={best.best_epoch}, elapsed={elapsed:.1f}s", flush=True)
""")

md("""
## 4. 依驗證集選擇模型

選擇規則事先固定為最小 validation loss。同列的 accuracy 來自同一 checkpoint，
不把不同 epoch 的最小 loss 和最大 accuracy 拼成同一筆結果。
以下比較完成後，才進入測試集評估。
""")
code("""
selected = min(experiments, key=lambda row: (row['validation_loss'], row['id']))
selected_id = selected['id']
selected_config = next(c for c in configs if c['id'] == selected_id)
(RESULTS / 'selection.json').write_text(json.dumps({
    'selected_id': selected_id, 'selection_rule': 'minimum validation loss',
    'selection_frozen_at': datetime.now(timezone.utc).isoformat(),
    'selected_config': selected_config}, indent=2), encoding='utf-8')
markdown_table(['ID','Parameters','Best epoch','Val loss','Val accuracy','Time (s)'],
    [[e['id'],e['parameters'],e['best_epoch'],f"{e['validation_loss']:.5f}",
      f"{e['validation_accuracy']:.2%}",f"{e['elapsed_seconds']:.1f}"] for e in experiments])
print('Selected using validation loss:', selected_id, selected_config)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
ids = [e['id'] for e in experiments]
colors = ['#d97706' if i == selected_id else '#2563a6' for i in ids]
axes[0].bar(ids, [e['validation_loss'] for e in experiments], color=colors)
axes[0].set(ylabel='Validation loss', title='Loss at selected checkpoint')
axes[1].bar(ids, [100*e['validation_accuracy'] for e in experiments], color=colors)
axes[1].set(ylabel='Validation accuracy (%)', title='Accuracy at the same checkpoint')
axes[1].set_ylim(0, 100)
fig.tight_layout()
fig.savefig(FIGURES / 'validation_comparison.png', dpi=170)
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(11.2, 7))
for row, exp_id in enumerate(['E0', selected_id]):
    record = next(e for e in experiments if e['id'] == exp_id)
    h = record['history']
    epochs = np.arange(1, len(h['loss'])+1)
    for col, metric in enumerate(['loss', 'accuracy']):
        ax = axes[row, col]
        ax.plot(epochs, h[metric], label='Train')
        ax.plot(epochs, h['val_'+metric], label='Validation')
        ax.axvline(record['best_epoch'], color='gray', linestyle=':', label='Selected epoch')
        ax.set(title=f'{exp_id}: {metric}', xlabel='Epoch', ylabel=metric.capitalize())
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / 'learning_curves.png', dpi=170)
plt.show()
baseline_history = experiments[0]['history']
epoch_comparison = [dict(source_id='E0', epoch=i,
    validation_loss=baseline_history['val_loss'][i-1],
    validation_accuracy=baseline_history['val_accuracy'][i-1]) for i in (5,10,15)]
markdown_table(['E0 epoch','Val loss','Val accuracy'],
    [[e['epoch'], f"{e['validation_loss']:.5f}", f"{e['validation_accuracy']:.2%}"] for e in epoch_comparison])
""")

md("""
## 5. 最終測試與錯誤分析

模型選擇已固定。以下才對基準與最終模型各做一次完整測試集預測，
由同一份預測計算 loss、accuracy 與混淆矩陣。若選中 E0，直接共用同一份評估。
不根據測試結果重新挑選模型。
""")
code("""
def test_predictions(exp_id):
    trained = tf.keras.models.load_model(MODELS / f'{exp_id}.keras', compile=False)
    probabilities = trained.predict(x_test, batch_size=256, verbose=0)
    predictions = probabilities.argmax(axis=1)
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)(y_test, probabilities)
    metrics = {'loss': float(loss.numpy()), 'accuracy': float(np.mean(predictions == y_test))}
    return trained, predictions, probabilities, metrics

baseline_model, baseline_predictions, baseline_probs, baseline_test = test_predictions('E0')
if selected_id == 'E0':
    final_model, predictions, probabilities, final_metrics = baseline_model, baseline_predictions, baseline_probs, baseline_test
else:
    final_model, predictions, probabilities, final_metrics = test_predictions(selected_id)
cm = confusion_matrix(y_test, predictions, labels=np.arange(10))
details = classification_report(y_test, predictions, labels=np.arange(10), output_dict=True, zero_division=0)
per_class = [{'digit': digit, 'precision': details[str(digit)]['precision'],
              'recall': details[str(digit)]['recall'], 'f1': details[str(digit)]['f1-score'],
              'support': int(details[str(digit)]['support'])} for digit in range(10)]
confusions = sorted([{'true': i, 'pred': j, 'count': int(cm[i,j])}
    for i in range(10) for j in range(10) if i != j and cm[i,j] > 0],
    key=lambda item: (-item['count'], item['true'], item['pred']))
final_test = dict(final_metrics, correct=int(np.sum(predictions == y_test)), total=len(y_test),
                  confusion_matrix=cm.tolist(), per_class=per_class, top_confusions=confusions[:10])
assert cm.sum() == 10000 and int(np.trace(cm)) == final_test['correct']
assert np.isclose(final_test['accuracy'], final_test['correct']/10000)
markdown_table(['Model','Test loss','Test accuracy'],
    [['E0 baseline',f"{baseline_test['loss']:.5f}", f"{baseline_test['accuracy']:.2%}"],
     [f'{selected_id} selected',f"{final_test['loss']:.5f}", f"{final_test['accuracy']:.2%}"]])
final_model.summary()

fig, ax = plt.subplots(figsize=(8.4, 7))
im = ax.imshow(cm, cmap='Blues')
fig.colorbar(im, ax=ax, fraction=0.045)
ax.set(xticks=range(10), yticks=range(10), xlabel='Predicted digit', ylabel='True digit',
       title=f'{selected_id}: Test confusion matrix')
for i in range(10):
    for j in range(10):
        ax.text(j, i, str(cm[i,j]), ha='center', va='center', fontsize=8,
                color='white' if cm[i,j] > cm.max()/2 else 'black')
fig.tight_layout()
fig.savefig(FIGURES / 'confusion_matrix.png', dpi=170)
plt.show()

wrong_indices = np.flatnonzero(predictions != y_test)
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for ax, index in zip(axes.flat, wrong_indices[:10]):
    ax.imshow(x_test[index], cmap='gray')
    ax.set_title(f'True {y_test[index]} / Pred {predictions[index]}', fontsize=10)
    ax.axis('off')
for ax in axes.flat[min(10,len(wrong_indices)):]:
    ax.axis('off')
fig.suptitle('First 10 errors in test-set order')
fig.tight_layout()
fig.savefig(FIGURES / 'errors.png', dpi=170)
plt.show()
markdown_table(['True','Predicted','Count'],
    [[e['true'],e['pred'],e['count']] for e in confusions[:5]])
np.savez_compressed(RESULTS / 'test_predictions.npz', y_true=y_test,
                    predicted=predictions, probabilities=probabilities,
                    baseline_predictions=baseline_predictions, baseline_probabilities=baseline_probs)
""")

md("""
## 6. 儲存結果與解讀限制

`summary.json`、實驗 CSV、圖表與模型 checkpoint 可供報告核對。
本實驗是單一 seed 的控制比較，小幅差異不能證明某個設定在所有重跑中都比較好。
Dropout 在訓練時啟用、驗證時關閉，因此 train 與 validation 曲線差距不能單独用來斷言過擬合。
SGD 若在相同 learning rate 下較差，只能說明本次設定與預算的結果。
後續可比較多個 seed、調整各最佳化器的學習率，或另做 CNN / 資料增強實驗。

Loss 衡量預測機率與真實標籤的差異；Accuracy 是預測正確比例，兩者不一定同步改善。
""")
code("""
summary = dict(environment=environment, seed=SEED,
    split={'train':len(y_train), 'validation':len(y_val), 'test':len(y_test)},
    configs=configs, experiments=experiments, selected_id=selected_id,
    selection_rule='minimum validation loss', baseline_test=baseline_test,
    final_test=final_test, epoch_comparison=epoch_comparison, data_hash=data_hash)
(RESULTS / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
with (RESULTS / 'experiment_comparison.csv').open('w', encoding='utf-8-sig', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=['id','parameters','best_epoch','validation_loss','validation_accuracy','elapsed_seconds'])
    writer.writeheader()
    writer.writerows({k:v for k,v in e.items() if k != 'history'} for e in experiments)
display(Markdown(f"最終選擇 **{selected_id}**。測試 Loss **{final_test['loss']:.5f}**，"
                 f"Accuracy **{final_test['accuracy']:.2%}**（{final_test['correct']}/10000）。"))
print('Results saved:', RESULTS)
""")

md("""
## 參考資料

- 課程投影片：2026_AD_Homework，HW1，第 2–6 頁。
- [TensorFlow MNIST dataset](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data)
- [TensorFlow beginner tutorial](https://www.tensorflow.org/tutorials/quickstart/beginner)
- [SparseCategoricalCrossentropy](https://www.tensorflow.org/api_docs/python/tf/keras/losses/SparseCategoricalCrossentropy)

程式與文字使用 AI 工具協助整理，實驗數值來自本 Notebook 的實際執行輸出。
""")

for index, cell in enumerate(cells):
    cell['id'] = f'hw1-{index:02d}'
    cell['source'] = cell['source'].splitlines(keepends=True)
notebook = {'nbformat':4, 'nbformat_minor':5,
    'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                'language_info':{'name':'python'}, 'colab':{'provenance':[]}}, 'cells':cells}
output = ROOT / 'output' / 'AD_HW1.ipynb'
output.parent.mkdir(exist_ok=True)
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
print(output)
