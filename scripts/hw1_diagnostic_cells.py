"""Shared, self-contained Notebook cells for step counts and inference diagnostics."""
import re
import textwrap


def set_student_identity(notebook):
    """Update only the identity line in the first existing markdown cell."""
    cell = notebook['cells'][0]
    source = cell['source']
    was_list = isinstance(source, list)
    text = ''.join(source) if was_list else source
    text, count = re.subn(r'姓名：[^\n]*', '姓名：唐懷毅　學號：P77151087', text, count=1)
    if count != 1:
        raise ValueError('Expected one student identity line in the first cell.')
    cell['source'] = text.splitlines(keepends=True) if was_list else text


def make_diagnostic_cells():
    """Return cells whose Python source also runs directly in Google Colab."""
    cells = []

    def add(kind, source):
        cell = dict(cell_type=kind, metadata={},
                    id=f'hw1-diagnostics-{len(cells):02d}',
                    source=textwrap.dedent(source).strip().splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '''
    # 8. Training steps 與過擬合診斷補充

    ## 8.1 Epoch、batch size 與 training steps

    **1 step** 是處理一個 mini-batch 並更新一次權重；**1 epoch** 是走完一次訓練資料。
    本作業 `fit` 沒有另外設定 `steps_per_epoch`，也沒有丟棄最後不足一批的資料，
    因此 `steps_per_epoch = ceil(訓練樣本數 / batch_size)`；
    `total_training_steps = steps_per_epoch × 實際完成的 epochs`。

    55,000 張資料時，batch size 128 每輪為 **430 steps**，batch size 64 每輪為 **860 steps**。
    固定 15 epochs 分別是 **6,450 / 12,900 steps**；CNN 的 20 epochs 上限是 **8,600 steps**。
    表格另列「最佳 checkpoint steps」，避免把實際訓練總量與保存模型的輪次混淆；
    例如 batch size 128 的第 18 輪 checkpoint 對應 **7,740 steps**；
    實際完成輪次與所選 checkpoint 以執行後表格為準。

    下面直接讀取第 7 節儲存的設定與 history 計算，不會重新訓練模型。
    MLP 列採第 7.1 節載入的比較基準（優先使用前段最新保存結果）；CNN 列採本次第 7 節的結果。
    batch size 比較同時改變每次更新使用的樣本量與固定 epochs 下的更新次數，
    不能把結果只歸因於其中一項。E0 的 5 / 10 / 15 epochs 是同一次訓練的階段觀察。
    ''')

    add('code', '''
    import os, sys, json, math, platform, hashlib
    from pathlib import Path
    from datetime import datetime, timezone
    from IPython.display import display, Markdown

    diag_root = Path.cwd()
    diag_dir = diag_root / 'results' / 'improved'
    diag_summary = json.loads((diag_dir / 'summary.json').read_text(encoding='utf-8'))
    diag_n_train = int(diag_summary['split']['train'])

    def diagnostic_table(headers, rows):
        lines = ['| ' + ' | '.join(headers) + ' |',
                 '| ' + ' | '.join(['---'] * len(headers)) + ' |']
        lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
        display(Markdown('\\n'.join(lines)))

    step_rows = []
    for family, records in [('MLP comparison', diag_summary['previous']), ('CNN', diag_summary)]:
        config_by_id = {config['id']: config for config in records['configs']}
        for experiment in records['experiments']:
            config = config_by_id[experiment['id']]
            steps_per_epoch = math.ceil(diag_n_train / config['batch_size'])
            epochs_ran = len(experiment['history']['loss'])
            step_rows.append(dict(family=family, model=experiment['id'],
                batch_size=config['batch_size'], steps_per_epoch=steps_per_epoch,
                epoch_limit=config.get('max_epochs', config.get('epochs')),
                epochs_ran=epochs_ran, total_training_steps=steps_per_epoch * epochs_ran,
                checkpoint_epoch=experiment['best_epoch'],
                checkpoint_training_steps=steps_per_epoch * experiment['best_epoch']))

    diagnostic_table(['Study', 'Model', 'Batch', 'Steps/epoch', 'Epoch limit',
                      'Epochs run', 'Total steps', 'Best epoch', 'Checkpoint steps'],
        [[row[k] for k in ('family', 'model', 'batch_size', 'steps_per_epoch',
          'epoch_limit', 'epochs_ran', 'total_training_steps', 'checkpoint_epoch',
          'checkpoint_training_steps')] for row in step_rows])

    e0_config = next(c for c in diag_summary['previous']['configs'] if c['id'] == 'E0')
    e0_steps = math.ceil(diag_n_train / e0_config['batch_size'])
    e0_stages = [dict(epoch=row['epoch'], training_steps=e0_steps * row['epoch'],
                     validation_loss=row['validation_loss'],
                     validation_accuracy=row['validation_accuracy'])
                 for row in diag_summary['previous']['epoch_comparison']]
    diagnostic_table(['E0 epoch', 'Cumulative steps', 'Validation loss', 'Validation accuracy'],
        [[row['epoch'], row['training_steps'], f"{row['validation_loss']:.5f}",
          f"{row['validation_accuracy']:.2%}"] for row in e0_stages])
    step_summary = dict(train_samples=diag_n_train,
        formula='ceil(train_samples / batch_size) * epochs',
        records=step_rows, e0_epoch_comparison=e0_stages)
    (diag_dir / 'training_steps.json').write_text(
        json.dumps(step_summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Step counts saved:', diag_dir / 'training_steps.json')
    ''')

    add('markdown', '''
    ## 8.2 固定最佳 checkpoint，關閉 Dropout 的公平比較

    `fit` 記錄的 training metrics 包含啟用中的 Dropout，且累積了該輪不斷更新權重時的結果；
    validation metrics 則是在 epoch 結束後，固定權重並關閉 Dropout 得到。
    因此不能直接用兩條曲線的高度差，宣稱完全沒有過擬合。

    下方重新載入第 7 節已選定的最佳 CNN checkpoint，使用同一組固定權重、相同 batch size、
    相同 sparse cross-entropy 定義，對原訓練集和驗證集各做一次 `predict`。
    `predict` 使用 inference mode，**Dropout 關閉、不更新權重**。
    資料索引與 MNIST 檔案雜湊會核對原實驗；本節不重新訓練、不重新選模，也不重新評估測試集。

    輸出會標示實際執行環境。本機推論結果不代表已完成 Google Colab 執行。
    ''')

    add('code', '''
    os.environ.setdefault('KERAS_HOME', str(diag_root / 'data' / 'keras'))
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
    import numpy as np
    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    tf.keras.utils.set_random_seed(int(diag_summary['seed']))
    tf.config.experimental.enable_op_determinism()
    diag_environment = dict(python=platform.python_version(), tensorflow=tf.__version__,
        keras=tf.keras.__version__, platform=platform.platform(),
        device='GPU' if tf.config.list_physical_devices('GPU') else 'CPU',
        execution_location='Google Colab' if 'google.colab' in sys.modules or
            os.environ.get('COLAB_RELEASE_TAG') else 'Local execution',
        executed_at=datetime.now(timezone.utc).isoformat())
    print(json.dumps(diag_environment, ensure_ascii=False, indent=2))

    (diag_raw, diag_labels), _ = tf.keras.datasets.mnist.load_data()
    diag_data_path = Path(os.environ['KERAS_HOME']) / 'datasets' / 'mnist.npz'
    diag_data_hash = hashlib.sha256(diag_data_path.read_bytes()).hexdigest()
    assert diag_data_hash == diag_summary['data_hash'], 'MNIST data hash differs from training.'
    with np.load(diag_dir / 'split_indices.npz') as diag_indices:
        diag_train_idx = diag_indices['train'].copy()
        diag_val_idx = diag_indices['validation'].copy()
    diag_expected_train, diag_expected_val = train_test_split(
        np.arange(len(diag_labels)), test_size=int(diag_summary['split']['validation']),
        stratify=diag_labels, random_state=int(diag_summary['seed']))
    assert np.array_equal(diag_train_idx, diag_expected_train)
    assert np.array_equal(diag_val_idx, diag_expected_val)
    assert len(diag_train_idx) == diag_n_train and not np.intersect1d(diag_train_idx, diag_val_idx).size

    diag_selected = next(e for e in diag_summary['experiments']
                         if e['id'] == diag_summary['selected_id'])
    assert diag_selected['id'] == min(diag_summary['experiments'],
        key=lambda e: (e['validation_loss'], -e['validation_accuracy'], e['id']))['id']
    diag_checkpoint = diag_dir / 'models' / (diag_selected['id'] + '.keras')
    diag_model = tf.keras.models.load_model(diag_checkpoint, compile=False)
    diag_batch_size = 256
    diag_loss_function = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
    diag_sets = {}
    for diag_name, diag_idx in [('train', diag_train_idx), ('validation', diag_val_idx)]:
        diag_x = diag_raw[diag_idx].astype('float32')[..., None] / 255.0
        diag_y = diag_labels[diag_idx]
        diag_probabilities = diag_model.predict(diag_x, batch_size=diag_batch_size, verbose=0)
        assert np.isfinite(diag_probabilities).all()
        assert np.allclose(diag_probabilities.sum(axis=1), 1.0, atol=1e-5)
        diag_correct = int(np.count_nonzero(diag_probabilities.argmax(axis=1) == diag_y))
        diag_sets[diag_name] = dict(accuracy=diag_correct / len(diag_y),
            loss=float(diag_loss_function(diag_y, diag_probabilities).numpy()),
            correct=diag_correct, total=len(diag_y))
        del diag_x, diag_probabilities

    # float32 reduction and converting softmax probabilities back to cross-entropy
    # can cause a small difference from model.fit's validation-loss accumulation.
    assert np.isclose(diag_sets['validation']['accuracy'], diag_selected['validation_accuracy'], atol=1e-6)
    assert np.isclose(diag_sets['validation']['loss'], diag_selected['validation_loss'], rtol=1e-4, atol=2e-6)
    diag_result = dict(model=diag_selected['id'], checkpoint_epoch=diag_selected['best_epoch'],
        mode='fixed checkpoint, inference mode (Dropout disabled)', sets=diag_sets,
        accuracy_gap_percentage_points=100 * (diag_sets['train']['accuracy'] - diag_sets['validation']['accuracy']),
        loss_gap=diag_sets['validation']['loss'] - diag_sets['train']['loss'],
        inference_batch_size=diag_batch_size, environment=diag_environment,
        checkpoint_sha256=hashlib.sha256(diag_checkpoint.read_bytes()).hexdigest(),
        data_sha256=diag_data_hash)
    (diag_dir / 'overfit_diagnostics.json').write_text(
        json.dumps(diag_result, ensure_ascii=False, indent=2), encoding='utf-8')

    diagnostic_table(['Same checkpoint / inference', 'Samples', 'Correct', 'Accuracy', 'Loss'],
        [[name, row['total'], row['correct'], f"{row['accuracy']:.2%}", f"{row['loss']:.5f}"]
         for name, row in diag_sets.items()])
    display(Markdown(
        f"使用 **{diag_result['model']} 第 {diag_result['checkpoint_epoch']} 輪 checkpoint**。"
        f"訓練 Accuracy 高於驗證 **{diag_result['accuracy_gap_percentage_points']:.2f} 個百分點**；"
        f"驗證 Loss 高於訓練 **{diag_result['loss_gap']:.5f}**。"
        "這是同一固定模型在兩組資料的差距，應與訓練歷程一起判讀，不能單憑高 Accuracy 宣稱零過擬合。"))
    ''')

    add('markdown', '''
    ## 8.3 將固定模型診斷與訓練歷程分開解讀

    下面的表格直接引用第 7 節 history。**表內 train Loss 仍是啟用 Dropout 的 `fit` 紀錄**，
    不與上一表的 inference Loss 混成同一組結果。判讀重點是訓練 Loss 持續改善時，
    validation Loss 是否在最佳輪次後持續惡化。

    原先保存的本機結果中，C0 的 validation Loss 在第 18 輪最低，末兩輪小幅波動；
    C1 則在第 15 輪後，training Loss 繼續下降、validation Loss 上升，呈現較清楚的後期過擬合跡象。
    C0 固定 checkpoint 的 train / validation 差距顯示仍有一定的泛化差距，
    但本輪驗證曲線沒有持續大幅惡化，較適合描述為「有輕微過擬合／泛化差距，未見嚴重失控」。
    第 7 節最終採用驗證 Loss 選出的最佳 checkpoint，並非固定採用最後一輪或訓練 Accuracy 最高的模型。

    以上是單一 seed 的本次觀察；若在 Colab 全部重跑，應以新輸出的表格與曲線更新解讀，
    不把原版數值當作新平台的實測。測試集 99.27% 是先前保存的本機結果，
    本補充章節沒有再次計算該數字，也沒有使用測試結果調整模型。
    ''')

    add('code', '''
    diag_history_rows = []
    for diag_experiment in diag_summary['experiments']:
        diag_h = diag_experiment['history']
        diag_i = diag_experiment['best_epoch'] - 1
        diag_best_val = diag_h['val_loss'][diag_i]
        diag_last_val = diag_h['val_loss'][-1]
        diag_history_rows.append([
            diag_experiment['id'], diag_experiment['best_epoch'], len(diag_h['loss']),
            f"{diag_h['loss'][diag_i]:.5f}", f"{diag_h['loss'][-1]:.5f}",
            f"{diag_best_val:.5f}", f"{diag_last_val:.5f}",
            f"{100 * (diag_last_val / diag_best_val - 1):+.2f}%"])
    diagnostic_table(['Model', 'Best epoch', 'Last epoch', 'Fit train loss @best',
        'Fit train loss @last', 'Validation loss @best', 'Validation loss @last',
        'Validation loss change'], diag_history_rows)
    print('Saved reproducible diagnostics:', diag_dir / 'overfit_diagnostics.json')
    print('This section ran inference only; no optimizer updates or new test-set evaluation.')
    ''')

    add('markdown', '''
    # 9. 匯出本次執行成果

    將本作業的 MLP 結果 JSON / CSV、CNN 結果 JSON / NPZ、圖表與最佳模型打包為 ZIP。
    其中包含第 8 節的 `training_steps.json` 與 `overfit_diagnostics.json`，可用來核對報告。
    只匯出本作業 `results/` 下列出的成果，不包含 Google 帳號、登入資料或系統檔案。
    Google Colab 執行時會下載 ZIP；本機執行時只列印檔案位置。
    Notebook 本身可另外用 Colab「檔案 → 下載 → 下載 .ipynb」保存完整執行輸出。
    ''')

    add('code', '''
    import os, sys, zipfile
    from pathlib import Path

    export_root = Path.cwd()
    export_results = export_root / 'results'
    export_dir = export_root / 'artifact_exports'
    export_dir.mkdir(exist_ok=True)
    export_files = []
    for export_name in ['summary.json', 'experiments.json', 'selection.json', 'experiment_comparison.csv']:
        export_file = export_results / export_name
        if export_file.is_file():
            export_files.append(export_file)
    for export_file in (export_results / 'improved').rglob('*'):
        if not export_file.is_file():
            continue
        export_relative = export_file.relative_to(export_results / 'improved')
        export_allowed = export_file.suffix.lower() in {'.json', '.npz'} or (
            export_relative.parts[0] == 'figures' and export_file.suffix.lower() in {'.png', '.jpg', '.jpeg', '.svg', '.pdf'}) or (
            export_relative.parts[0] == 'models' and export_file.suffix.lower() == '.keras')
        if export_allowed:
            export_files.append(export_file)
    export_archive = export_dir / 'AD_HW1_Colab_Results.zip'
    with zipfile.ZipFile(export_archive, 'w', compression=zipfile.ZIP_DEFLATED) as export_zip:
        for export_file in sorted(set(export_files)):
            export_file.resolve().relative_to(export_results.resolve())
            export_zip.write(export_file, arcname=export_file.relative_to(export_root).as_posix())
    print(f'Exported {len(export_files)} assignment result files: {export_archive}')
    print(f'ZIP size: {export_archive.stat().st_size / (1024 * 1024):.2f} MiB')
    if 'google.colab' in sys.modules or os.environ.get('COLAB_RELEASE_TAG'):
        from google.colab import files
        files.download(str(export_archive))
    else:
        print('Local execution: ZIP saved; no browser download was requested.')
    ''')
    return cells
