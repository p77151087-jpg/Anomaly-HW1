"""Finalize downloaded Colab markdown without changing executed code or outputs.

Usage:
    .venv/Scripts/python.exe scripts/finalize_colab_notebook.py downloaded.ipynb \
        --summary downloaded_results/results/improved/summary.json

The input notebook is updated in place unless --output is supplied. This helper
does not run a kernel, import TensorFlow, retrain models, or regenerate outputs.
"""
import argparse
import copy
import hashlib
import json
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path


MARKDOWN_17 = textwrap.dedent('''
    ## 7.1 MLP 比較基準與候選設定

    下方優先讀取 `results/summary.json`，因此「全部執行」會採用前段本次產生的 MLP 結果。
    若單獨執行 CNN 章節且沒有該檔，才使用嵌入的歷史結果快照。
    程式會列印比較基準的來源與執行環境。

    所有 CNN 候選都從頭訓練，沒有使用測試資料更新權重。
''').strip() + '\n'

MARKDOWN_30 = textwrap.dedent('''
    ## 8.3 將固定模型診斷與訓練歷程分開解讀

    下面的表格直接引用本次第 7 節的 history。
    **表內 train Loss 是啟用 Dropout 的 `fit` 紀錄**，不與上一表的固定 checkpoint inference Loss 混成同一組結果。

    若 training Loss 持續下降，而 validation Loss 在最佳輪次後持續上升，代表後期過擬合的跡象；
    若 validation Loss 只是小幅波動，則不能單憑最後一輪較高就認定嚴重過擬合。
    固定模型的 train / validation 差距也須與驗證曲線一起判讀。

    本次選出的模型、最佳 epoch、固定模型指標及後期變化，均以下方輸出和第 8.2 節表格為準。
    最終模型依 validation Loss 選擇，並非固定採用最後一輪或 training Accuracy 最高的模型。

    本實驗只使用一個 seed，不能以單次高 Accuracy 證明完全沒有過擬合。
    測試結果記錄於第 7.4 節；本補充章節沒有重新評估測試集，也沒有使用測試結果調整模型。
''').strip() + '\n'


def cell_text(cell):
    source = cell['source']
    return ''.join(source) if isinstance(source, list) else source


def set_cell_text(cell, text):
    """Keep the input source representation; only markdown content is mutable."""
    if cell['cell_type'] != 'markdown':
        raise ValueError('Only markdown cells may be edited.')
    cell['source'] = text.splitlines(keepends=True) if isinstance(cell['source'], list) else text


def find_markdown(notebook, cell_id, heading_prefix):
    by_id = [cell for cell in notebook['cells']
             if cell.get('id') == cell_id or cell.get('metadata', {}).get('id') == cell_id]
    if not by_id:
        # Colab may replace IDs while retaining the original headings.
        by_id = [cell for cell in notebook['cells']
                 if cell['cell_type'] == 'markdown' and cell_text(cell).lstrip().startswith(heading_prefix)]
    if len(by_id) != 1 or by_id[0]['cell_type'] != 'markdown':
        raise ValueError(f'Cannot uniquely identify markdown {cell_id}: {heading_prefix}')
    return by_id[0]


def replace_once(cell, old, new):
    text = cell_text(cell)
    if old in text:
        if text.count(old) != 1:
            raise ValueError(f'Ambiguous markdown replacement: {old!r}')
        set_cell_text(cell, text.replace(old, new, 1))
    elif new not in text:
        raise ValueError(f'Expected markdown text not found: {old!r}')


def identity_lines(notebook):
    return re.findall(r'^姓名：[^\r\n]*', cell_text(notebook['cells'][0]), flags=re.MULTILINE)


def code_state(notebook):
    return [(index, copy.deepcopy(cell)) for index, cell in enumerate(notebook['cells'])
            if cell['cell_type'] == 'code']


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def finalize(notebook, summary, summary_sha256, summary_filename):
    """Return an updated copy, asserting that every code cell stays identical."""
    environment = summary.get('environment', {})
    if environment.get('execution_location') != 'Google Colab':
        raise ValueError('--summary must contain an actual Google Colab execution environment.')
    if not summary.get('selected_id') or 'final_test' not in summary:
        raise ValueError('--summary must be the completed CNN results/improved/summary.json.')
    before_codes = code_state(notebook)
    before_identities = identity_lines(notebook)
    if len(before_identities) != 1:
        raise ValueError('Expected exactly one existing student identity line; refusing to replace it.')
    for index, cell in before_codes:
        if cell.get('execution_count') is None or not cell.get('outputs'):
            raise ValueError(f'Code cell {index} has no executed output; use the completed download.')
        if any(output.get('output_type') == 'error' for output in cell['outputs']):
            raise ValueError(f'Code cell {index} contains an error; finalize only after the run succeeds.')

    updated = copy.deepcopy(notebook)
    intro = find_markdown(updated, 'hw1-00', '# HW1：')
    replace_once(intro,
        '本作業以全連接神經網路辨識 0–9，固定使用 **55,000 訓練 / 5,000 驗證 / 10,000 測試**。\n'
        '以十組設定比較模型容量、深度、激活函數、學習率、batch size、Dropout 與最佳化器。',
        '本作業使用神經網路辨識 0–9，固定使用 **55,000 訓練 / 5,000 驗證 / 10,000 測試**。\n'
        '先以十組 MLP 設定比較容量、深度、激活函數、學習率、batch size、Dropout 與最佳化器，再比較兩組 CNN。')

    limitations = find_markdown(updated, 'hw1-12', '## 6. ')
    replace_once(limitations,
        '後續可比較多個 seed、調整各最佳化器的學習率，或另做 CNN / 資料增強實驗。',
        '第 7 節進一步比較 CNN；後續仍可比較多個 seed、調整各最佳化器的學習率，或研究資料增強。')

    cnn_intro = find_markdown(updated, 'cnn-00', '# 7. ')
    replace_once(cnn_intro,
        '上半部保留原先十組 MLP 的實測紀錄。以下是新一輪改善，亦可從本節在新 runtime 獨立執行。',
        '前半部完成十組 MLP 實驗；本節進一步比較兩組 CNN，亦可在具備所需比較基準時獨立執行。')
    set_cell_text(find_markdown(updated, 'cnn-02', '## 7.1 '), MARKDOWN_17)

    cnn_test = find_markdown(updated, 'cnn-08', '## 7.4 ')
    replace_once(cnn_test, '## 7.4 最終測試與原版比較', '## 7.4 最終測試與 MLP 比較基準')
    replace_once(cnn_test, '定義與原版一致。', '定義與 MLP 比較基準一致。')

    cnn_limits = find_markdown(updated, 'cnn-10', '## 7.5 ')
    replace_once(cnn_limits, '因此與 MLP 的提升是整體方案比較', '因此與 MLP 的結果差異是整體方案比較')
    replace_once(cnn_limits, '訓練僅一次 seed', '本次比較僅使用一個 seed')
    replace_once(cnn_limits, '改善幅度是這次 benchmark 的實測觀察', '指標差異是這次 benchmark 的實測觀察')

    inference = find_markdown(updated, 'hw1-diagnostics-02', '## 8.2 ')
    replace_once(inference,
        '輸出會標示實際執行環境。本機推論結果不代表已完成 Google Colab 執行。',
        '輸出會標示本次推論的實際執行環境；報告中的指標應與該次輸出一致。')
    set_cell_text(find_markdown(updated, 'hw1-diagnostics-04', '## 8.3 '), MARKDOWN_30)

    selected = next((row for row in summary.get('experiments', [])
                     if row['id'] == summary['selected_id']), None)
    if selected is None:
        raise ValueError('Selected CNN is missing from the supplied summary.')
    updated.setdefault('metadata', {})['hw1_colab_finalization'] = dict(
        finalized_at_utc=datetime.now(timezone.utc).isoformat(),
        scope='Markdown-only editorial update; executed code cells preserved verbatim as JSON values.',
        execution_provenance_source=summary_filename,
        summary_sha256=summary_sha256,
        execution_environment=copy.deepcopy(environment),
        selected_cnn=summary['selected_id'],
        checkpoint_epoch=selected['best_epoch'],
        test_accuracy=summary['final_test']['accuracy'],
        test_loss=summary['final_test']['loss'],
        unchanged_code_cells_sha256=digest(before_codes))

    assert len(updated['cells']) == len(notebook['cells']), 'Cell count changed.'
    assert code_state(updated) == before_codes, 'An executed code cell changed.'
    assert digest(code_state(updated)) == digest(before_codes), 'Executed code digest changed.'
    assert identity_lines(updated) == before_identities, 'Student identity changed.'
    return updated


def write_ui_texts(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for number, text in [(17, MARKDOWN_17), (30, MARKDOWN_30)]:
        (directory / f'colab_markdown_{number}.txt').write_text(text, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook', type=Path, help='Completed .ipynb downloaded from Colab.')
    parser.add_argument('--summary', type=Path, required=True,
                        help='Colab results/improved/summary.json from the exported results ZIP.')
    parser.add_argument('--output', type=Path, help='Optional output path; default updates the input file.')
    args = parser.parse_args()

    raw_notebook = json.loads(args.notebook.read_text(encoding='utf-8'))
    summary_bytes = args.summary.read_bytes()
    summary = json.loads(summary_bytes.decode('utf-8'))
    updated = finalize(raw_notebook, summary, hashlib.sha256(summary_bytes).hexdigest(), args.summary.name)
    destination = args.output or args.notebook
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    temporary.write_text(json.dumps(updated, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    reread = json.loads(temporary.read_text(encoding='utf-8'))
    assert code_state(reread) == code_state(raw_notebook), 'Serialized code cells changed.'
    assert identity_lines(reread) == identity_lines(raw_notebook), 'Serialized identity changed.'
    temporary.replace(destination)
    print(f'Finalized markdown and summary provenance: {destination}')
    print(f'Preserved {len(code_state(raw_notebook))} executed code cells; SHA-256: {digest(code_state(raw_notebook))}')


if __name__ == '__main__':
    main()
