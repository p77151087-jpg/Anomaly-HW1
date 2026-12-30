"""Simplify the presentation of the existing homework without training models."""
import ast
import copy
import hashlib
import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
BACKUP = OUT / 'archive' / 'before_simplify_20261002'
RESULTS = ROOT / 'results' / 'colab_run' / 'results' / 'improved'
data = json.loads((RESULTS / 'summary.json').read_text(encoding='utf-8'))
diag = json.loads((RESULTS / 'overfit_diagnostics.json').read_text(encoding='utf-8'))
mlp = {e['id']: e for e in data['previous']['experiments']}
cnn = {e['id']: e for e in data['experiments']}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def md(text, identifier):
    return dict(cell_type='markdown', id=identifier, metadata={}, source=text.strip().splitlines(keepends=True))


def simplify_notebook(source):
    old = json.loads(source.read_text(encoding='utf-8'))
    new = copy.deepcopy(old)
    descriptions = {
        1: '# HW1 MNIST 手寫數字辨識\n\n姓名：唐懷毅　學號：P77151087\n\n這份作業先試不同的全連接模型（MLP），再改用卷積模型（CNN）。最後測試 Accuracy 是 **99.31%**，Loss 是 **0.02424**。\n\n以下保留 2026/9/21 在 Colab 跑出的結果。要重跑時，請從第一格往下執行；重跑的數字可能有些差異。\n\n## 1 先準備套件',
        3: '## 2 讀取 MNIST\n\n訓練資料 55,000 張、驗證資料 5,000 張、測試資料 10,000 張。圖片像素除以 255，縮小到 0～1。驗證集用來選模型，測試集用來看最後的表現。',
        5: '## 3 一開始的模型\n\n先用 `Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(10, Softmax)`。Adam 學習率 0.001、batch size 128、訓練 15 輪。\n\n接著每次改一項設定，和 E0 比較：E1、E2 改神經元數；E3 多加一個 64 神經元的隱藏層；E4、E5 換激活函數；E6 改學習率；E7 改 batch size；E8 改 Dropout；E9 改用 SGD。\n\n下面用同一個建模函式跑這些設定，避免重複貼十次程式。',
        7: '## 4 開始訓練\n\n每組都訓練 15 輪，並保留驗證 Loss 最低那一輪的權重。下面的長紀錄可以展開查看。',
        9: '## 5 看看哪一組比較好\n\n比較的是**驗證集**結果。這次 E2（256 個神經元）的驗證 Loss 最低，所以選 E2。\n\nReLU 的驗證 Loss 比 tanh、ELU 低；把神經元減到 64 或多加一層，這次都沒有更好。下面也比較 E0 在第 5、10、15 輪的變化。',
        11: '## 6 測試 MLP\n\n最初 E0 的測試 Accuracy 是 97.83%、Loss 是 0.07299。改成 E2 後，Accuracy 是 **98.03%**、Loss 是 **0.06326**，有進步，但還想再試試 CNN。',
        13: '先把 MLP 結果存起來，後面和 CNN 比較。',
        16: '## 7 再試試 CNN\n\nMLP 會把圖片攤平；CNN 可以從圖片中學習筆畫等局部特徵。這裡使用相同資料切分，圖片改成 `28 × 28 × 1`，方便輸入 CNN。',
        18: '### 建立兩個 CNN\n\nC0：`卷積32 → 池化 → 卷積64 → 池化 → Flatten → Dropout(0.5) → Dense(10)`。兩個卷積層都用 3×3 卷積核與 ReLU，池化大小為 2×2，輸出用 Softmax。\n\nC1 在 Flatten 後多加 `Dense(128, ReLU)`，並把 Dropout 改為 0.4。兩組一起比較，看看加大模型是否有幫助。',
        20: '### 訓練 CNN\n\nAdam 學習率從 0.001 開始、batch size 128、最多 20 輪。驗證 Loss 連續 2 輪沒有明顯改善時，把學習率減半；連續 5 輪沒有明顯改善就停止。仍然保存驗證 Loss 最低的模型。',
        22: '### 觀察訓練曲線\n\n這次 C0 最好的結果在第 20 輪，驗證 Loss 是 0.03128；C1 最好在第 8 輪，驗證 Loss 是 0.03489，第 13 輪停止。\n\nC1 後面雖然訓練 Loss 繼續下降，驗證 Loss 卻上升，有過擬合的跡象。最後選驗證 Loss 較低的 C0。',
        24: '## 8 最後測試結果\n\n載入選好的 C0，再評估測試集。下面保留原本的測試數字、混淆矩陣和判錯的圖片。',
    }
    keep = list(descriptions)
    new['cells'] = []
    for index in keep:
        new['cells'].append(md(descriptions[index], f'simple-text-{index}'))
        cell = copy.deepcopy(old['cells'][index])
        if index == 18:
            # The completed all-cells run read this exact MLP summary from disk.
            # Use the already computed same object; remove the unused 19 KB fallback.
            original = ''.join(cell['source'])
            remaining = original[original.index("print('MLP comparison source:'"):]
            short = "# 使用前面剛完成的 MLP 結果\nprevious = summary\nprevious_source = 'results/summary.json (latest saved MLP results)'\n" + remaining
            assert ast.dump(ast.parse(remaining)) == ast.dump(ast.parse(short[short.index("print('MLP comparison source:'"):]))
            assert data['previous'] == json.loads((RESULTS.parent / 'summary.json').read_text(encoding='utf-8'))
            cell['source'] = short.splitlines(keepends=True)
        if index in (1, 13):
            cell.setdefault('metadata', {}).setdefault('jupyter', {})['source_hidden'] = True
            cell['metadata'].setdefault('colab', {})['inputHidden'] = True
        if index in (7, 20):
            cell.setdefault('metadata', {})['collapsed'] = True
        new['cells'].append(cell)
    new['cells'].append(md('''## 9 訓練步數與過擬合

1 epoch 是看完一次訓練資料；1 step 是用一個 batch 更新一次權重。

- batch size 128：每輪 `ceil(55000 / 128) = 430 steps`，15 輪共 6,450 steps。
- batch size 64：每輪 860 steps，15 輪共 12,900 steps。
- C0 共跑 20 輪，也就是 8,600 steps；C1 實際跑 13 輪，共 5,590 steps，選用第 8 輪的權重。

另外保留原本在 2026/9/21 做的檢查：固定 C0 第 20 輪的權重，關閉 Dropout 後比較訓練與驗證資料。

| 資料 | Accuracy | Loss |
|---|---:|---:|
| 訓練 | 99.71% | 0.01090 |
| 驗證 | 99.16% | 0.03128 |

兩者 Accuracy 差約 0.55 個百分點。C0 比 C1 的驗證結果好，但不能說完全沒有過擬合。上表是原本保存的額外評估；若重跑訓練，需重新做這項檢查。

## 10 心得

這次不是只增加訓練輪數，還試了神經元數、函數、學習率與 CNN。最終 C0 在 10,000 張測試圖片中判對 9,931 張，比 MLP E2 多對 128 張。

Dropout、調整學習率和保留最佳權重，都有助於控制訓練過程。不過這次是整套設定一起比較，不能知道每個方法各自貢獻多少。之後可以試小幅平移、旋轉圖片的資料增強，再用驗證集比較。

這次只使用一個 seed，而且前面已看過同一份測試集的 MLP 結果，所以仍有實驗上的限制。

參考：課程 HW1 投影片、AD_HW1_Sample、[TensorFlow 入門範例](https://www.tensorflow.org/tutorials/quickstart/beginner)、[Keras MNIST CNN 範例](https://keras.io/examples/vision/mnist_convnet/)。''', 'simple-conclusion'))
    new['metadata'].pop('hw1_colab_finalization', None)
    new['metadata']['hw1_simplification'] = {
        'edited_on': '2026-10-02', 'original_notebook_sha256': sha(source),
        'outputs_from': 'Actual Google Colab execution on 2026-09-21; no retraining in this edit.',
        'kept_original_code_cell_indices': keep,
        'only_executable_change': 'CNN setup uses the same preceding MLP summary directly; unused fallback removed.',
        'full_original_notebook': 'archive/before_simplify_20261002/AD_HW1_Improved.ipynb',
        'diagnostic_table': 'Saved fixed-checkpoint inference results from 2026-09-21.',
    }
    for index, cell in zip(keep, [c for c in new['cells'] if c['cell_type'] == 'code']):
        original = old['cells'][index]
        assert cell['outputs'] == original['outputs']
        assert cell['execution_count'] == original['execution_count']
        if index != 18:
            assert cell['source'] == original['source']
        compile(''.join(cell['source']), f'cell-{index}', 'exec')
    (OUT / 'AD_HW1_Improved.ipynb').write_text(json.dumps(new, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return dict(original_cells=len(old['cells']), simplified_cells=len(new['cells']), retained_executed_cells=len(keep),
                original_code_characters=sum(len(''.join(c['source'])) for c in old['cells'] if c['cell_type']=='code'),
                simplified_code_characters=sum(len(''.join(c['source'])) for c in new['cells'] if c['cell_type']=='code'))


def make_report():
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2)
    section.left_margin = section.right_margin = Cm(2.2)
    for name in ('Normal', 'Title', 'Heading 1', 'Heading 2'):
        style = doc.styles[name]
        style.font.name = 'Microsoft JhengHei'
        style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), 'Microsoft JhengHei')
        style.font.color.rgb = RGBColor(0, 0, 0)
        for color in style.element.findall('.//' + qn('w:color')):
            color.attrib.clear()
            color.set(qn('w:val'), '000000')
        for fonts in style.element.findall('.//' + qn('w:rFonts')):
            for key in list(fonts.attrib):
                if key.endswith('Theme'):
                    del fonts.attrib[key]
        for border in style.element.findall('.//' + qn('w:pBdr')):
            border.getparent().remove(border)
    normal = doc.styles['Normal']
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)
    doc.styles['Title'].font.size = Pt(18)
    doc.styles['Heading 1'].font.size = Pt(14)
    doc.styles['Heading 1'].paragraph_format.space_before = Pt(10)
    doc.styles['Heading 1'].paragraph_format.space_after = Pt(6)
    doc.styles['Heading 2'].font.size = Pt(12)
    doc.core_properties.author = '唐懷毅'
    doc.core_properties.title = 'HW1 MNIST 手寫數字辨識'

    def p(text):
        return doc.add_paragraph(text)

    def h(text):
        doc.add_heading(text, level=1)

    def table(headers, rows):
        t = doc.add_table(rows=1, cols=len(headers))
        t.style = 'Table Grid'
        for c, value in zip(t.rows[0].cells, headers):
            c.text = value
            for r in c.paragraphs[0].runs:
                r.bold = True
        repeat = OxmlElement('w:tblHeader')
        t.rows[0]._tr.get_or_add_trPr().append(repeat)
        for values in rows:
            for c, value in zip(t.add_row().cells, values):
                c.text = str(value)
        for row in t.rows:
            cant = OxmlElement('w:cantSplit')
            row._tr.get_or_add_trPr().append(cant)
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.space_after = Pt(3)
                    par.paragraph_format.space_before = Pt(3)
                    for run in par.runs:
                        run.font.size = Pt(10)
        return t

    def figure(name, width):
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(str(RESULTS / 'report_figures' / name), width=Cm(width))

    doc.add_paragraph('HW1 MNIST 手寫數字辨識', style='Title')
    p('姓名：唐懷毅　學號：P77151087')
    p('這次作業先調整全連接模型（MLP），再試卷積模型（CNN）。希望提高辨識正確率，同時降低 Loss。最後使用 C0，測試 Accuracy 為 99.31%，Loss 為 0.02424。')
    h('一開始的模型')
    p('MNIST 圖片是 28×28，先將像素除以 255。資料分成 55,000 張訓練、5,000 張驗證、10,000 張測試，切分 seed 為 42。驗證集用來選模型，測試集用來看最後的表現。')
    p('E0 先把圖片用 Flatten 攤成 784 個數值，再接一層 128 神經元的 Dense（ReLU），加上 Dropout 0.2，最後用 Dense 10（Softmax）辨識 0～9。使用 Adam，學習率 0.001、batch size 128，訓練 15 輪。')
    p('E0 的測試 Accuracy 是 97.83%，Loss 是 0.07299。接著每次改一項設定，看看能不能改善。')
    h('第一次調整 改模型與參數')
    labels = ['原本設定', '隱藏層改成 64', '隱藏層改成 256', '隱藏層改成 128＋64', 'ReLU 改成 tanh', 'ReLU 改成 ELU', '學習率改成 0.0003', 'batch size 改成 64', 'Dropout 改成 0.4', 'Adam 改成 SGD']
    table(['編號', '和 E0 相比的改動', '驗證 Loss', '驗證 Accuracy'], [
        [f'E{i}', labels[i], f"{mlp[f'E{i}']['validation_loss']:.5f}", f"{mlp[f'E{i}']['validation_accuracy']:.2%}"] for i in range(10)])
    p('以上都是各組驗證 Loss 最低那一輪的結果，並非測試集成績。所有 MLP 都訓練 15 輪。')

    doc.add_page_break()
    h('比較後的觀察')
    p('神經元與層數：64 個神經元的結果比 128 個差；改成 256 個後，驗證 Loss 從 0.07937 降到 0.07358。再加一層 64 個神經元，Loss 卻變成 0.08453。所以模型變深不一定會更好，這次選的是 E2 的單一隱藏層 256 個神經元。')
    p('激活函數：ReLU、tanh、ELU 的驗證 Loss 分別是 0.07937、0.09259、0.08460，這次 ReLU 較好。ReLU 在正值區域保留梯度，可能較容易訓練，但這次結果還不能證明原因就是這一點。')
    p('最佳化器：同樣學習率 0.001 下，Adam 的驗證 Loss 是 0.07937，SGD 是 0.59486。這次 Adam 較好；SGD 也可能需要不同學習率或更多訓練，不能直接說它一定比較差。')
    p('學習率與 batch size：學習率降到 0.0003 後，15 輪內的結果較差，可能更新太慢。batch size 改成 64，驗證 Loss 稍微降到 0.07913，但差異很小，而且每輪更新次數也變多了。')
    p('Dropout：提高到 0.4 後，驗證 Loss 變成 0.08451，這次沒有改善。Dropout 是為了減少過擬合，但比例不是越高越好。')
    h('訓練次數也有比較')
    p('下面是同一次 E0 訓練中，第 5、10、15 輪的結果。多訓練幾輪有改善，不過仍要看驗證 Loss，不能只看訓練 Accuracy。')
    table(['Epoch', '累計 training steps', '驗證 Loss', '驗證 Accuracy'], [
        [e['epoch'], f"{e['epoch']*430:,}", f"{e['validation_loss']:.5f}", f"{e['validation_accuracy']:.2%}"] for e in data['previous']['epoch_comparison']])
    p('1 epoch 是看完一次訓練資料；1 step 是用一個 batch 更新一次權重。batch size 128 時，每輪 ceil(55000÷128)＝430 steps，15 輪共 6,450 steps。batch size 64 則每輪 860 steps，15 輪共 12,900 steps。')
    p('MLP 最後選 E2 第 10 輪的權重。它的測試 Accuracy 是 98.03%，Loss 是 0.06326，比最初有進步。')

    doc.add_page_break()
    h('第二次調整 改用 CNN')
    p('接著試 CNN，讓模型直接從圖片學習筆畫等局部特徵。資料切分不變，輸入保留為 28×28×1。C0 的結構是：')
    p('Conv2D 32 → MaxPooling → Conv2D 64 → MaxPooling → Flatten → Dropout 0.5 → Dense 10。')
    p('兩個卷積層都用 3×3 卷積核與 ReLU；池化大小為 2×2。Flatten 後有 1,600 個數值，輸出層用 Softmax。C0 有兩個卷積層、一個 Dense 輸出層，共 34,826 個可訓練參數。')
    p('C1 在 Flatten 後再加 Dense 128（ReLU），Dropout 改成 0.4，共 225,034 個參數。這兩組同時改了隱藏層和 Dropout，所以比較的是整組設定。')
    p('兩組都用 Adam，起始學習率 0.001、batch size 128、最多 20 輪。驗證 Loss 連續 2 輪未明顯改善時，學習率減半（最低 0.00001）；連續 5 輪未明顯改善就停止，判定的 min_delta 是 0.0001。每輪另外保存驗證 Loss 最低的權重。')
    table(['模型', '實際輪數', '最佳輪數', '驗證 Loss', '驗證 Accuracy'], [
        [e['id'], e['epochs_ran'], e['best_epoch'], f"{e['validation_loss']:.5f}", f"{e['validation_accuracy']:.2%}"] for e in data['experiments']])
    figure('learning_curves.png', 15.4)
    p('C0 訓練到第 20 輪，共 8,600 steps。C1 第 13 輪停止，共 5,590 steps，但選用第 8 輪（3,440 steps）的權重。最後 C0 的驗證 Loss 較低，所以選 C0。')

    doc.add_page_break()
    h('最後結果與過擬合檢查')
    table(['模型', '測試 Loss', '測試 Accuracy', '判錯張數'], [
        ['MLP E2', f"{data['previous']['final_test']['loss']:.5f}", '98.03%', 197],
        ['CNN C0', f"{data['final_test']['loss']:.5f}", '99.31%', 69]])
    p('C0 在 10,000 張測試圖片中判對 9,931 張。和 E2 相比，Accuracy 提高 1.28 個百分點，Loss 降低約 61.68%。')
    p('C1 有後期過擬合的跡象：第 8 到 13 輪，訓練 Loss 從 0.02207 降到 0.01217，驗證 Loss 卻從 0.03489 升到 0.03839。因此訓練成績越好，不一定代表沒看過的資料也會更好。')
    p('另外固定 C0 第 20 輪權重、關閉 Dropout，再比較訓練與驗證資料，得到：')
    table(['資料', 'Accuracy', 'Loss'], [[name, f"{diag['sets'][key]['accuracy']:.2%}", f"{diag['sets'][key]['loss']:.5f}"] for name, key in [('訓練', 'train'), ('驗證', 'validation')]])
    p('兩者 Accuracy 差約 0.55 個百分點，還是有差距，不能說完全沒有過擬合。這張表與前頁訓練曲線不同，因為這裡是固定權重且關閉 Dropout 後重新計算。')
    figure('errors.png', 14.7)
    h('心得與可以再改進的地方')
    p('這次除了增加訓練輪數，也比較模型大小、函數、學習率和 CNN。較大的 C1 反而沒有比較好，讓我知道選模型時要看驗證結果。Dropout、調整學習率和保留最佳權重，是這次控制訓練的方法；整體結果有提升，但還不能分出每個方法各自貢獻多少。')
    p('之後可以試小幅平移或旋轉的資料增強，看看是否能再降低 Loss、提高 Accuracy，也可以換幾個 seed 重跑。這次只跑一個 seed，且 MLP 與 CNN 使用同一份測試集，結果還有這些限制。')
    par = p('執行環境：2026/9/21 Google Colab GPU；TensorFlow 2.20.0、Keras 3.13.2。\n參考：課程 HW1 投影片、AD_HW1_Sample、TensorFlow 入門範例、Keras Simple MNIST convnet。\nhttps://www.tensorflow.org/tutorials/quickstart/beginner\nhttps://keras.io/examples/vision/mnist_convnet/')
    for run in par.runs:
        run.font.size = Pt(9)
    # Explicit paragraph/run formatting avoids inherited template theme accents.
    for paragraph in doc.paragraphs:
        for border in paragraph._p.findall('.//' + qn('w:pBdr')):
            border.getparent().remove(border)
        for run in paragraph.runs:
            run.font.color.rgb = RGBColor(0, 0, 0)
            run.font.name = 'Microsoft JhengHei'
            run._r.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), 'Microsoft JhengHei')
    doc.save(OUT / 'AD_HW1_Report_Final.docx')


def main():
    BACKUP.mkdir(parents=True, exist_ok=True)
    for name in ('AD_HW1_Improved.ipynb', 'AD_HW1_Report_Final.docx', 'README.md'):
        if not (BACKUP / name).exists():
            shutil.copy2(OUT / name, BACKUP / name)
    protected = [p for p in RESULTS.rglob('*') if p.is_file()]
    before = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    checks = simplify_notebook(BACKUP / 'AD_HW1_Improved.ipynb')
    make_report()
    assert before == {str(p.relative_to(ROOT)): sha(p) for p in protected}
    checks.update(protected_results_files=len(before), result_files_unchanged=True, training_rerun=False,
                  test_accuracy=data['final_test']['accuracy'], test_loss=data['final_test']['loss'])
    (ROOT / 'tmp' / 'simplification_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
