"""Build the HW1 Word report from completed, measured experiment results.

Run with the bundled document Python runtime after the artifact operation marker.
No experiment values are generated here. Missing data aborts report creation.
The resulting DOCX must be rendered and inspected before delivery.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FONT = "Microsoft JhengHei"
BODY_PT = 10.5


def finite(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite measured number")
    return float(value)


def pct(value):
    return f"{value * 100:.2f}%"


def loss(value):
    return f"{value:.4f}"


def delta_text(value, unit="", decimals=4):
    if abs(value) < 0.5 * 10 ** (-decimals):
        return f"差異小於 {0.5 * 10 ** (-decimals):.{decimals + 1}f}{unit}"
    return f"{'上升' if value > 0 else '下降'} {abs(value):.{decimals}f}{unit}"


def display(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def read_data(path, figure_dir):
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("environment", "seed", "split", "configs", "experiments", "selected_id",
                "baseline_test", "final_test", "epoch_comparison", "data_hash", "selection_rule"):
        if key not in data:
            raise ValueError(f"Missing result field: {key}")
    if data["split"] != {"train": 55000, "validation": 5000, "test": 10000}:
        raise ValueError("Expected the assignment split of 55,000 / 5,000 / 10,000")
    if data["seed"] != 42:
        raise ValueError("This report describes split and experiment seed 42")
    configs = {row["id"]: row for row in data["configs"]}
    results = {row["id"]: row for row in data["experiments"]}
    expected = {f"E{i}" for i in range(10)}
    if set(configs) != expected or set(results) != expected:
        raise ValueError("This report expects ten completed experiments E0 through E9")
    for eid, cfg in configs.items():
        for key in ("hidden", "activation", "dropout", "optimizer", "learning_rate", "batch_size", "epochs"):
            if key not in cfg:
                raise ValueError(f"Missing configuration field {eid}.{key}")
        result = results[eid]
        for key in ("parameters", "best_epoch", "validation_loss", "validation_accuracy", "elapsed_seconds", "history"):
            if key not in result:
                raise ValueError(f"Missing result field {eid}.{key}")
        for key in ("parameters", "best_epoch", "validation_loss", "validation_accuracy", "elapsed_seconds"):
            finite(result[key], f"{eid}.{key}")
        for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
            values = result["history"][key]
            if len(values) != cfg["epochs"]:
                raise ValueError(f"Incomplete history for {eid}.{key}")
            for value in values:
                finite(value, f"{eid}.history.{key}")
        idx = int(result["best_epoch"]) - 1
        if not 0 <= idx < cfg["epochs"]:
            raise ValueError(f"Invalid best epoch for {eid}")
        if not math.isclose(result["validation_loss"], min(result["history"]["val_loss"]), rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError(f"Validation loss is not the best checkpoint for {eid}")
    selected = data["selected_id"]
    if selected not in results or not math.isclose(results[selected]["validation_loss"], min(r["validation_loss"] for r in results.values()), rel_tol=1e-5, abs_tol=1e-7):
        raise ValueError("Selected model must have the minimum validation loss")
    for name in ("baseline_test", "final_test"):
        finite(data[name]["loss"], f"{name}.loss")
        acc = finite(data[name]["accuracy"], f"{name}.accuracy")
        if not 0 <= acc <= 1:
            raise ValueError(f"Invalid {name} accuracy")
    final = data["final_test"]
    if final["total"] != 10000:
        raise ValueError("Final test size is not 10,000")
    matrix = final["confusion_matrix"]
    if len(matrix) != 10 or any(len(row) != 10 for row in matrix):
        raise ValueError("Confusion matrix must be 10 by 10")
    if sum(map(sum, matrix)) != final["total"] or sum(matrix[i][i] for i in range(10)) != final["correct"]:
        raise ValueError("Confusion matrix disagrees with final test counts")
    if abs(final["correct"] / final["total"] - final["accuracy"]) > 1e-5:
        raise ValueError("Final accuracy disagrees with correct count")
    if {row["digit"] for row in final["per_class"]} != set(range(10)):
        raise ValueError("Per-class metrics must include digits 0 to 9")
    for filename in ("learning_curves.png", "validation_comparison.png", "confusion_matrix.png", "errors.png"):
        image = figure_dir / filename
        if not image.is_file():
            raise FileNotFoundError(f"Measured result figure is missing: {image}")
        with Image.open(image) as pic:
            pic.verify()
    return data, configs, results


def font(run, size=None, bold=None, color="000000"):
    run.font.name = FONT
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    return run


def setup_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(1.7)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.footer_distance = Cm(0.7)
    style_sizes = {"Normal": BODY_PT, "Title": 23, "Subtitle": 12, "Heading 1": 15,
                   "Heading 2": 11.5, "Caption": 9}
    for name, size in style_sizes.items():
        st = doc.styles[name]
        st.font.name = FONT
        st._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
        st.font.size = Pt(size)
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.space_after = Pt(6 if name == "Normal" else 7)
        st.paragraph_format.line_spacing = 1.18
        if name.startswith("Heading"):
            st.paragraph_format.space_before = Pt(8)
            st.paragraph_format.keep_with_next = True
        if name in ("Title", "Subtitle"):
            st.paragraph_format.space_before = Pt(0)
        rpr = st._element.get_or_add_rPr()
        for el in rpr.findall(qn("w:color")):
            for attr in ("themeColor", "themeTint", "themeShade"):
                el.attrib.pop(qn("w:" + attr), None)
        ppr = st._element.get_or_add_pPr()
        for el in ppr.findall(qn("w:pBdr")):
            ppr.remove(el)
    doc.styles["Title"].font.bold = True
    doc.core_properties.title = "MNIST 手寫數字辨識與神經網路參數比較"
    doc.core_properties.subject = "2026 AD Homework HW1"
    doc.core_properties.author = ""
    doc.core_properties.keywords = "MNIST, HW1, 神經網路, TensorFlow"
    return doc


def para(doc, text, size=None, bold=False, keep=False, after=6):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = keep
    p.paragraph_format.widow_control = True
    p.paragraph_format.space_after = Pt(after)
    font(p.add_run(text), size, bold)
    return p


def heading(doc, text, level=1):
    doc.add_heading(text, level)


def new_page(doc, title):
    doc.add_page_break()
    heading(doc, title)


def table(doc, headers, rows, widths, size=9.5):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for c, width in zip(t.columns, widths):
        c.width = Cm(width)
    prop = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "D9D9D9")
        borders.append(el)
    prop.append(borders)
    margins = OxmlElement("w:tblCellMar")
    for edge in ("top", "bottom", "left", "right"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:w"), "75" if edge in ("top", "bottom") else "90")
        el.set(qn("w:type"), "dxa")
        margins.append(el)
    prop.append(margins)
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for i, values in enumerate([headers] + rows):
        row = t.rows[0] if i == 0 else t.add_row()
        no_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(no_split)
        for j, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.06
            font(p.add_run(str(value)), size, i == 0)
            if i == 0:
                fill = OxmlElement("w:shd")
                fill.set(qn("w:fill"), "E9EDF2")
                cell._tc.get_or_add_tcPr().append(fill)
    para(doc, "", size=2, after=1)
    return t


def figure(doc, path, caption, max_height=3.0, max_width=6.6):
    with Image.open(path) as im:
        width_px, height_px = im.size
    width = min(max_width, max_height * width_px / height_px)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    pic = p.add_run().add_picture(str(path), width=Inches(width))
    pic._inline.docPr.set("descr", caption)
    cap = doc.add_paragraph(caption, "Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(7)


def architecture(cfg):
    parts = ["784 個輸入"]
    for i, width in enumerate(cfg["hidden"]):
        parts.append(f"Dense {width}（{cfg['activation']}）")
        if i == 0:
            parts.append(f"Dropout {cfg['dropout']:.0%}")
    parts.append("Dense 10（softmax）")
    return " → ".join(parts)


def contrast(result, base):
    dl = result["validation_loss"] - base["validation_loss"]
    da = (result["validation_accuracy"] - base["validation_accuracy"]) * 100
    return f"驗證 Loss {delta_text(dl)}，驗證 Accuracy {delta_text(da, ' 個百分點', 2)}"


def build(data, cfgs, rows, figures, output, args):
    doc = setup_document()
    base = rows["E0"]
    sid = data["selected_id"]
    selected = rows[sid]
    scfg = cfgs[sid]
    final, baseline = data["final_test"], data["baseline_test"]
    ordered = [f"E{i}" for i in range(10)]
    doc.add_paragraph("MNIST 手寫數字辨識\n與神經網路參數比較", "Title")
    doc.add_paragraph("2026 AD Homework HW1 實驗報告", "Subtitle")
    para(doc, f"姓名：{args.name or '________________'}　學號：{args.student_id or '________________'}")
    para(doc, f"班級：{args.class_name or '________________'}", after=10)
    heading(doc, "一 研究目標與主要結果")
    para(doc, f"本作業以 MNIST 手寫數字影像建立 0 至 9 的十類分類模型，並比較神經網路的寬度、深度、激活函數與訓練參數。十組設定皆使用相同資料切分，依驗證 Loss 選出 {sid}，再以保留的 10,000 張測試影像進行最終評估。最終測試 Loss 為 {loss(final['loss'])}，Accuracy 為 {pct(final['accuracy'])}，共正確辨識 {final['correct']:,} 張。")
    para(doc, f"同一測試集上，基準模型 E0 的 Loss 為 {loss(baseline['loss'])}、Accuracy 為 {pct(baseline['accuracy'])}。最終模型的 Accuracy 相較基準{delta_text((final['accuracy'] - baseline['accuracy']) * 100, ' 個百分點', 2)}。這是固定種子的一次實驗結果，差異大小不等同於統計顯著性。")
    heading(doc, "資料與前處理", 2)
    table(doc, ["資料用途", "影像數", "使用方式"], [
        ["訓練集", "55,000", "更新模型權重"],
        ["驗證集", "5,000", "選擇 epoch 與模型設定"],
        ["測試集", "10,000", "設定凍結後的最終評估"],
    ], [3.2, 2.8, 11.0], 10)
    para(doc, "MNIST 每張影像為 28 × 28 的灰階圖片。程式將像素轉為 float32 後除以 255，使其位於 0 至 1，並攤平成 784 維向量。原始 60,000 張開發資料以 seed 42 作分層切分，維持數字類別的比例；原始測試資料完整保留。[1][2]")
    heading(doc, "基準模型與損失函數", 2)
    para(doc, architecture(cfgs["E0"]), bold=True)
    para(doc, "隱藏層學習像素與數字類別的非線性關係；Dropout 只放在第一個隱藏層之後，訓練時隨機關閉部分神經元，推論時停用。輸出層 softmax 產生十類機率，標籤保留整數 0 至 9。Loss 使用 SparseCategoricalCrossentropy(from_logits=False)，與 softmax 的機率輸出相符。[3]")

    new_page(doc, "二 實驗設計與執行環境")
    para(doc, "各組以 E0 為比較基準，每次主要改動一項設定。固定分層資料切分、隨機種子、前處理與評估方式，讓結果較能反映該因素的影響。每組皆從新的權重初始化開始訓練 15 個 epochs，記錄每個 epoch 的訓練與驗證指標。")
    factors = {"E0": "基準", "E1": "減少神經元", "E2": "增加神經元", "E3": "增加隱藏層", "E4": "改用 tanh", "E5": "改用 ELU", "E6": "降低學習率", "E7": "縮小 batch", "E8": "增加 Dropout", "E9": "改用 SGD"}
    table(doc, ["編號", "比較因素", "隱藏層與函數", "Dropout", "最佳化器與學習率", "Batch"], [
        [eid, factors[eid], " / ".join(map(str, cfgs[eid]["hidden"])) + "\n" + cfgs[eid]["activation"],
         f"{cfgs[eid]['dropout']:.0%}", f"{cfgs[eid]['optimizer']}\n{cfgs[eid]['learning_rate']:g}", cfgs[eid]["batch_size"]]
        for eid in ordered
    ], [1.1, 3.0, 4.3, 2.0, 4.4, 2.2], 9.5)
    heading(doc, "比較與選擇規則", 2)
    para(doc, "每組先取驗證 Loss 最低的 epoch，保存當時的模型權重，再比較十組的最低驗證 Loss，決定最終設定。驗證 Accuracy 是同一個被選中 epoch 的數值，未另外挑選最高 Accuracy。最佳 epoch 因設定而異，因此表格也列出其位置。")
    para(doc, "所有設定與選擇結果凍結後，才對基準模型及最終模型執行測試。測試結果不參與調參。縮小 batch size 會增加每個 epoch 的權重更新次數；本實驗固定 epoch 數，並非固定更新次數或計算預算。SGD 也只比較表列的設定，不能據此代表所有 SGD 參數的效果。")
    heading(doc, "實際執行環境", 2)
    env = data["environment"]
    for key in ("python", "tensorflow", "keras", "platform", "device", "executed_at"):
        if key not in env:
            raise ValueError(f"Missing actual environment field: {key}")
    para(doc, f"本次量測環境：{display(env['platform'])}；裝置：{display(env['device'])}。Python {display(env['python'])}，TensorFlow {display(env['tensorflow'])}，Keras {display(env['keras'])}。執行時間：{display(env['executed_at'])}。", size=9.5)
    para(doc, "繳交的 Notebook 支援 Google Colab 重現。報告數值來自上述實際環境；不同硬體、套件版本與非確定性運算可能使重跑結果略有差異。", size=9.5)

    new_page(doc, "三 驗證結果與模型選擇")
    para(doc, f"下表使用各組最低驗證 Loss 的檢查點。依事先設定的規則，{sid} 的驗證 Loss 為 {loss(selected['validation_loss'])}，是本次十組中最低的數值，因此選為最終模型。Loss 與 Accuracy 反映的面向不同：前者考慮正確類別的預測機率，後者只計算分類是否正確。")
    table(doc, ["編號", "參數量", "最佳 epoch", "驗證 Loss", "驗證 Accuracy", "秒數"], [
        [eid + (" *" if eid == sid else ""), f"{rows[eid]['parameters']:,}", rows[eid]["best_epoch"],
         loss(rows[eid]["validation_loss"]), pct(rows[eid]["validation_accuracy"]), f"{rows[eid]['elapsed_seconds']:.1f}"]
        for eid in ordered
    ], [1.4, 3.0, 2.7, 3.1, 4.0, 2.8], 9.5)
    para(doc, "* 為選中的模型。秒數是本次環境的實際量測，僅供成本參考；執行先後、編譯與硬體狀態也會影響耗時。", size=9, after=3)
    figure(doc, figures / "validation_comparison.png", "圖 1 各設定在選中 epoch 的驗證結果", max_height=2.8)
    ranking = sorted(rows.values(), key=lambda r: r["validation_loss"])
    runner = ranking[1]
    para(doc, f"第二低驗證 Loss 為 {runner['id']} 的 {loss(runner['validation_loss'])}，與最終模型相差 {runner['validation_loss'] - selected['validation_loss']:.4f}。這個排序只描述本次資料切分及種子的觀測結果。若差距很小，應以多個種子重複訓練，確認平均表現與變異，再討論穩定優勢。")

    new_page(doc, "四 架構與參數影響分析")
    heading(doc, "神經元數量與隱藏層", 2)
    para(doc, f"E1 將隱藏層縮小為 {cfgs['E1']['hidden'][0]} 個神經元，參數量為 {rows['E1']['parameters']:,}；相較 E0，{contrast(rows['E1'], base)}。E2 增加到 {cfgs['E2']['hidden'][0]} 個神經元，參數量為 {rows['E2']['parameters']:,}；相較 E0，{contrast(rows['E2'], base)}。增加容量可以表達更複雜的關係，但也增加訓練成本與過擬合風險，不能只由參數量推定效果。")
    para(doc, f"E3 在原有的 128 個神經元後加入 64 個神經元的隱藏層，Dropout 位置與比例維持不變。相較 E0，{contrast(rows['E3'], base)}。本次深度比較同時增加了參數量，因此結果反映的是這個具體架構改動，不能完全分離深度與容量的影響。")
    heading(doc, "激活函數比較", 2)
    para(doc, f"ReLU 基準的驗證 Loss 為 {loss(base['validation_loss'])}。改用 tanh 的 E4 為 {loss(rows['E4']['validation_loss'])}、Accuracy {pct(rows['E4']['validation_accuracy'])}；改用 ELU 的 E5 為 {loss(rows['E5']['validation_loss'])}、Accuracy {pct(rows['E5']['validation_accuracy'])}。ReLU 在正值區間保留梯度；tanh 的輸出介於 −1 與 1，飽和區梯度較小；ELU 的負值區較平滑。這些機制可協助解釋收斂差異，但目前數據不足以直接判定單一機制就是結果差異的原因。")
    best_activation = min(("E0", "E4", "E5"), key=lambda eid: rows[eid]["validation_loss"])
    para(doc, f"在本次固定條件下，三種激活函數中，以 {cfgs[best_activation]['activation']}（{best_activation}）的驗證 Loss 最低。所謂較好是指本次選擇指標；更換學習率、網路寬度或資料集後，排名可能不同。")
    heading(doc, "學習率與批次大小", 2)
    para(doc, f"E6 將 Adam 學習率由 {cfgs['E0']['learning_rate']:g} 改為 {cfgs['E6']['learning_rate']:g}，{contrast(rows['E6'], base)}。較小的學習率使更新幅度較小，也可能需要更多 epochs。E7 將 batch size 由 {cfgs['E0']['batch_size']} 改為 {cfgs['E7']['batch_size']}，{contrast(rows['E7'], base)}。較小批次的梯度估計較有波動，且在同樣資料與 epoch 數下會進行更多次權重更新。")
    heading(doc, "Dropout 與最佳化器", 2)
    para(doc, f"E8 將 Dropout 從 {cfgs['E0']['dropout']:.0%} 提高到 {cfgs['E8']['dropout']:.0%}，{contrast(rows['E8'], base)}。更強的正則化可能降低對訓練樣本的依賴，也可能壓低模型有效容量，需搭配曲線判讀。E9 改用 SGD，{contrast(rows['E9'], base)}。Adam 會依梯度統計調整更新尺度；本次 SGD 結果只適用於指定學習率與 15 epochs，不代表充分調參後的 SGD 上限。")

    new_page(doc, "五 訓練曲線與訓練次數")
    figure(doc, figures / "learning_curves.png", "圖 2 基準模型與最終模型的訓練及驗證曲線", max_height=4.2)
    idx = int(selected["best_epoch"]) - 1
    h = selected["history"]
    para(doc, f"E0 在第 {base['best_epoch']} 個 epoch 取得最低驗證 Loss，{sid} 則在第 {selected['best_epoch']} 個 epoch 取得最低值。{sid} 在選中 epoch 的訓練 Accuracy 為 {pct(h['accuracy'][idx])}、驗證 Accuracy 為 {pct(h['val_accuracy'][idx])}。兩者的差距可提示泛化情形，但訓練指標是在啟用 Dropout 的情況下累計，與推論模式的驗證指標並非完全相同條件。")
    heading(doc, "固定模型的 epoch 比較", 2)
    epoch_rows = data["epoch_comparison"]
    epoch_source = data.get("epoch_comparison_source_id", "E0")
    if epoch_source not in rows:
        raise ValueError("Unknown epoch comparison source")
    table(doc, ["模型", "Epoch", "驗證 Loss", "驗證 Accuracy"], [
        [epoch_source, row["epoch"], loss(row["validation_loss"]), pct(row["validation_accuracy"])]
        for row in epoch_rows
    ], [3.5, 3.5, 5.0, 5.0], 10)
    para(doc, "上表從同一次訓練歷程擷取指定 epoch，觀察增加訓練輪數的影響，並非重新訓練三個獨立模型。Epoch 指完整看過訓練資料一次；每個 epoch 內再依 batch size 分批更新權重。訓練 Loss 下降不保證驗證 Loss 持續下降，因此以驗證檢查點選擇權重，比直接採最後一輪更符合本作業的泛化目標。")
    last_delta = h["val_loss"][-1] - selected["validation_loss"]
    para(doc, f"{sid} 最後一個 epoch 的驗證 Loss 為 {loss(h['val_loss'][-1])}，相較最佳 epoch 增加 {last_delta:.4f}。此差距量化了直接採最後一輪可能帶來的影響；是否存在持續過擬合，仍應檢視整段曲線，而非只看兩個點。")
    para(doc, f"最終模型架構：{architecture(scfg)}。共有 {selected['parameters']:,} 個可訓練參數；使用 {scfg['optimizer']}、學習率 {scfg['learning_rate']:g}、batch size {scfg['batch_size']}。", size=10)

    new_page(doc, "六 最終測試與混淆矩陣")
    table(doc, ["模型", "測試 Loss", "測試 Accuracy", "正確張數"], [
        ["基準 E0", loss(baseline["loss"]), pct(baseline["accuracy"]), f"{round(baseline['accuracy'] * 10000):,} / 10,000"],
        [f"最終 {sid}", loss(final["loss"]), pct(final["accuracy"]), f"{final['correct']:,} / {final['total']:,}"],
    ], [4.1, 3.6, 4.2, 5.1], 10)
    para(doc, f"最終模型誤判 {final['total'] - final['correct']} 張，錯誤率為 {pct(1 - final['accuracy'])}。混淆矩陣以真實類別為列、預測類別為欄；對角線為正確分類，非對角線顯示誤判方向。", size=10)
    figure(doc, figures / "confusion_matrix.png", "圖 3 最終模型在 10,000 張測試影像的混淆矩陣", max_height=4.7, max_width=5.3)
    para(doc, "混淆矩陣保留各數字的實際樣本數，因此可以直接追查某一類別被誤判到哪些數字。比較不同類別時，也應考慮該類別原有的測試張數；下一頁的 Recall 將正確數除以該類別樣本總數，補充此處的原始計數。", size=10)

    new_page(doc, "七 各類別表現與結果限制")
    para(doc, "整體 Accuracy 反映所有影像的平均分類結果，但可能掩蓋較難辨識的數字。下表分別列出十類指標，並保留各類測試張數，方便追查模型表現的差異。")
    table(doc, ["數字", "Precision", "Recall", "F1", "測試張數"], [
        [r["digit"], f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{r['support']:,}"]
        for r in sorted(final["per_class"], key=lambda r: r["digit"])
    ], [2.0, 4.0, 4.0, 4.0, 3.0], 9.5)
    low = min(final["per_class"], key=lambda r: r["recall"])
    para(doc, f"Precision 表示預測為該數字的影像中有多少正確；Recall 表示該數字的真實影像有多少被找出；F1 綜合兩者。本次 Recall 最低的類別為數字 {low['digit']}（{pct(low['recall'])}），可作為後續錯誤檢視的重點。", size=9.5)
    heading(doc, "主要誤判方向", 2)
    table(doc, ["真實數字", "預測數字", "誤判張數"], [
        [r["true"], r["pred"], r["count"]] for r in final["top_confusions"][:5]
    ], [5.5, 5.5, 6.0], 10)
    para(doc, "上述方向由混淆矩陣的非對角線計數排序。兩個數字間的混淆未必對稱，例如 A 被判為 B 的張數，不必等於 B 被判為 A。這些結果可引導後續逐張檢視，仍不足以單憑計數斷定筆畫特徵或資料品質就是原因。", size=10)
    heading(doc, "實驗限制", 2)
    para(doc, "本次只使用一個固定種子及一次資料切分，尚未估計初始化與抽樣造成的變異。十組設定使用同一驗證集選擇模型，也可能逐漸適應該驗證集。後續可固定實驗規則，重複多個種子，報告平均值與標準差，並保留獨立測試集直到最後。", size=10)

    new_page(doc, "八 錯誤案例與改善方向")
    figure(doc, figures / "errors.png", "圖 4 最終模型誤判範例 顯示真實標籤與預測標籤", max_height=2.7)
    top = final["top_confusions"][:3]
    confusion_text = "；".join(f"真實 {r['true']} 被判為 {r['pred']} 共 {r['count']} 張" for r in top)
    para(doc, f"本次較常見的誤判方向為：{confusion_text}。這些計數指出應優先檢視的類別組合。圖 4 是部分錯誤樣本，不能代表所有誤判；字形相似、筆畫缺口或位置偏移等可能原因，仍需逐張檢視後確認。", size=10)
    heading(doc, "可行改善", 2)
    para(doc, "降低 Loss 可嘗試在驗證集上調整學習率排程、訓練輪數與正則化，避免對錯誤答案給出過高信心。提高 Accuracy 可嘗試保留二維影像結構的卷積神經網路，或只對訓練集進行小角度旋轉與平移增強。這些是下一步假設，尚未由本次實驗驗證；若繼續開發，應使用新的獨立評估資料確認成效。", size=10)
    heading(doc, "結論與重現方式", 2)
    para(doc, f"本次完成資料前處理、十組控制實驗、驗證選模與最終測試。選中的 {sid} 在測試集得到 Loss {loss(final['loss'])} 與 Accuracy {pct(final['accuracy'])}。實驗顯示，在相同資料與 epoch 上限下，應以實測驗證結果選擇設定，不能假設層數、神經元或訓練輪數越多就越好。", size=10)
    para(doc, "重現時於 Google Colab 開啟 AD_HW1.ipynb，依序執行全部儲存格。Notebook 會輸出各組歷程、選模結果、最終測試與圖表。報告以 results/summary.json 的實測結果產生；seed、套件版本、資料切分與原始資料雜湊均保留於結果檔，便於查核。", size=9.5)
    heading(doc, "參考資料", 2)
    refs = [
        "[1] 課程投影片 2026_AD_Homework，HW1，第 2 至 6 頁。",
        "[2] TensorFlow MNIST load_data 文件。https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data",
        "[3] TensorFlow SparseCategoricalCrossentropy 文件。https://www.tensorflow.org/api_docs/python/tf/keras/losses/SparseCategoricalCrossentropy",
    ]
    for ref in refs:
        para(doc, ref, size=8.5, after=3)
    # Direct run formatting prevents linked/theme character styles from making
    # headings blue in Word-compatible renderers.
    for paragraph in doc.paragraphs:
        if paragraph.style.name in ("Title", "Subtitle", "Heading 1", "Heading 2"):
            for run in paragraph.runs:
                font(run, color="000000")
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    print(f"Saved {output}")
    print("DOCX authoring complete. Render and inspect every page before delivery.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "summary.json")
    parser.add_argument("--figures", type=Path, default=ROOT / "results" / "figures")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "AD_HW1_Report.docx")
    parser.add_argument("--name", default="")
    parser.add_argument("--student-id", default="")
    parser.add_argument("--class", dest="class_name", default="")
    parser.add_argument("--validate-only", action="store_true", help="Validate measured inputs without authoring a document")
    args = parser.parse_args()
    data, configs, rows = read_data(args.results, args.figures)
    if args.validate_only:
        print("Validated ten measured experiments, selected checkpoint, test counts and all four figures.")
        return
    build(data, configs, rows, args.figures, args.output, args)


if __name__ == "__main__":
    main()
