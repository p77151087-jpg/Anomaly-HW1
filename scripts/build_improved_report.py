"""Build the improved HW1 report from real MLP and CNN experiment results.

Run the artifact-operation marker before document creation. The output must be
rendered and visually inspected by the caller. This script never trains a model
or fills in missing measurements.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image

from build_report import (
    ROOT, architecture, contrast, delta_text, display, figure, finite, font,
    heading, loss, new_page, para, pct, setup_document, table,
)


def read_results(path, figures):
    d = json.loads(path.read_text(encoding="utf-8"))
    for key in ("previous", "environment", "seed", "split", "configs", "experiments",
                "selected_id", "selection_rule", "final_test", "improvement"):
        if key not in d:
            raise ValueError(f"Missing measured result field: {key}")
    expected_split = {"train": 55000, "validation": 5000, "test": 10000}
    if d["split"] != expected_split or d["seed"] != 42:
        raise ValueError("The report requires the stated split and seed 42")
    previous = d["previous"]
    if not isinstance(previous, dict) or previous["split"] != expected_split:
        raise ValueError("previous must contain the complete original result object")
    old_cfg = {x["id"]: x for x in previous["configs"]}
    old_rows = {x["id"]: x for x in previous["experiments"]}
    if set(old_cfg) != {f"E{i}" for i in range(10)} or set(old_rows) != set(old_cfg):
        raise ValueError("Missing original MLP comparison experiments E0 to E9")
    cfg = {x["id"]: x for x in d["configs"]}
    rows = {x["id"]: x for x in d["experiments"]}
    if set(cfg) != {"C0", "C1"} or set(rows) != set(cfg):
        raise ValueError("This report requires both completed CNN candidates C0 and C1")
    for eid, row in rows.items():
        for key in ("parameters", "best_epoch", "epochs_ran", "validation_loss",
                    "validation_accuracy", "elapsed_seconds"):
            finite(row[key], f"{eid}.{key}")
        epoch = int(row["best_epoch"])
        if not 1 <= epoch <= row["epochs_ran"] <= cfg[eid]["max_epochs"]:
            raise ValueError(f"Invalid epoch information for {eid}")
        for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
            values = row["history"][key]
            if len(values) != row["epochs_ran"]:
                raise ValueError(f"Incomplete history for {eid}.{key}")
            for value in values:
                finite(value, f"{eid}.{key}")
        best_loss = min(row["history"]["val_loss"])
        if not math.isclose(best_loss, row["validation_loss"], abs_tol=1e-7, rel_tol=1e-5):
            raise ValueError(f"Best checkpoint mismatch for {eid}")
        if not math.isclose(row["history"]["val_loss"][epoch - 1], best_loss, abs_tol=1e-7, rel_tol=1e-5):
            raise ValueError(f"Best epoch mismatch for {eid}")
    ranked = sorted(rows, key=lambda key: (rows[key]["validation_loss"], -rows[key]["validation_accuracy"]))
    if d["selected_id"] != ranked[0]:
        raise ValueError("Selection must use lowest validation loss, then highest accuracy")
    f = d["final_test"]
    finite(f["loss"], "final_test.loss")
    finite(f["accuracy"], "final_test.accuracy")
    cm = f["confusion_matrix"]
    if len(cm) != 10 or any(len(row) != 10 for row in cm):
        raise ValueError("Expected a 10 by 10 confusion matrix")
    if f["total"] != 10000 or sum(map(sum, cm)) != f["total"]:
        raise ValueError("Test count mismatch")
    if sum(cm[i][i] for i in range(10)) != f["correct"]:
        raise ValueError("Correct count mismatch")
    if abs(f["correct"] / f["total"] - f["accuracy"]) > 1e-5:
        raise ValueError("Final accuracy disagrees with prediction counts")
    if {x["digit"] for x in f["per_class"]} != set(range(10)):
        raise ValueError("Missing per-class metrics")
    old_final = previous["final_test"]
    derived = {
        "accuracy_percentage_points": (f["accuracy"] - old_final["accuracy"]) * 100,
        "loss_absolute_reduction": old_final["loss"] - f["loss"],
        "loss_relative_reduction": (old_final["loss"] - f["loss"]) / old_final["loss"],
    }
    for key, value in derived.items():
        if not math.isclose(value, d["improvement"][key], abs_tol=1e-5, rel_tol=1e-5):
            raise ValueError(f"Recorded improvement disagrees with measured results: {key}")
    for filename in ("learning_curves.png", "confusion_matrix.png", "errors.png"):
        with Image.open(figures / filename) as picture:
            picture.verify()
    return d, cfg, rows, old_cfg, old_rows


def steps_per_epoch(train_count, batch_size):
    """Count optimizer updates when the final partial batch is retained."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    return math.ceil(train_count / batch_size)


def read_diagnostics(path, data, rows):
    diagnostics = json.loads(path.read_text(encoding="utf-8"))
    for key in ("model", "checkpoint_epoch", "mode", "sets",
                "accuracy_gap_percentage_points", "loss_gap"):
        if key not in diagnostics:
            raise ValueError(f"Missing overfitting diagnostic field: {key}")
    sid = data["selected_id"]
    if diagnostics["model"] != sid:
        raise ValueError("Overfitting diagnostics must evaluate the selected model")
    if diagnostics["checkpoint_epoch"] != rows[sid]["best_epoch"]:
        raise ValueError("Overfitting diagnostics must use the selected checkpoint")
    if diagnostics["mode"] != "fixed checkpoint, inference mode (Dropout disabled)":
        raise ValueError("Diagnostics must use one fixed checkpoint with Dropout disabled")
    if set(diagnostics["sets"]) != {"train", "validation"}:
        raise ValueError("Diagnostics must include train and validation inference metrics")
    for name in ("train", "validation"):
        metrics = diagnostics["sets"][name]
        for key in ("accuracy", "loss", "correct", "total"):
            finite(metrics[key], f"diagnostics.{name}.{key}")
        if metrics["total"] != data["split"][name]:
            raise ValueError(f"Diagnostic {name} count disagrees with the dataset split")
        if not isinstance(metrics["correct"], int) or not 0 <= metrics["correct"] <= metrics["total"]:
            raise ValueError(f"Invalid diagnostic correct count for {name}")
        if metrics["loss"] < 0 or not 0 <= metrics["accuracy"] <= 1:
            raise ValueError(f"Invalid diagnostic metric range for {name}")
        if not math.isclose(metrics["correct"] / metrics["total"], metrics["accuracy"], abs_tol=1e-6):
            raise ValueError(f"Diagnostic accuracy disagrees with counts for {name}")
    train = diagnostics["sets"]["train"]
    val = diagnostics["sets"]["validation"]
    expected = {
        "accuracy_gap_percentage_points": (train["accuracy"] - val["accuracy"]) * 100,
        "loss_gap": val["loss"] - train["loss"],
    }
    for key, value in expected.items():
        finite(diagnostics[key], f"diagnostics.{key}")
        if not math.isclose(diagnostics[key], value, abs_tol=1e-6):
            raise ValueError(f"Diagnostic gap mismatch: {key}")
    if not math.isclose(val["accuracy"], rows[sid]["validation_accuracy"], abs_tol=1e-6):
        raise ValueError("Diagnostic validation accuracy does not match the selected checkpoint")
    # Inference batching and floating-point accumulation may slightly alter loss.
    if not math.isclose(val["loss"], rows[sid]["validation_loss"], abs_tol=1e-5):
        raise ValueError("Diagnostic validation loss does not match the selected checkpoint")
    return diagnostics


def setting_change(eid, c):
    if eid == "E0":
        return "128 ReLU／Dropout 20%\nAdam 0.001／batch 128"
    if eid in ("E1", "E2", "E3"):
        return "隱藏層 " + " / ".join(str(x) for x in c["hidden"])
    if eid in ("E4", "E5"):
        return "激活函數 " + c["activation"]
    if eid == "E6":
        return f"學習率 {c['learning_rate']:g}"
    if eid == "E7":
        return f"Batch size {c['batch_size']}"
    if eid == "E8":
        return f"Dropout {c['dropout']:.0%}"
    return f"最佳化器 {c['optimizer']}\n學習率 {c['learning_rate']:g}"


def cnn_architecture(c):
    common = "28 × 28 × 1 → Conv 32 → Pool → Conv 64 → Pool → Flatten"
    if c["dense_units"]:
        common += f" → Dense {c['dense_units']}"
    return common + f" → Dropout {c['dropout']:.0%} → Dense 10"


def checkpoint_curve_description(key, row):
    """Describe the observed post-checkpoint shape without asserting no overfit."""
    best_epoch = int(row["best_epoch"])
    final_epoch = int(row["epochs_ran"])
    tail = row["history"]["val_loss"][best_epoch - 1:]
    changes = [later - earlier for earlier, later in zip(tail, tail[1:])]
    if not changes:
        interpretation = "最佳值出現在最後一輪，沒有最佳檢查點之後的輪次可用來觀察持續惡化"
    elif len(changes) == 1:
        interpretation = "最佳檢查點後僅剩一輪，無法據此判斷是否有持續惡化的趨勢"
    elif all(change > 0 for change in changes):
        interpretation = "最佳檢查點之後的驗證 Loss 連續上升，提示後段驗證表現惡化"
    elif any(change > 0 for change in changes) and any(change < 0 for change in changes):
        interpretation = "最佳檢查點之後的驗證 Loss 有升有降，未呈現連續上升；仍需結合整段曲線判讀"
    else:
        interpretation = "最佳檢查點之後未出現連續的 Loss 上升，這僅描述目前可觀察的輪次"
    return (
        f"{key} 的最低驗證 Loss 出現在第 {best_epoch} 輪，最後第 {final_epoch} 輪為 {tail[-1]:.6f}。"
        + interpretation + "。即使沒有明顯持續惡化，也不等於零過擬合，仍應參考固定權重的訓練與驗證差距。"
    )


def build(d, cfg, rows, old_cfg, old_rows, diagnostics, figures, output, args):
    doc = setup_document()
    doc.core_properties.title = "MNIST 手寫數字辨識與卷積網路改善實驗"
    previous = d["previous"]
    sid = d["selected_id"]
    selected = rows[sid]
    final = d["final_test"]
    old_sid = previous["selected_id"]
    old_final = previous["final_test"]
    baseline = previous["baseline_test"]
    improvement = d["improvement"]
    train_count = d["split"]["train"]
    doc.add_paragraph("MNIST 手寫數字辨識\n與卷積網路改善實驗", "Title")
    doc.add_paragraph("2026 AD Homework HW1 實驗報告", "Subtitle")
    para(doc, f"姓名：{args.name or '________________'}　學號：{args.student_id or '________________'}")
    if args.class_name:
        para(doc, f"班級：{args.class_name}", after=10)
    heading(doc, "一 目標與主要結果")
    para(doc, "本作業建立手寫數字 0 至 9 的分類模型。第一階段以十組全連接神經網路（MLP）比較層數、神經元、函數與訓練參數；第二階段加入兩組卷積神經網路（CNN），以提高 Accuracy 並降低交叉熵 Loss。兩階段使用相同的資料切分，依各階段的驗證結果選模，再記錄測試表現。")
    table(doc, ["模型階段", "測試 Loss", "測試 Accuracy"], [
        ["初始基準 E0", loss(baseline["loss"]), pct(baseline["accuracy"])],
        [f"第一階段 MLP {old_sid}", loss(old_final["loss"]), pct(old_final["accuracy"])],
        [f"第二階段 CNN {sid}", loss(final["loss"]), pct(final["accuracy"])],
    ], [7, 5, 5], 10)
    para(doc, f"CNN {sid} 相較第一階段的 {old_sid}，測試 Accuracy {delta_text((final['accuracy'] - old_final['accuracy']) * 100, ' 個百分點', 2)}，測試 Loss {delta_text(final['loss'] - old_final['loss'])}。最終在 10,000 張影像中辨識正確 {final['correct']:,} 張。這些是本次同一 benchmark 的實測差異，並非多次訓練的平均結果。")
    heading(doc, "資料與前處理", 2)
    table(doc, ["用途", "影像數", "角色"], [
        ["訓練", "55,000", "更新權重"], ["驗證", "5,000", "選設定與 epoch"],
        ["測試", "10,000", "選模後評估"],
    ], [3, 3, 11], 10)
    para(doc, "MNIST 原始影像大小為 28 × 28。像素轉為 float32 並除以 255，縮放至 0 至 1。原始 60,000 張開發資料以 seed 42 分層切分為 55,000 張訓練與 5,000 張驗證。MLP 將影像攤平為 784 維；CNN 保留 28 × 28 × 1 的空間結構。測試資料不加入訓練或驗證。[1][2]")
    para(doc, "第二階段開始前，第一階段的測試結果已經看過，因此本次仍是對同一 benchmark 的延伸比較。第二階段的 C0、C1 只用驗證集決定勝出模型，選定後才評估該 CNN；這無法取代對全新未見資料的外部驗證。", size=10)

    new_page(doc, "二 第一階段的十組控制實驗")
    para(doc, "以 E0 為基準，每次主要改動一項設定。所有 MLP 均訓練 15 epochs，使用相同切分與 seed 42；Dropout 只置於第一個隱藏層之後。各列為驗證 Loss 最低 epoch 的指標，而不是分別挑選最低 Loss 與最高 Accuracy。")
    para(doc, architecture(old_cfg["E0"]), bold=True, size=10)
    table(doc, ["編號", "相對基準的設定", "參數量", "最佳輪數", "驗證 Loss", "驗證 Acc"], [
        [eid, setting_change(eid, old_cfg[eid]), f"{old_rows[eid]['parameters']:,}", old_rows[eid]["best_epoch"],
         loss(old_rows[eid]["validation_loss"]), pct(old_rows[eid]["validation_accuracy"])]
        for eid in [f"E{i}" for i in range(10)]
    ], [1.1, 5.2, 2.8, 2.0, 3.0, 2.9], 9.5)
    para(doc, f"第一階段以最低驗證 Loss 選出 {old_sid}（{loss(old_rows[old_sid]['validation_loss'])}），選模後測試 Accuracy 為 {pct(old_final['accuracy'])}、Loss 為 {loss(old_final['loss'])}。這十組比較保留為作業中參數、函數與架構影響的依據。")
    heading(doc, "函數與計算條件", 2)
    para(doc, "隱藏層比較 ReLU、tanh 與 ELU；最佳化器比較 Adam 與指定設定的 SGD。所有輸出層皆為十類 softmax，搭配 SparseCategoricalCrossentropy(from_logits=False)，標籤為整數 0 至 9。這使損失函數接收的資料與機率輸出一致。[3]")
    batches = sorted({(c["batch_size"], c["epochs"]) for c in old_cfg.values()}, reverse=True)
    step_descriptions = "；".join(
        f"batch {batch} 每輪 {steps_per_epoch(train_count, batch):,} steps，{epochs} epochs 共 {steps_per_epoch(train_count, batch) * epochs:,} steps"
        for batch, epochs in batches
    )
    para(doc, "training_steps 指一次 batch 完成梯度計算與權重更新算一步。每個 epoch 的步數為 ceil(訓練張數 ÷ batch size)，最後不足一批仍更新一次。本作業 " + step_descriptions + "。固定 epoch 不等於固定更新次數或運算成本。", size=10)
    para(doc, "SGD 僅比較表列學習率與 15 epochs；單次結果不能代表其他學習率、動量或更長訓練下的表現。", size=10)

    new_page(doc, "三 第一階段的比較與解釋")
    base = old_rows["E0"]
    heading(doc, "神經元與層數", 2)
    para(doc, f"E1 將隱藏層縮小為 {old_cfg['E1']['hidden'][0]} 個神經元，相較 E0，{contrast(old_rows['E1'], base)}。E2 增加到 {old_cfg['E2']['hidden'][0]} 個神經元，{contrast(old_rows['E2'], base)}。增加容量有助於表達更複雜的關係，但也增加參數量與過擬合風險，應以驗證結果判斷是否值得。")
    para(doc, f"E3 加入第二個 64 神經元隱藏層，{contrast(old_rows['E3'], base)}。此改動同時增加深度與參數量，因此不能把差異完全歸因於層數本身。")
    heading(doc, "激活函數與最佳化器", 2)
    best_act = min(("E0", "E4", "E5"), key=lambda key: old_rows[key]["validation_loss"])
    para(doc, f"ReLU、tanh、ELU 的驗證 Loss 分別為 {loss(base['validation_loss'])}、{loss(old_rows['E4']['validation_loss'])}、{loss(old_rows['E5']['validation_loss'])}。本次以 {old_cfg[best_act]['activation']}（{best_act}）最低。ReLU 在正值區保留梯度，tanh 的飽和區梯度較小，ELU 的負值區較平滑；這些機制可幫助理解收斂，仍不能僅由單次排名判定差異原因。")
    para(doc, f"E9 改用 SGD，{contrast(old_rows['E9'], base)}。Adam 會依梯度統計調整更新尺度；本次結果支持選擇當下表現較好的設定，不足以宣稱某一最佳化器在所有情境都較好。")
    heading(doc, "學習率 批次大小與 Dropout", 2)
    para(doc, f"E6 的學習率為 {old_cfg['E6']['learning_rate']:g}，{contrast(old_rows['E6'], base)}。較小學習率使單次更新較小，也可能需要較多 epochs。E7 的 batch size 為 {old_cfg['E7']['batch_size']}，{contrast(old_rows['E7'], base)}；批次變小時，梯度估計波動與每輪更新次數都會改變。")
    para(doc, f"E8 將 Dropout 提高為 {old_cfg['E8']['dropout']:.0%}，{contrast(old_rows['E8'], base)}。更強的正則化可能減少對訓練樣本的依賴，也可能限制有效容量；數值未必隨 Dropout 比例單調改善。")
    heading(doc, "訓練輪數比較", 2)
    table(doc, ["E0 的 epoch", "Training steps", "驗證 Loss", "驗證 Accuracy"], [
        [x["epoch"], f"{x['epoch'] * steps_per_epoch(train_count, old_cfg['E0']['batch_size']):,}",
         loss(x["validation_loss"]), pct(x["validation_accuracy"])]
        for x in previous["epoch_comparison"]
    ], [3.5, 4.5, 4.5, 4.5], 10)
    para(doc, "上表擷取同一次 E0 訓練歷程，並非三個獨立訓練。增加訓練輪數不保證驗證 Loss 持續下降，故兩階段皆保留最低驗證 Loss 的模型權重。", size=10)

    new_page(doc, "四 第二階段的卷積網路設計")
    para(doc, "為保留相鄰像素關係，第二階段改用兩層卷積與最大池化。卷積以共享權重辨識局部筆畫，池化縮小特徵圖；最後以 softmax 輸出十類機率。設計參考 Keras 的 MNIST 卷積網路範例，實際數值均由本作業重新訓練取得。[4]")
    table(doc, ["層或操作", "輸出形狀", "設定"], [
        ["輸入", "28 × 28 × 1", "像素除以 255"],
        ["卷積 1", "26 × 26 × 32", "3 × 3 valid，ReLU"],
        ["最大池化 1", "13 × 13 × 32", "2 × 2"],
        ["卷積 2", "11 × 11 × 64", "3 × 3 valid，ReLU"],
        ["最大池化 2", "5 × 5 × 64", "2 × 2"],
        ["Flatten", "1,600", "特徵圖攤平"],
        ["C1 額外隱藏層", "128", "Dense，ReLU；C0 無此層"],
        ["Dropout", "與前一層相同", "C0 50%；C1 40%"],
        ["輸出層", "10", "Dense，softmax"],
    ], [5, 5, 7], 10)
    para(doc, f"C0 有兩個卷積層與一個分類 Dense 層，共 {rows['C0']['parameters']:,} 個可訓練參數。C1 另加一個 Dense 128 隱藏層，共 {rows['C1']['parameters']:,} 個參數。C1 同時改變隱藏層與 Dropout，因此這是兩個完整候選設計的比較，不能獨立估計兩項改動各自的效果。", size=10)
    heading(doc, "訓練與驗證選擇", 2)
    cnn_budgets = "；".join(
        f"{key} 的 batch size {cfg[key]['batch_size']}，每輪 {steps_per_epoch(train_count, cfg[key]['batch_size']):,} steps，最多 {cfg[key]['max_epochs']} epochs，即 {cfg[key]['max_epochs'] * steps_per_epoch(train_count, cfg[key]['batch_size']):,} steps"
        for key in ("C0", "C1")
    )
    para(doc, "兩組使用 Adam，初始學習率 0.001，未加入資料增強。" + cnn_budgets + "。驗證 Loss 停滯時，以 ReduceLROnPlateau 將學習率乘以 0.5，patience 為 2、最低學習率為 0.00001；EarlyStopping 的 patience 為 5，min_delta 為 0.0001。[5][6]")
    para(doc, "ModelCheckpoint 依實際最低驗證 Loss 保存權重，最終載入該檢查點。C0 與 C1 依最低驗證 Loss 選擇，完全相同時再比較驗證 Accuracy；測試集不決定候選或 epoch。CNN 的層結構、輪數上限與回呼機制均不同於 MLP，兩階段進步不能全歸因於卷積架構。[7]", size=10)
    env = d["environment"]
    execution_location = display(env.get("execution_location", env["platform"]))
    para(doc, f"實際執行位置：{execution_location}；平台：{display(env['platform'])}；裝置：{display(env['device'])}。Python {display(env['python'])}、TensorFlow {display(env['tensorflow'])}、Keras {display(env['keras'])}。執行時間：{display(env['executed_at'])}。本次數值來自上述紀錄的環境。", size=9)

    new_page(doc, "五 CNN 驗證結果與學習曲線")
    table(doc, ["模型", "實跑 epochs", "最佳 epoch", "驗證 Loss", "驗證 Acc", "最佳 steps"], [
        [key + (" *" if key == sid else ""), rows[key]["epochs_ran"], rows[key]["best_epoch"],
         loss(rows[key]["validation_loss"]), pct(rows[key]["validation_accuracy"]),
         f"{rows[key]['best_epoch'] * steps_per_epoch(train_count, cfg[key]['batch_size']):,}"]
        for key in ("C0", "C1")
    ], [1.5, 3.0, 2.7, 3.2, 3.8, 2.8], 9.5)
    para(doc, f"* 為本輪選中的 {sid}；最低驗證 Loss 為 {loss(selected['validation_loss'])}，對應 Accuracy {pct(selected['validation_accuracy'])}。兩項指標都來自第 {selected['best_epoch']} 個 epoch 的同一檢查點，沒有各自挑選最有利的數字。", size=10)
    para(doc, "最佳 steps 為取得該檢查點前已完成的權重更新數；實際訓練步數為 " + "；".join(
        f"{key} {rows[key]['epochs_ran'] * steps_per_epoch(train_count, cfg[key]['batch_size']):,} steps"
        for key in ("C0", "C1")
    ) + "。若載入較早的最佳權重，並不表示後續計算未曾執行。", size=9.5)
    figure(doc, figures / "learning_curves.png", "圖 1 CNN 候選的訓練與驗證曲線", max_height=4.2)
    h = selected["history"]
    index = int(selected["best_epoch"]) - 1
    para(doc, f"{sid} 在選中 epoch 的訓練 Accuracy 為 {pct(h['accuracy'][index])}，驗證 Accuracy 為 {pct(h['val_accuracy'][index])}。Dropout 僅在訓練時作用，因此訓練與驗證數值並非完全相同條件，驗證 Accuracy 高於訓練 Accuracy 時也不能立即視為程式錯誤。")
    checkpoint_choice = (
        "本次最佳檢查點恰為最後一輪，因此選中的權重也來自最後一輪。"
        if selected["best_epoch"] == selected["epochs_ran"]
        else f"本次載入較早的第 {selected['best_epoch']} 輪最佳權重，未採用最後一輪。"
    )
    para(doc, f"選中模型最後一輪的驗證 Loss 為 {loss(h['val_loss'][-1])}，最佳值為 {loss(selected['validation_loss'])}。" + checkpoint_choice + "Loss 會考慮正確類別的機率，而 Accuracy 只計算最大機率類別是否正確，因此兩條指標不一定同步改善。")

    new_page(doc, "六 過擬合診斷")
    heading(doc, "固定權重與相同推論條件", 2)
    diag_train = diagnostics["sets"]["train"]
    diag_val = diagnostics["sets"]["validation"]
    para(doc, f"為比較可對照的訓練與驗證表現，本次固定 {diagnostics['model']} 第 {diagnostics['checkpoint_epoch']} 個 epoch 的最佳權重，關閉 Dropout，以推論模式重新評估全部訓練及驗證影像。兩個集合都不再更新權重，結果如下。")
    table(doc, ["資料集", "影像數", "Loss", "Accuracy"], [
        ["訓練", f"{diag_train['total']:,}", f"{diag_train['loss']:.8f}", pct(diag_train["accuracy"])],
        ["驗證", f"{diag_val['total']:,}", f"{diag_val['loss']:.8f}", pct(diag_val["accuracy"])],
    ], [4, 4, 5, 4], 10)
    gap_interpretation = (
        "兩項指標都顯示對訓練資料的擬合較好"
        if diagnostics["accuracy_gap_percentage_points"] > 0 and diagnostics["loss_gap"] > 0
        else "兩項指標需分別解讀，不能僅以其中一項判斷泛化情形"
    )
    para(doc, f"固定檢查點的訓練 Accuracy 相較驗證{delta_text(diagnostics['accuracy_gap_percentage_points'], ' 個百分點', 2)}；驗證 Loss 相較訓練{delta_text(diagnostics['loss_gap'], decimals=6)}。" + gap_interpretation + "；差距大小本身不能證明完全沒有過擬合，也不能單獨判定其嚴重程度。")
    para(doc, "上述重新評估與 fit 的逐輪訓練指標不同。fit 的訓練指標是在 Dropout 啟用、模型權重持續更新的過程中累計；本表則以一組固定權重、關閉 Dropout 評估整個集合。因此不能直接拿 fit 的訓練 Accuracy 與本表混用，也不能因曲線上驗證表現較好就認為沒有過擬合。", size=10)
    heading(doc, "後段曲線與檢查點選擇", 2)
    curve_rows = []
    for key in ("C0", "C1"):
        row = rows[key]
        for epoch in dict.fromkeys((int(row["best_epoch"]), int(row["epochs_ran"]))):
            curve_rows.append([key, epoch, f"{row['history']['loss'][epoch - 1]:.6f}", f"{row['history']['val_loss'][epoch - 1]:.6f}"])
    table(doc, ["模型", "Epoch", "fit 訓練 Loss", "驗證 Loss"], curve_rows, [3, 3, 5.5, 5.5], 10)
    c0 = rows["C0"]
    c1 = rows["C1"]
    c1_first = int(c1["best_epoch"]) - 1
    c1_rise = (c1["history"]["val_loss"][-1] - c1["validation_loss"]) / c1["validation_loss"]
    para(doc, checkpoint_curve_description("C0", c0), size=10)
    c1_train_change = c1["history"]["loss"][-1] - c1["history"]["loss"][c1_first]
    c1_val_change = c1["history"]["val_loss"][-1] - c1["validation_loss"]
    c1_interpretation = (
        "訓練 Loss 下降而驗證 Loss 上升，是後段過擬合的跡象；因此 C1 的最後一輪並非其最佳權重。"
        if c1_train_change < 0 and c1_val_change > 1e-7
        else "本次這兩個時間點未呈現訓練 Loss 下降而驗證 Loss 上升的反向變化，不能用這一比較宣稱有明確的後段過擬合。"
    )
    para(doc, f"C1 從第 {c1['best_epoch']} 輪到第 {c1['epochs_ran']} 輪，訓練 Loss 由 {c1['history']['loss'][c1_first]:.6f} 變為 {c1['history']['loss'][-1]:.6f}，驗證 Loss 由 {c1['validation_loss']:.6f} 變為 {c1['history']['val_loss'][-1]:.6f}，相對變化 {c1_rise:+.2%}。" + c1_interpretation + f" 比較兩組候選的最佳驗證指標後，本輪選用 {sid}。", size=10)
    para(doc, "這份診斷使用訓練與驗證資料，未依測試集調參。後續可用多個種子、正則化與資料增強檢驗差距是否穩定縮小；同一驗證集被反覆使用的限制仍然存在。", size=10)

    new_page(doc, "七 最終測試與改善幅度")
    table(doc, ["模型", "測試 Loss", "測試 Accuracy", "誤判張數"], [
        [f"先前 MLP {old_sid}", loss(old_final["loss"]), pct(old_final["accuracy"]), old_final["total"] - old_final["correct"]],
        [f"本輪 CNN {sid}", loss(final["loss"]), pct(final["accuracy"]), final["total"] - final["correct"]],
    ], [4.4, 4.0, 4.6, 4.0], 10)
    reduction = improvement["loss_relative_reduction"]
    para(doc, f"相較先前 MLP，Loss 的絕對差為 {abs(improvement['loss_absolute_reduction']):.4f}，相對{'降低' if reduction >= 0 else '增加'} {abs(reduction):.2%}；Accuracy {delta_text(improvement['accuracy_percentage_points'], ' 個百分點', 2)}。最終錯誤率為 {pct(1 - final['accuracy'])}。此差異描述目前資料的結果，不能直接推廣為所有手寫影像的保證。", size=10)
    figure(doc, figures / "confusion_matrix.png", "圖 2 選中 CNN 的測試混淆矩陣", max_height=4.7, max_width=5.3)
    para(doc, "矩陣以真實類別為列、預測類別為欄。對角線表示分類正確，非對角線顯示錯誤方向。計數較高的類別不一定較難辨識，還需參照原始類別張數與下一頁的 Recall。", size=10)

    new_page(doc, "八 各類別表現與限制")
    table(doc, ["數字", "Precision", "Recall", "F1", "測試張數"], [
        [r["digit"], f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{r['support']:,}"]
        for r in sorted(final["per_class"], key=lambda r: r["digit"])
    ], [2, 4, 4, 4, 3], 10)
    low = min(final["per_class"], key=lambda r: r["recall"])
    para(doc, f"Precision 衡量預測為該數字的影像有多少正確；Recall 衡量該數字的真實影像有多少被辨識；F1 為兩者的調和平均。本次 Recall 最低為數字 {low['digit']}，數值 {pct(low['recall'])}，可作為下一步逐張檢視的重點。")
    heading(doc, "主要混淆方向", 2)
    table(doc, ["真實數字", "預測數字", "張數"], [
        [r["true"], r["pred"], r["count"]] for r in final["top_confusions"][:5]
    ], [5.5, 5.5, 6], 10)
    heading(doc, "推論範圍", 2)
    para(doc, "所有訓練僅使用 seed 42，未估計不同初始化與切分的變異，細小的差異不能視為統計顯著。兩階段共用驗證集，持續比較設定也會增加對驗證集的適應。後續應重複多個種子，報告平均與標準差。")
    para(doc, "第一階段的測試數值已在本輪前公開，因此同一 MNIST 測試集不是一份全新的盲測。雖然本輪只用驗證集選擇 CNN，若要主張穩定泛化改善，仍需另外保留未參與開發的新資料。MLP 與 CNN 訓練機制不同，也尚未做逐一因素的消融實驗。", size=10)

    new_page(doc, "九 錯誤案例與結論")
    figure(doc, figures / "errors.png", "圖 3 選中 CNN 的部分誤判案例", max_height=2.7)
    top_text = "；".join(f"真實 {r['true']} 判為 {r['pred']} 有 {r['count']} 張" for r in final["top_confusions"][:3])
    para(doc, f"較常見的誤判方向包括：{top_text}。圖中只展示部分錯誤樣本，不能代表所有誤判。字形相似、筆畫缺口或位置偏移是待檢查的原因，需要結合原圖確認，而非由混淆計數直接斷定。", size=10)
    heading(doc, "改善與結論", 2)
    para(doc, "後續可僅對訓練影像加入小幅平移、旋轉等增強，檢查是否提升對字形變化的容忍；也可調整 Dropout 與學習率排程，觀察能否減少高信心誤判並降低 Loss。這些方法尚未在本次實驗中驗證，應重新訂定驗證規則並以新保留資料確認成效。", size=10)
    para(doc, f"本次保留十組 MLP 控制比較，再新增兩組 CNN。驗證集選出的 {sid} 在測試集得到 Accuracy {pct(final['accuracy'])}、Loss {loss(final['loss'])}。相較先前 {old_sid}，Accuracy {delta_text(improvement['accuracy_percentage_points'], ' 個百分點', 2)}，Loss {delta_text(final['loss'] - old_final['loss'])}，量化了本輪的實際改變。", size=10)
    para(doc, f"重現時於 Colab 開啟 AD_HW1_Improved.ipynb，執行全部儲存格；CNN 區段亦包含獨立載入與切分步驟。報告使用 results/improved/summary.json 與同目錄 overfit_diagnostics.json 的實測值。本次記錄的執行位置為 {execution_location}，重跑可能因環境版本及硬體而略有差異。", size=9.5)
    heading(doc, "參考資料", 2)
    refs = [
        "[1] 課程投影片 2026_AD_Homework，HW1，第 2 至 6 頁。",
        "[2] TensorFlow MNIST。https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data",
        "[3] TensorFlow SparseCategoricalCrossentropy。https://www.tensorflow.org/api_docs/python/tf/keras/losses/SparseCategoricalCrossentropy",
        "[4] Keras Simple MNIST convnet。https://keras.io/examples/vision/mnist_convnet/",
        "[5] Keras ReduceLROnPlateau。https://keras.io/api/callbacks/reduce_lr_on_plateau/",
        "[6] Keras EarlyStopping。https://keras.io/api/callbacks/early_stopping/",
        "[7] Keras ModelCheckpoint。https://keras.io/api/callbacks/model_checkpoint/",
    ]
    for ref in refs:
        para(doc, ref, size=8, after=2)
    for paragraph in doc.paragraphs:
        if paragraph.style.name in ("Title", "Subtitle", "Heading 1", "Heading 2"):
            for run in paragraph.runs:
                font(run, color="000000")
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    print(f"Saved {output}")
    print("Render and visually inspect all pages before delivery.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "improved" / "summary.json")
    parser.add_argument("--diagnostics", type=Path, help="Defaults to overfit_diagnostics.json beside --results")
    parser.add_argument("--figures", type=Path, default=ROOT / "results" / "improved" / "report_figures")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "AD_HW1_Report_Improved.docx")
    parser.add_argument("--name", default="")
    parser.add_argument("--student-id", default="")
    parser.add_argument("--class", dest="class_name", default="")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    data, cfg, rows, old_cfg, old_rows = read_results(args.results, args.figures)
    diagnostics_path = args.diagnostics or args.results.with_name("overfit_diagnostics.json")
    diagnostics = read_diagnostics(diagnostics_path, data, rows)
    if args.validate_only:
        print("Validated MLP/CNN results, selection, test counts, improvement and fixed-checkpoint overfit diagnostics.")
        return
    build(data, cfg, rows, old_cfg, old_rows, diagnostics, args.figures, args.output, args)


if __name__ == "__main__":
    main()
