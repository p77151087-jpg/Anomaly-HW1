# HW1 最終繳交檔案

姓名：唐懷毅；學號：P77151087。不列班級。

請使用以下兩個檔案：

- `AD_HW1_Report_Final.docx`：9 頁最終報告，已同步 Google Colab 實測結果。
- `AD_HW1_Improved.ipynb`：34 個儲存格；16 個程式儲存格皆有實際執行輸出，涵蓋 10 組 MLP、2 組 CNN、training steps、過擬合診斷與成果匯出。

[已執行的 Colab Notebook](https://colab.research.google.com/drive/1repfh3PZw_lRJAFRWP1PrmuoefoGgVQ5)

## 本次 Colab 結果

2026-09-21 使用 Google Colab GPU，Python 3.13.15、TensorFlow 2.20.0、Keras 3.13.2。固定 55,000 訓練、5,000 驗證、10,000 測試資料，seed 42。

| 模型 | 測試 Accuracy | 測試 Loss | 誤判數 |
| --- | ---: | ---: | ---: |
| 第一階段 MLP E2 | 98.03% | 0.0632578731 | 197 |
| 第二階段 CNN C0 | 99.31% | 0.0242396388 | 69 |

Accuracy 提高 1.28 個百分點，Loss 相對降低 61.68%。C0 依最低驗證 Loss 勝出，最佳 checkpoint 恰為最後的第 20 個 epoch，共 8,600 steps。C1 第 13 輪提前停止，最佳在第 8 輪；實際訓練 5,590 steps，最佳 checkpoint 累計 3,440 steps。

固定 C0 最佳 checkpoint、關閉 Dropout 後，訓練 Accuracy 99.7109%、Loss 0.0109039880；驗證 Accuracy 99.16%、Loss 0.0312820636。Accuracy 差約 0.55 個百分點，不能證明完全沒有過擬合。C1 後期訓練 Loss 下降而驗證 Loss 上升，呈现過擬合跡象。報告已區分 fit 紀錄與固定模型 inference 評估。

兩階段曾使用同一測試集，屬於同一 benchmark 的延伸比較；候選與 checkpoint 只依驗證集選擇。這是單一 seed 結果，不是多次實驗平均或全新外部測試。

## 要求與檔案核對

報告包含模型與每層結構、神經元／參數量、學習率／epochs／training steps／batch size 變化、ReLU／tanh／ELU 與 Adam／SGD 比較、最終測試 Loss 與 Accuracy、改善方式、學習曲線、過擬合診斷、混淆矩陣及誤判範例。

已逐頁檢查全部 9 頁瀏覽器 DOCX 預覽。環境缺少 bundled LibreOffice，未以 Microsoft Word 原生排版引擎確認分頁；繳交前可用 Word 開啟確認。

將以上 `.docx` 與 `.ipynb` 繳交 Moodle；投影片列出的截止日期為 10/8。目前未代為送出 Moodle。

## 重跑與紀錄位置

- Colab 可選「執行階段 → 全部執行」。MLP 比較基準優先使用本次前段產生的 `results/summary.json`。重跑可能因環境／版本不同產生差異，應同步更新報告。
- 雲端原始匯出：`../results/colab_downloads/AD_HW1_Colab_Results.zip` 及同目錄的原始 Notebook。
- 雲端解壓紀錄：`../results/colab_run/results/improved/`，包含 summary、diagnostics、steps、預測及 C0/C1 checkpoint。
- 本機舊結果備份：`../results/archive/local_cpu_before_colab.zip` 與 `AD_HW1_Local_Reference.ipynb`。
- 原版 `AD_HW1.ipynb`、`AD_HW1_Report.docx` 及舊 `AD_HW1_Report_Improved.docx` 保留供歷史比較，不是本次最終繳交版本。
