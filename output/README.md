# HW1 簡化版

姓名：唐懷毅；學號：P77151087。

請使用這兩個檔案：

- `AD_HW1_Report_Final.docx`：參考 Sample 的「模型 → 調整 → 結果 → 心得」寫法，整理為 4 頁預覽。
- `AD_HW1_Improved.ipynb`：25 格，保留 12 個核心程式儲存格及原本的 Colab 訓練／測試輸出。程式文字減少約 55%，不含重訓。

原有成果沒有改變：CNN C0 測試 Accuracy **99.31%**、Loss **0.0242396388**，10,000 張判對 9,931 張。MLP E2 為 98.03%、Loss 0.0632578731。

## 這次改了什麼

說明改成短句與逐步實驗的寫法，保留作業要求的模型層數、參數、函數比較、training steps、Loss、Accuracy、改善方式及過擬合分析。Notebook 拿掉未使用的大段舊結果備援資料，以及額外的診斷／匯出程式；原本的診斷數字改成註明日期的簡單表格。

核心訓練、模型架構、選模規則、測試程式和保留的輸出均未改動。CNN 前置步驟改成直接使用上半部已完成的 MLP 結果，因此重跑請從第一格依序執行。額外的固定模型過擬合表格保留 2026/9/21 實測數字；若重新訓練，需重新計算該表。

## 備份與模型

- 改版前的完整 34 格 Notebook、9 頁報告及說明：`archive/before_simplify_20261002/`。
- 已訓練的 C0/C1 模型和結果：`../results/colab_run/results/improved/`。已核對這次編輯前後的檔案雜湊相同。
- [2026/9/21 原始 Colab 完整執行紀錄](https://colab.research.google.com/drive/1repfh3PZw_lRJAFRWP1PrmuoefoGgVQ5)。雲端仍為完整紀錄；這次簡化的繳交版本是本資料夾內的檔案。

本次沒有重新訓練，也沒有送出 Moodle。報告已檢查全部 4 頁瀏覽器 DOCX 預覽；環境缺少 bundled LibreOffice，未驗證 Microsoft Word 原生分頁，繳交前可在 Word 確認。
