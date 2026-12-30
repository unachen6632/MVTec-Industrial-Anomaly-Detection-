# 🏭 MVTec Industrial Anomaly Detection — 多材質工業瑕疵檢測系統

基於 **MVTec AD** 資料集打造的端到端（End-to-End）非監督式工業視覺異常偵測專案。本專案從初始的單一瓶子基準模型（Baseline v0.1）出發，擴充為支援 **14 種工業材質批次訓練** 與 **工廠產線導向 Streamlit 互動檢測介面** 的完整原型系統。

---

## 📌 專案背景與痛點

在真實工廠的光學檢測（AOI）場景中，瑕疵樣本通常極為稀少且型態難以事前窮舉，傳統監督式分類器難以應對未知瑕疵。因此本專案採用**非監督式異常偵測（Unsupervised Anomaly Detection）**：

* **訓練階段**：僅使用「正常良品（Good）」影像進行訓練，讓模型學習正常產品的特徵分布。
* **推論階段**：輸入待測影像並進行重建，透過比對「原圖與重建圖」的像素差異，自動定位異常熱區並輸出合格（PASS）／不合格（NG）判定。

---

## 📦 支援的 14 種工業材質與拍攝規格

本系統已整合並驗證 MVTec AD 資料集中共 **14 種工業材質**，並於介面內建防呆拍攝規格對照：

| 材質類別 | 檢測內容 | 檢測背景 | 拍攝角度 | 檢測瑕疵細項 |
| :--- | :--- | :--- | :--- | :--- |
| 🍾 **瓶子 (Bottle)** | 玻璃酒瓶 | 純白／高對比背光背景 | 正上方垂直俯拍（Top-view） | `broken_large`, `broken_small`, `contamination` |
| ➰ **電纜 (Cable)** | 多芯電纜截面 | 深色工業治具／背景 | 正上方垂直俯拍（截面視角） | `bent_wire`, `cable_swap`, `combined`, `cut_inner_insulation`, `cut_outer_insulation`, `missing_cable`, `missing_wire`, `poke_insulation` |
| 🧪 **膠囊 (Capsule)** | 單顆雙色膠囊 | 純白背景 | 正上方垂直俯拍 | `crack`, `faulty_imprint`, `poke`, `scratch`, `squeeze` |
| 🧶 **地毯 (Carpet)** | 編織地毯表面 | 滿版材質（無額外背景） | 正上方微距垂直俯拍 | `color`, `cut`, `hole`, `metal_contamination`, `thread` |
| 🕸️ **網格 (Grid)** | 金屬編織網格 | 滿版材質（無額外背景） | 正上方微距垂直俯拍 | `bent`, `broken`, `glue`, `metal_contamination`, `thread` |
| 🌰 **榛果 (Hazelnut)** | 單顆榛果 | 純黑無反光背景（隨機角度） | 正上方垂直俯拍 | `crack`, `cut`, `hole`, `print` |
| 👜 **皮革 (Leather)** | 皮革紋理表面 | 滿版材質（無額外背景） | 正上方微距垂直俯拍 | `color`, `cut`, `fold`, `glue`, `poke` |
| ⚙️ **金屬螺帽 (Metal Nut)** | 單顆金屬螺帽 | 純黑無反光背景 | 正上方垂直俯拍 | `bent`, `color`, `flip`, `scratch` |
| 💊 **藥丸 (Pill)** | 單顆斑點藥丸 | 純黑無反光背景 | 正上方垂直俯拍 | `color`, `combined`, `contamination`, `crack`, `faulty_imprint`, `pill_type`, `scratch` |
| 🔩 **螺絲 (Screw)** | 單顆金屬螺絲 | 淺灰／白色平面（隨機角度） | 正上方垂直俯拍 | `manipulated_front`, `scratch_head`, `scratch_neck`, `thread_side`, `thread_top` |
| 🧱 **磁磚 (Tile)** | 灰白紋理磁磚表面 | 滿版材質（無額外背景） | 正上方微距垂直俯拍 | `crack`, `glue_strip`, `gray_stroke`, `oil`, `rough` |
| 🪥 **牙刷 (Toothbrush)** | 牙刷刷頭部位 | 純黑無反光背景 | 正上方垂直俯拍（聚焦刷毛） | `defective` |
| 🔌 **電晶體 (Transistor)** | 三腳電子元件 | 深色工業治具／載台 | 正上方垂直俯拍 | `bent_lead`, `cut_lead`, `damaged_case`, `misplaced` |
| 🪵 **木材 (Wood)** | 木紋板材表面 | 滿版材質（無額外背景） | 正上方微距垂直俯拍 | `color`, `combined`, `hole`, `liquid`, `scratch` |

---

## 🧠 模型架構與基準實驗（Baseline v0.1）

### 1. 偵測流程
採用輕量級 **卷積自編碼器（Convolutional Autoencoder, AE-L2）**，支援 Apple Silicon（MPS）與 CPU 執行：
* **輸入規格**：`256 × 256` RGB 影像，訓練集採 80% 訓練／20% 驗證切分。
* **訓練設定**：`Adam (lr=1e-3)`、`MSELoss`、`Batch Size = 16`、`10 Epochs`（透過 `train_all.py` 批次產出各材質專屬權重 `{category}_ae.pt`）。
* **門檻校準**：計算原圖與重建圖的逐像素平方誤差（Error Map），取前 **Top 1%** 像素誤差平均作為影像異常分數，並以驗證集分數的 **第 95 百分位數** 自動校準判定門檻（`{category}_calibration.json`）。

### 2. 初始基準評估結果（EXP-001 — Bottle 測試集 83 張）

| 評估指標 | EXP-001 數值 | 備註 |
| :--- | :---: | :--- |
| **Image-level AUROC** | `0.6556` | 整體影像級分類能力 |
| **Pixel-level AUROC** | `0.6289` | 像素級異常定位能力 |
| **Average Precision (AP)** | `0.8883` | 測試集異常比例為 63/83 |
| **Anomaly Recall / Precision** | `49.21%` / `91.18%` | 正常品誤報率（FPR）為 15.00% |
| **各瑕疵 Recall** | 小破損 `72.73%` / 大破損 `55.00%` / 汙染 `19.05%` | 細微與低對比汙染最具挑戰性 |

---

## 🖥️ 工廠端 Streamlit 互動檢測系統（`app.py`）

針對真實產線需求設計的分層式介面：
* **多材質即時切換**：左側選單支援 14 種材質與專屬圖示，自動載入對應權重與校準門檻。
* **拍攝規格防呆對照**：於側邊欄與主畫面清楚列出該材質的檢測內容、背景、角度與條列式瑕疵細項，避免現場拍攝條件不一致造成誤判。
* **作業員直覺介面**：主畫面僅保留大字 **✅ 合格 (PASS) / ❌ 不合格 (NG)** 判定，並排顯示「待測原圖」與「瑕疵熱區標示」。
* **工程師進階折疊區**：預設隱藏「異常分數、判定門檻與模型重建圖」，兼顧畫面簡潔與工程除錯需求。

---

## 🚀 快速開始（Quick Start）

### 1. 環境安裝
```bash
git clone [https://github.com/](https://github.com/)<unachen6632>/mvtec-industrial-anomaly-detection.git
cd mvtec-industrial-anomaly-detection
pip install -r requirements.txt
