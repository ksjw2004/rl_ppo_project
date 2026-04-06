# 🚀 Reinforcement Learning Starter: PPO with CartPole

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![Stable Baselines3](https://img.shields.io/badge/Stable%20Baselines3-2.3.2+-green.svg)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29.1+-yellow.svg)
![Pytest](https://img.shields.io/badge/Testing-Pytest-red.svg)

這是一個符合**業界標準架構 (Industry-Standard Architecture)** 的強化學習 (Reinforcement Learning) 入門專案。專門為初學者到中階開發者設計，專案基於 **Stable-Baselines3** 實作最主流的 **PPO (Proximal Policy Optimization)** 演算法，並挑戰經典環境 **CartPole-v1 (推車平衡桿)**。

我們不僅達成訓練模型的目標，更展示了如何將專案進行「高內聚、低耦合」的模組化拆分，加入了**測試工程**與**依賴管理**，讓您的專案不再只是一個快速寫爛的腳本，而是具備擴展性的健全軟體系統。

---

## 🎯 核心設計理念與架構

業界專家在開發 AI 專案時，最忌諱將所有邏輯（讀資料、定義模型、訓練、測試）全部塞在同一個 `.py` 或 Jupyter Notebook 中。我們採用以下的解耦設計：

```text
rl-ppo-project/
├── configs/                   # ⚙️ 設定檔：業界習慣將超參數抽離，方便實驗與部署
│   └── ppo_cartpole.yaml
├── src/                       # 🧠 核心庫：只有提供給別人呼叫的工具，無主動執行邏輯
│   ├── envs/                  # 環境管理：將 Gymnasium 環境打包，方便新增 Wrappers
│   ├── models/                # 模型定義：封裝 SB3 的模型建構細節
│   └── utils/                 # 工具函式：放置如自動存檔的 Callbacks
├── scripts/                   # 🏃 執行入口：用來真正執行任務的指揮部
│   ├── train.py               # 結合 config + env + model，開始訓練
│   └── evaluate.py            # 讀取訓練好的模型進行推論、觀驗畫面
├── tests/                     # 🧪 測試模組：包含單元測試與煙霧測試，防呆與確保品質
│   ├── test_envs.py           # 驗證環境是否符合標準規範
│   ├── test_models.py         # 驗證類神經網路建構與初始化
│   └── test_training.py       # 煙霧測試 (Smoke Test) 確保訓練迴圈不會異常崩潰
├── outputs/                   # 💾 輸出產物 (自動生成)：存放 Logs 與權重檔
└── pyproject.toml             # 📦 依賴管理：uv/pip 記錄了所有的套件與版本
```

---

## ⚙️ 安裝指南

本專案使用現代化的 Python 工具 [uv](https://docs.astral.sh/uv/) 來極速管理虛擬環境與相依套件。

1. **安裝 uv (若尚未安裝)**
   ```powershell
   # Windows (PowerShell) 安裝指令
   irm https://astral.sh/uv/install.ps1 | iex
   ```
2. **切換到專案並初始化環境**
   ```bash
   cd d:\Projects\rl_ppo_project
   uv sync
   ```
   *這行指令會自動幫您建立名為 `.venv` 的虛擬環境，並且以毫秒級的速度安裝完所有開發與測試需要的工具。*

---

## 🏃 快速上手說明

所有的程式都已經幫您配置好了，請確保在專案根目錄下依序執行以下指令：

### 1. 單元測試 (Testing)
在動手訓練之前，最棒的習慣是確認專案本身的健康度。
```bash
uv run pytest tests/
```
> **預期結果**：您將看到幾項測試全部通過 (`PASSED`)。這代表您的環境物件與網路模型建構皆無語法或邏輯錯誤。

### 2. 模型訓練 (Training)
啟動訓練腳本，這會讓 AI 在虛擬環境中不斷摸索與犯錯，直到學會維持平衡。
```bash
uv run scripts/train.py
```
> **預期結果**：終端機會列印出目前的 Step 與 Loss，且模型會定時自動將表現最好的權重以 `.zip` 格式儲存到 `outputs/models/` 資料夾下。

### 3. 模型評估與視覺化 (Evaluation)
想看看 AI 訓練完變得多強？執行以下腳本：
```bash
uv run scripts/evaluate.py
```
> **預期結果**：系統會跳出一個視窗，您將看到平衡桿精準地在車子上立正站好，且終端機會輸出每個 Episode 的總得分 (Reward)。

### 4. 監控訓練曲線 (TensorBoard)
工程師很少用肉眼看著終端機發呆。我們使用儀表板來追蹤。
```bash
uv run tensorboard --logdir ./outputs/logs
```
> 在瀏覽器打開 `http://localhost:6006`，重點觀察 `rollout/ep_rew_mean` (平均每局得分) —— 它應該要隨著時間穩定上升。

---

## 🛠️ 客製化您的實驗

如果您想挑戰看看別的設定，**請不要去改動 `train.py`！** 
這正是我們專案架構精妙的地方：
* **改變學習率 / 步數？** ➡️ 編輯 `configs/ppo_cartpole.yaml`
* **加上環境前處理？** ➡️ 編輯 `src/envs/env_setup.py`
* **觀察不同的存放路徑？** ➡️ 編輯 `configs/ppo_cartpole.yaml` 裡的 `output_dir`

祝您在強化學習的世界探索愉快！如果需要嘗試其他的演算法 (如 SAC, DQN) 或者是圖像辨識挑戰，這套專案骨架也能完美的無縫支援。
