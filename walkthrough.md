# RL PPO 專案學習導覽 (Walkthrough)

歡迎來到您的強化學習專案！為了讓您能快速理解整體架構如何運作，我繪製了系統架構與流程圖，並搭配各模組的重點解說。

## 系統資料流向圖

在訓練的過程中，資料與控制權是如何在各個 `.py` 檔案間傳遞的呢？請見下方流程：

```mermaid
flowchart TD
    %% Define Nodes
    A["User (您)"]
    B["configs/ppo_cartpole.yaml\n(超參數設定)"]
    
    subgraph `scripts/train.py` (主程式)
        C["載入設定檔"]
        D["建立環境"]
        E["建立 Agent (PPO model)"]
        F["開始持續學習 (model.learn)"]
    end
    
    subgraph `src` (核心模組)
        G["envs/env_setup.py\n(製造環境實體)"]
        H["models/ppo_agent.py\n(配置神經網路參數)"]
        I["utils/callbacks.py\n(每 N 步監聽並存檔)"]
    end
    
    subgraph 環境與輸出
        J[("Gymnasium: CartPole-v1\n(虛擬環境)")]
        K[("outputs/models/\n(模型權重檔 .zip)")]
        L[("outputs/logs/\n(TensorBoard 即時紀錄)")]
    end

    %% Define Connections
    A -- "uv run scripts/train.py" --> C
    C -- "讀取" --> B
    C --> D
    D -- "呼叫 create_env()" --> G
    G -- "Return Agent 可互動的環境" --> J
    D --> E
    E -- "呼叫 build_ppo_model()" --> H
    E --> F
    F -- "觸發 Callback" --> I
    I -- "定期寫入" --> K
    I -- "寫入 Logger" --> L
    F -- "互動" --> J
    F -- "訓練結束寫入" --> K
```

## 程式碼導讀 (Code Walkthrough)

### 1. `configs/ppo_cartpole.yaml`
這是業界很愛用的招式，把會變動的數字全部拔出程式碼外。您要調整 `learning_rate`、改訓練步數，都不需要去改動 `train.py`，直接改 YAML 就好。這也是 MLOps 常常需要的設定入口。

### 2. `src/envs/env_setup.py`
裡面只有短短幾行的 `create_env`。您可能會想：「為什麼要為了這短短幾行獨立一個檔案？」
因為真實的專案，環境通常會加上各式各樣的 **Wrappers (包裝器)**。例如：對輸入影響做 Normalize (正規化)、設定最大步數限制、甚至是並行化環境。統一收攏在此處，可以確保 `train.py` 乾淨好讀。

### 3. `src/models/ppo_agent.py`
這裡把演算法的建立給封裝了起來。`PPO` 裡面有各種艱澀的超參數 (如 GAE lambda, entropy coefficient)。透過封裝，當您要從 PPO 換成 SAC 或 DQN 時，主程式框架幾乎不用動，只要換用不同的 `agent_builder` 即可。

### 4. `src/utils/callbacks.py`
使用 Stable-Baselines3 時，Callback 是最實用的工具。這裡展示了如何在模型開始呼叫 `model.learn()` 的那個黑盒子內部，每隔固定的步數探出頭來進行處理（例如我們實作的自動存檔功能）。

### 5. `scripts/train.py`
也就是上述組件的大熔爐。它非常平鋪直敘（Linear flow）：讀設定 ➡️ 建環境 ➡️ 建模型 ➡️ 開始訓練。這樣的寫法對於別人來接手您的專案時，秒懂您的訓練邏輯。

## 下階段練習建議

1. **自己調參**：試著去修改 YAML 中的 `learning_rate` (例如設定為 0.01 或 0.0001)，看看訓練速度有什麼變化？
2. **換遊戲**：將 `env/id` 更改為 `LunarLander-v2`（可能需要安裝 Box2D），看看程式是否可以直接通用無阻？
3. **查看監控數據**：執行 `uv run tensorboard --logdir outputs/logs`，體驗如何判讀 Reward 曲線有否往上飛升！
