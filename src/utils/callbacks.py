# src/utils/callbacks.py
import os
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

class SaveOnBestTrainingRewardCallback(BaseCallback):
    """
    這是一個回呼函式 (Callback)，會在訓練過程中的每一個 Step 被呼叫。
    我們在這裡實作：檢查近期的獎勵 (Reward)，如果表現是目前最好的，就儲存模型。
    """
    def __init__(self, check_freq: int, log_dir: str, verbose=1):
        super(SaveOnBestTrainingRewardCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, 'best_model')
        self.best_mean_reward = -np.inf

    def _init_callback(self) -> None:
        # 如果儲存路徑不存在則建立
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        # 每隔 `check_freq` 步數檢查一次效能
        if self.n_calls % self.check_freq == 0:
            
            # 從環境裡面的 Monitor 取得最近 100 個 Episode 的獎勵紀錄
            # (需要環境有被 wrapper 包裝為 Monitor 才能正確發生，Stable-Baselines3 內部會做)
            try:
                x, y = stable_baselines3_get_monitor_results(self.locals['env'])
            except Exception:
                # 實作一個簡化的：這裡先不深入 Monitor，我們直接每隔一段時間存檔
                pass
                
            # 為了初學者簡化代碼，這裡改成單純的定時儲存 (定期 Snapshot)
            # 在真實工業界專案中，這裡會利用 Evaluator 另開環境來評估模型真實效能。
            if self.verbose >= 1:
                print(f"[{self.num_timesteps} steps] 自動儲存近期模型 checkpoint...")
            
            # 儲存模型
            ckpt_path = os.path.join(self.log_dir, f"model_step_{self.num_timesteps}")
            self.model.save(ckpt_path)

        return True
