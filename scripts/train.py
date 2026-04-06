# scripts/train.py
import os
import sys
import yaml

# 確保 Python 找得到 src 目錄下的模組
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.envs.env_setup import create_env
from src.models.ppo_agent import build_ppo_model
from src.utils.callbacks import SaveOnBestTrainingRewardCallback

def main():
    print("=== 開始 PPO 訓練流程 ===")
    
    # 1. 載入設定檔 (讀取 configs/ppo_cartpole.yaml)
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'ppo_cartpole.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
        
    print(f"已載入設定: {config['env']['id']}")
    
    # 建立輸出目錄
    output_dir = config['training'].get('output_dir', './outputs/models')
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. 建立訓練環境
    # 我們不顯示畫面以加速訓練 (render_mode=None)
    env = create_env(config['env']['id'], render_mode=None)
    
    # 3. 建立 PPO 代理人 (模型)
    model = build_ppo_model(env, config)
    
    # 4. 建立回呼函式 (定期看狀況存檔)
    log_dir = config['training'].get('log_dir', './outputs/logs')
    save_freq = config['training'].get('save_freq', 5000)
    callback = SaveOnBestTrainingRewardCallback(check_freq=save_freq, log_dir=log_dir)
    
    # 5. 開始互動與訓練
    total_timesteps = config['training'].get('total_timesteps', 50000)
    run_name = config['training'].get('run_name', 'ppo_run')
    
    print(f"目標訓練步數: {total_timesteps} steps")
    print(f"TensorBoard 日誌存放於: {log_dir}")
    
    # 告訴模型開始學習 (這會需要幾十秒到幾分鐘)
    model.learn(
        total_timesteps=total_timesteps, 
        callback=callback,
        tb_log_name=run_name
    )
    
    # 6. 訓練完畢，儲存最終模型
    final_model_path = os.path.join(output_dir, f"{run_name}_final")
    model.save(final_model_path)
    print(f"=== 訓練結束！最終模型已存至: {final_model_path}.zip ===")
    
    # 關閉環境釋放資源
    env.close()

if __name__ == "__main__":
    main()
