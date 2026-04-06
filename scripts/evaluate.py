# scripts/evaluate.py
import os
import sys
import yaml
import time

# 確保 Python 找得到 src 目錄
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.envs.env_setup import create_env
from src.models.ppo_agent import load_ppo_model

def evaluate_model(episodes: int = 5):
    print("=== 開始模型評估與視覺化 ===")
    
    # 1. 讀取設定檔確認環境名稱
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'ppo_cartpole.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    env_id = config['env']['id']
    run_name = config['training'].get('run_name', 'ppo_run')
    model_path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'models', f"{run_name}_final")
    
    print(f"準備在 {env_id} 中評估模型: {model_path}")
    
    # 2. 建立測試環境 (開啟 render_mode='human' 我們才能看到動畫)
    env = create_env(env_id, render_mode="human")
    
    # 3. 載入我們訓練好的模型
    try:
        model = load_ppo_model(model_path, env)
    except FileNotFoundError as e:
        print(f"錯誤: {e}。請先執行 python scripts/train.py 進行訓練！")
        return
        
    # 4. 開始執行多回合 (Episodes) 測試
    for episode in range(episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        
        while not (done or truncated):
            # 模型給出動作 (action)，不需要計算梯度因為只是在推論
            action, _states = model.predict(obs, deterministic=True)
            
            # 環境根據動作進行一步更新
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            
            # 暫停一下讓人類看清楚視覺化畫面
            time.sleep(0.02)
            
        print(f"第 {episode + 1} 回合 (Episode) 結束! 總得分: {episode_reward}")

    # 關閉環境
    env.close()

if __name__ == "__main__":
    evaluate_model(episodes=5)
