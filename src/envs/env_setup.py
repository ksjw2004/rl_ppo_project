# src/envs/env_setup.py
import gymnasium as gym

def create_env(env_id: str, render_mode: str = None) -> gym.Env:
    """
    建立並回傳 Gymnasium 環境。
    
    將「環境建立」的動作封裝成工廠函式，這是業界常見的實踐。
    未來若需要對環境裝上各種 Wrapper (例如: 資料正規化、畫面裁切、歷史紀錄合併)，
    只要在這裡修改即可，不用動到主腳本。
    
    參數:
        env_id: 環境名稱 (例如 "CartPole-v1")
        render_mode: 顯示模式 (例如 "human" 會跳出視窗呈現畫面，None 則在背景計算)
        
    回傳:
        gym.Env: 處理好的環境實體
    """
    env = gym.make(env_id, render_mode=render_mode)
    
    # [額外擴充預留處]
    # 在複雜專案中，這裡常會加入:
    # env = gym.wrappers.ClipAction(env) 
    # env = gym.wrappers.NormalizeObservation(env)
    
    return env
