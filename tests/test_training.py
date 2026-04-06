import pytest
import os
import yaml

from src.envs.env_setup import create_env
from src.models.ppo_agent import build_ppo_model

def test_smoke_training_loop(tmpdir):
    """
    煙霧測試 (Smoke Test)：讓模型只跑極少量的步數 (例如 200 步)。
    主要目的是確保整個訓練流程(包含 Loss 計算與反向傳播)不會崩潰拋出 Exception。
    
    註: `tmpdir` 是 pytest 內建的暫存目錄工具，測試結束會自動清理，
        保證不會把測試用的模型存到我們真實的 outputs 資料夾中。
    """
    # 建立最小測試配置
    config = {
        "training": {"log_dir": str(tmpdir)},
        "hyperparameters": {
            "n_steps": 64,
            "batch_size": 32,
            "n_epochs": 1
        }
    }
    
    env = create_env("CartPole-v1")
    model = build_ppo_model(env, config)
    
    try:
        # 要求模型只進行 200 步的學習
        model.learn(total_timesteps=200)
    except Exception as e:
        pytest.fail(f"煙霧測試失敗，主訓練循環拋出了錯誤: {e}")
    finally:
        env.close()
