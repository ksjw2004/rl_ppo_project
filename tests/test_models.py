import pytest
import yaml
import os

from src.envs.env_setup import create_env
from src.models.ppo_agent import build_ppo_model

@pytest.fixture
def dummy_config():
    """測試用的假設定檔，避免載入真實設定檔失敗"""
    return {
        "env": {"id": "CartPole-v1"},
        "training": {
            "log_dir": "./outputs/test_logs"
        },
        "hyperparameters": {
            "learning_rate": 0.001,
            "n_steps": 128,  # 單元測試時調小一點
            "batch_size": 64,
            "n_epochs": 2
        }
    }

def test_build_ppo_model_success(dummy_config):
    """測試我們封裝的神經網路模型是否能夠被順利實體化 (初始化)"""
    env = create_env("CartPole-v1")
    model = build_ppo_model(env, dummy_config)
    
    # 確保模型存在，且被正確榜定到我們給定的環境上
    assert model is not None
    assert model.env is not None
    assert model.learning_rate == 0.001
    assert model.n_steps == 128
    
    env.close()
