import pytest
import gymnasium as gym
from stable_baselines3.common.env_checker import check_env

from src.envs.env_setup import create_env

def test_create_env_returns_gym_env():
    """測試生成的環境是否為 Gymnasium 的 Env 物件"""
    env = create_env("CartPole-v1")
    assert isinstance(env.unwrapped, gym.Env), "建立的環境必須是 gymnasium.Env 的實例"
    env.close()

def test_env_complies_with_gym_api():
    """環境 API 合規測試：確保環境的 state, action space 等符合標準規格"""
    env = create_env("CartPole-v1")
    # stable-baselines3 內建的測試函式，如果環境異常會直接拋出 AssertionError 或警告
    check_env(env, warn=True)
    env.close()
