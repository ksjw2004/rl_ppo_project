import sys
import os

# 確保 pytest 在執行時可以正確找到 src 目錄
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
