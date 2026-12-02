"""tests/ のテストから tools/ のモジュール（build_book、shidare_tools など）を import できるようにする。

各テストは tools/ のモジュールより先に `from tool_imports import ROOT` を実行する。
テストを直接実行しても CTest から実行しても、スクリプトのある tests/ が import 経路に入るため、
このモジュールは常に見つかる。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
