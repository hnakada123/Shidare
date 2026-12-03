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

# エンジンやツールの出力を文字列で受け取るときの subprocess の引数。エンジンは UTF-8 で出力するが、
# Windows の既定（cp932 など）で読むと失敗する。ツールの子プロセスは Python 自身の出力（ロケールの
# 文字コード）とエンジンの出力が混ざりうるので、読めないバイトは置換文字にする。
TEXT = dict(text=True, encoding='utf-8', errors='replace')
