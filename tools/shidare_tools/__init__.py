"""Shidare の Python ツールが共有する部品。

tools/ 直下のスクリプトから `from shidare_tools.usi import LineProcess` のように使う
（スクリプトを tools/ から実行すると tools/ が import 経路に入る）。

- files: ファイルのハッシュ、原子的な書き込み、JSON、凍結した設定（manifest）
- cli: argparse 用の値の検査
- usi: USI エンジンとの行単位の通信、USI 出力と SFEN の解析
- engines: 審判（match_referee）、対局用エンジン、教師エンジンと子局面の比較
- stats: 対局結果の勝ち点と信頼区間
- parallel: スレッドによる並列実行
"""
