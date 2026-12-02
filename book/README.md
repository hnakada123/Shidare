# 定跡（book/）

Shidare の定跡を作成・評価・配布するためのディレクトリです。リポジトリは公開されているため、定跡本体をコミットするとその時点で再配布したことになります。**再配布条件が確認できるまで、定跡本体はコミットしません。** コミットするのは、定跡を再現・検証するための記録だけです。

## 構成

| パス | 内容 | Git |
|---|---|---|
| `README.md` | このファイル | コミット |
| `NOTICE.txt` | 出典と配布条件の説明（配布 ZIP に同梱される） | コミット |
| `redistribution.json` | 再配布条件の確認記録（`tools/package_release.py` が検証する） | コミット |
| `shidare_book.db` | 採用した定跡の本体（DB2016 形式） | **除外**（確認後にコミット） |
| `shidare_book.json` | 採用した定跡の生成レポート（SHA-256・設定・出典） | コミット |
| `shidare_book.positions.jsonl` | 局面ごとの由来記録 | **除外**（確認後にコミット） |
| `variants/<日付>/` | 候補の定跡 | `.json` だけコミット。`.db` と `.positions.jsonl` は除外 |
| `evaluation/<日付>/` | 比較対局・検証の結果 | 要約と `games.zip` をコミット。展開済みの `comparison/games/` は除外 |

元の棋譜と `build_book.py` の作業用 SQLite は、Git 管理外の `work/book/` に置きます。

`book/shidare_book.db` があると、CMake はビルド時にそれを実行ファイル横の `book/` へコピーします（`-DSHIDARE_BOOK_SOURCE=` で無効化できます）。エンジンは既定の設定（`USI_OwnBook=true`、`BookDir=book`、`BookFile=shidare_book.db`）でそれを読み込みます。評価関数や探索を比較するときは、定跡を無効にしてください。

## 作り直す手順

1. 棋譜を取り込みます。`--input` は展開済みの `.csa` が入ったディレクトリです。全手順の合法性を `shidare_book_positions` で検証します。

   ```sh
   python tools/build_book.py import \
     --input work/book/<展開した棋譜> --work-db work/book/<名前>.sqlite \
     --source-url <公式配布ページの URL> --source-sha256 <アーカイブの SHA-256>
   ```

2. 候補を書き出して検証します。`.db`・`.json`・`.positions.jsonl` が同じ場所に作られます。

   ```sh
   python tools/build_book.py export \
     --work-db work/book/<名前>.sqlite --engine build/shidare \
     --output book/variants/<日付>/shidare_book.db
   python tools/validate_generated_book.py --book book/variants/<日付>/shidare_book.db
   ```

3. 候補を評価し、結果を `book/evaluation/<日付>/` に保存します。
   - 定跡あり／なしの比較: `tools/match_book.py`（`prepare` → `run` → `audit` → `summarize`）、敗局の診断: `tools/diagnose_book.py`
   - 現行定跡・候補・定跡なしの比較: `tools/prepare_book_comparison.py` → `tools/compare_books.py` → `tools/validate_book_comparison.py --archive-games`

4. 採用する候補の `.db`・`.json`・`.positions.jsonl` を `book/shidare_book.*` としてコピーし、`book/shidare_book.json` をコミットします。

## 配布する前に

`NOTICE.txt` と `redistribution.json` を用意します。Hayanagi の `book/NOTICE.txt` と `book/redistribution.json` がひな形になります。入力が同じ Floodgate のアーカイブなら、出典の調査結果は流用できます。ただし、対象範囲（`scope`）、確認日（`checked_on`）、`already_published` など Hayanagi 固有の部分は書き直してください。

`tools/package_release.py --book book/shidare_book.db` は次の点を検証します。

- `redistribution.json` の `source_archive_sha256` が、定跡の生成レポートの値と一致すること
- `--purpose release` のときは、`status` が `"confirmed"`、`release_book_ready` が `true` で、`permission_evidence_url` と `permission_text` が空でないこと

許可が確認できるまでは、`--purpose preview` で配置だけを確認できます。許可が確認できたら、`.gitignore` から `/book/shidare_book.db` と `/book/shidare_book.positions.jsonl` の行を外し、定跡本体をコミットします。

## 評価記録の大きさ

リポジトリに入れるのは、要約（`manifest.json`・`summary.json`・`validation.json` など）と `games.zip` だけにします。局面ごとの診断結果のような大きな中間データは `work/book/` に置きます。Hayanagi の `book/evaluation/` は 5,754 ファイル・196MB まで膨らみました。
