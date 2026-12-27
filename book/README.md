# 定跡（book/）

Shidare の定跡を作成・評価・配布するためのディレクトリです。現在の採用定跡（`book/shidare_book.db`）は外部棋譜を使わず、Shidare 自身の NNUE による探索と Minimax 後退解析のみで生成した自己生成定跡（`source_type: "self-search"`、`status: "confirmed"`）であり、本体・由来記録・配布条件ファイルを含めてリポジトリに管理しています。探索に使った NNUE の学習データには、外部エンジンの対局と評価値から作った初期データ（Gen 0、約 1,535 万局面）が含まれます（[データの一覧](../docs/dev/nnue_reinforcement_learning.md#51-構築した学習コーパス累計-35348826-局面)）。外部棋譜から定跡を作る場合は、**再配布条件が確認できるまで定跡本体をコミットしません。**

## 構成

| パス | 内容 | Git |
|---|---|---|
| `README.md` | このファイル | コミット |
| `NOTICE.txt` | 出典と配布条件の説明（配布 ZIP に同梱される） | コミット |
| `redistribution.json` | 再配布条件の確認記録（`tools/package_release.py` が検証する） | コミット |
| `shidare_book.db` | 採用した定跡の本体（DB2016 形式、自己生成・配布確認済み） | コミット |
| `shidare_book.json` | 採用した定跡の生成レポート（SHA-256・設定・出典） | コミット |
| `shidare_book.positions.jsonl` | 局面ごとの由来記録 | コミット |
| `shidare_book.validation.json` | `tools/validate_generated_book.py` の全局面検証結果 | コミット |
| `variants/<日付>/` | 候補の定跡 | `.json` 等だけコミット。`.db` と `.positions.jsonl` は除外 |
| `evaluation/<日付>/` | 比較対局・検証の結果 | 要約と `games.zip` をコミット。展開済みの `comparison/games/` は除外 |

元の棋譜と `build_book.py` の作業用 SQLite は、Git 管理外の `work/book/` に置きます。

`book/shidare_book.db` があると、CMake はビルド時にそれを実行ファイル横の `book/` へコピーします（`-DSHIDARE_BOOK_SOURCE=` で無効化できます）。エンジンは既定の設定（`USI_OwnBook=true`、`BookDir=book`、`BookFile=shidare_book.db`）でそれを読み込みます。評価関数や探索を比較するときは、定跡を無効にしてください。

## Shidare 自身の NNUE で探索生成する手順（外部棋譜なし）

外部棋譜を使わず、Shidare 自身の NNUE 探索と Minimax 後退解析のみで先後非対称のナロー定跡を生成します。現在の採用定跡はこの手順で作り、リポジトリとリリース ZIP に同梱しています。

1. 作業 DB を初期化します（先手初手は `2g2f` 固定、後手は相手の主要初手を網羅）。

   ```sh
   python3 tools/generate_book.py init \
     --work-db work/book/self_book.sqlite \
     --engine build-avx2/shidare \
     --eval-file work/models/shidare_v3_gen2b_td35_512.nnue \
     --referee build-avx2/shidare_match_referee \
     --sides both --max-ply 44 --first-moves 2g2f
   ```

2. 木拡張と Minimax 後退解析を実行します（中断・再開可能。何度でも追加実行できます）。

   ```sh
   python3 tools/generate_book.py expand \
     --work-db work/book/self_book.sqlite \
     --referee build-avx2/shidare_match_referee \
     --budget-searches 500 --our-nodes 2000000 --opp-nodes 1000000 \
     --workers 6 --threads 1 --hash 128
   ```

3. 現在の状況・主変化・Minimax の穴（弱い分岐）を確認し、`deepen` で穴を深く再探索します。

   ```sh
   python3 tools/generate_book.py status --work-db work/book/self_book.sqlite
   python3 tools/generate_book.py deepen \
     --work-db work/book/self_book.sqlite \
     --referee build-avx2/shidare_match_referee \
     --nodes 10000000 --multipv 4 --max-targets 30 --workers 2 --threads 2 --hash 256
   ```

4. 外部エンジン等との実戦テストで定跡を外れたり序盤で劣勢になった棋譜（対局 JSON または USI 手順テキスト）があれば、`inject` で局面のみを注入して Shidare 自身に再研究させます（外部エンジンの評価値は一切取り込みません）。

   ```sh
   python3 tools/generate_book.py inject \
     --work-db work/book/self_book.sqlite \
     --referee build-avx2/shidare_match_referee \
     --input work/book/test_losses.txt
   python3 tools/generate_book.py expand \
     --work-db work/book/self_book.sqlite \
     --referee build-avx2/shidare_match_referee \
     --budget-searches 200 --our-nodes 4000000 --opp-nodes 1500000 \
     --workers 6 --threads 1 --hash 128
   ```

5. DB2016 定跡・生成レポート・由来記録・配布条件ファイルを書き出し、検証します。

   ```sh
   python3 tools/generate_book.py export \
     --work-db work/book/self_book.sqlite \
     --referee build-avx2/shidare_match_referee \
     --output book/shidare_book.db --write-rights
   python3 tools/validate_generated_book.py \
     --book book/shidare_book.db --referee build-avx2/shidare_match_referee
   ```

6. `tools/package_release.py --book book/shidare_book.db --purpose release ...` は `source_type: "self-search"` の `book_sha256`・`engine_sha256`・`eval_sha256` と `redistribution.json` の一致を検証します。Shidare 単独生成（`--write-rights` で `status: "confirmed"`）をリポジトリへコミットする際は、`.gitignore` の `/book/shidare_book.db` 等を外します。

## 棋譜アーカイブから作り直す手順（従来方式）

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
