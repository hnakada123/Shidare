# Shidare

C++17 で実装した USI 対応の将棋エンジンです。通常探索、詰み探索、手作り評価関数（HCE）、独自形式の NNUE、および教師データ生成・学習・比較対局のツールを含みます。**既定の評価は HCE** で、学習済み NNUE は自動で読み込みません。棋力や段級位は外部の対局基準に対して未校正です。

## ビルドと検証

CMake 3.16 以上、C++17 対応コンパイラ、スレッドライブラリが必要です。以下はリポジトリ直下で実行する Linux/macOS 向けの例です。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSHIDARE_BUILD_TESTS=ON -DSHIDARE_BUILD_BOOK_TOOLS=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

実行ファイルは `build/shidare`、合法手・終局の検証器は `build/shidare_match_referee` です。Python 3 があると Python の検証も CTest に登録されます。NumPy がない場合は NNUE 学習テストの該当項目がスキップされ、NumPy/SciPy がない場合は HCE 調整テストが登録されません。学習まで検証する環境は次の手順で用意できます。

```sh
python3 -m venv build/strength-venv
. build/strength-venv/bin/activate
python -m pip install numpy scipy
mkdir -p build/strength
python -m pip freeze > build/strength/requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSHIDARE_BUILD_TESTS=ON -DSHIDARE_BUILD_BOOK_TOOLS=ON \
  -DPython3_EXECUTABLE="$PWD/build/strength-venv/bin/python"
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

エンジン本体の実行には NumPy/SciPy は不要です。以下の学習コマンドでは、この仮想環境を有効にした `python` を使用します。

## USI で使用する

USI 対応 GUI に `build/shidare` を登録するか、直接起動してコマンドを送ります。対話例では `usiok`、`readyok` の応答を待ってから次の段階へ進み、探索後は `bestmove` を待ちます。

```text
usi
setoption name Threads value 4
setoption name Hash value 128
setoption name USI_LimitStrength value false
setoption name USI_OwnBook value false
isready
usinewgame
position startpos moves 7g7f 3c3d
go btime 60000 wtime 60000 binc 1000 winc 1000
```

固定予算は `go nodes 50000`、`go movetime 1000`、`go depth 5` で指定できます。時間の単位はミリ秒です。探索中断は `stop`、終了は `quit`、詰み探索は `go mate 1000` です。`USI_LimitStrength=true` のときだけ `USI_Strength` による探索量制限が有効になります。段級位表記は目安です。

定跡は別途配置した `book/shidare_book.db` を使用します。評価・探索の比較時には定跡を無効にしてください。`bench depth 5`、`bench current nodes 50000`、`perft depth 4`、`eval`、`eval features` は診断用の拡張コマンドです。`eval` の評価値は手番側視点、`eval features` の10成分は黒側視点です。

## 評価モデルを読み込む

HCE の重みは `EvalWeights`、NNUE は `EvalFile` で指定します。GUI の作業ディレクトリに依存しない絶対パスを推奨します。

```text
setoption name EvalWeights value /absolute/path/pilot.weights
isready
```

```text
setoption name EvalFile value /absolute/path/pilot.nnue
isready
```

両方を指定した場合、通常の評価には NNUE が使われます。HCE に戻すには `setoption name EvalFile value <empty>`、HCE の重みも既定に戻すには `setoption name EvalWeights value <empty>` を送ります。読み込み成功時は置換表と探索の学習状態をリセットします。`load failed` が出た場合は以前の設定が保持されるため、対局前に応答を確認してください。比較対局ツールはこの読み込み失敗をエラーにします。

NNUE は玉位置を条件とする32ユニットの量子化ネットワークです。盤上の駒・持駒を両者の視点で特徴化し、探索中は差分更新、玉移動時は対応する視点を再計算します。ファイル形式は **Shidare 独自の `SHIDNN01`** です。既存のやねうら王などのモデルを、そのまま `EvalFile` に指定することはできません。HCE の重みファイルは `SHIDARE_HCE 1` で始まり、10成分の係数を保存します。

## 教師データから候補を作る

共通の入力は、1行1局面の JSONL です。

```json
{"sfen":"lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1","score_cp":12,"source_game":"game000001"}
```

`score_cp` は常に**黒側視点**で、歩を約100とする評価値です。USI の手番側視点とは異なります。`source_game` は元の対局を一意に識別する空でない文字列で、同じ対局から採った局面には同じ値を付けます。学習・検証は対局単位で分離し、同じ盤面・手番・持駒の重複を除きます。詰みなどの確定スコアを CP 教師として混ぜないでください。

まず小規模なパイプライン動作確認を行う例です。

```sh
python tools/generate_teacher.py \
  --engine build/shidare --referee build/shidare_match_referee \
  --games 4 --plies 40 --random-plies 8 --sample-every 2 --depth 2 \
  --seed 2026 --output build/strength/pilot.jsonl

python tools/train_nnue.py \
  --data build/strength/pilot.jsonl --output build/strength/pilot.nnue \
  --epochs 3 --batch-size 64 --learning-rate 0.003 \
  --validation-fraction 0.25 --seed 2026

python tools/tune_evaluation.py \
  --engine build/shidare --data build/strength/pilot.jsonl \
  --output build/strength/pilot.weights \
  --validation-fraction 0.25 --ridge 0.01 --seed 2026
```

`generate_teacher.py` は標準ライブラリで動き、NNUE 学習には NumPy、HCE の10係数の調整には NumPy と SciPy が必要です。HCE の調整は既定の係数1を基準に正則化し、係数を0～4に制限します。NNUE は検証誤差でチェックポイントを選ぶため、最終評価にはさらに別のデータ・対局が必要です。

教師を変更するときは `--engine /absolute/path/to/teacher` に置き換え、必要に応じて `--option EvalDir=/absolute/path/to/eval` などを追加します。指定したオプションは教師の USI 応答に存在する必要があります。異なるスコア尺度の教師には `--score-scale` で換算を指定できます。既存局面を分析する場合は、`sfen` と `source_game` を含む JSONL を `--positions` に渡します。この入力は SFEN から開始するため、それ以前の千日手履歴は復元しません。

出力には入力・実行ファイル・モデルのハッシュ、乱数種、条件、誤差などを記録した `.json` が付きます。既存出力は通常上書きせず、別名を使います。意図して置換するときだけ `--force` を指定してください。**上の小規模自己生成データは動作確認用です。教師への誤差低下だけでは棋力向上を示せず、この候補モデルにも競争力・Elo の保証はありません。**

## 比較対局と結果監査

`match_search.py` は同じ開始局面で候補の先後を交換し、2局を1組として比較します。定跡・ponder・棋力制限を無効にし、MultiPV=1、入玉ルール=CSARule24で実行します。`--threads` は両エンジンに同じ値を適用します。

次は同じ実行ファイルの「NNUE 候補」と「既定 HCE」を比較する例です。ソース変更の比較では `--baseline` を変更前に保存した実行ファイルに置き換え、評価を同条件に揃えてください。HCE 調整候補を比べる場合は `--engine-option EvalFile=...` を `--engine-option EvalWeights=build/strength/pilot.weights` に置き換えます。

固定ノード数で、探索・評価の選択を比較します。

```sh
python tools/match_search.py \
  --engine build/shidare --baseline build/shidare \
  --engine-option EvalFile=build/strength/pilot.nnue \
  --openings tests/fixtures/search_openings.json \
  --nodes 10000 50000 --threads 1 4 --workers 1 --max-plies 320 \
  --output build/strength/match-nodes
python tools/validate_matches.py --output build/strength/match-nodes
```

固定時間では、実装速度も含めて比較します。

```sh
python tools/match_search.py \
  --engine build/shidare --baseline build/shidare \
  --engine-option EvalFile=build/strength/pilot.nnue \
  --openings tests/fixtures/search_openings.json \
  --movetime 100 1000 --threads 1 4 --workers 1 --clock-tolerance-ms 20 \
  --output build/strength/match-time
python tools/validate_matches.py --output build/strength/match-time
```

持ち時間を実測して減算する対局では、時間配分も比較できます。次は各側10秒、1手ごとに100ミリ秒加算です。秒読みを使う場合は `--byoyomi 1000` などを追加します。

```sh
python tools/match_search.py \
  --engine build/shidare --baseline build/shidare \
  --engine-option EvalFile=build/strength/pilot.nnue \
  --openings tests/fixtures/search_openings.json \
  --time-control 10000+100 --threads 1 4 --workers 1 --clock-tolerance-ms 20 \
  --output build/strength/match-clock
python tools/validate_matches.py --output build/strength/match-clock
```

`--workers` は同時進行する対局ペア数で、既定は8です。時間比較では他プロセスの負荷を抑え、まず1を推奨します。実測時間にはコマンド送受信の費用を含み、許容超過は `--clock-tolerance-ms`（既定100ミリ秒）として記録します。時間切れ・異常終了・違法手・投了は負けとして保存されます。

各出力ディレクトリに `manifest.json`、`openings.json`、個別の `games/*.json`、`summary.json` が残ります。モデルを含む入力ハッシュと設定が一致する場合は、同じコマンドで未実施の対局を再開できます。条件や候補を変更したときは新しい出力先を使ってください。`validate_matches.py` は棋譜、先後、時計、終局理由、集計を再検証し `validation.json` を作ります。ただし検証器も Shidare の局面実装を使用しており、独立したルール実装との照合ではありません。

## Holdout と SPRT

同梱の `tests/fixtures/search_openings.json` は手書きの小規模な開発用局面集です。`development` と `startpos` を分けて集計し、独立した棋力検証用 holdout とは扱いません。最終比較では学習・調整に使っていない開始局面を十分な数用意し、次の構造で `build/strength/holdout.json` などに保存します。

```json
{"schema_version":1,"openings":[{"id":"heldout_0001","group":"holdout","moves":["7g7f","3c3d"]}]}
```

これは形式の例で、1局面での検定は不十分です。`id` を一意にし、実際の独立した開始局面群に置き換え、並び順も事前に固定してください。学習後に好結果だった開始局面だけを選ぶと検証になりません。

```sh
python tools/match_search.py \
  --engine build/shidare --baseline build/shidare \
  --engine-option EvalFile=build/strength/pilot.nnue \
  --openings build/strength/holdout.json \
  --time-control 10000+100 --threads 4 --workers 1 --clock-tolerance-ms 20 \
  --sprt 0 5 --sprt-group holdout --sprt-min-pairs 20 \
  --sprt-alpha 0.05 --sprt-beta 0.05 \
  --output build/strength/match-sprt
python tools/validate_matches.py --output build/strength/match-sprt
```

SPRT は先後2局の5種類の結果を観測単位とする、正則化した一般化尤度比による検定です。`--sprt 0 5` は対比較相手の Elo 差0と5を仮説として指定するもので、外部レーティングの測定値ではありません。既定の誤り率目標は各5%で、有限標本での厳密な保証ではありません。事前に決めたペアのバッチごとに判定し、局面を使い切っても境界に達しなければ `inconclusive` と記録します。動作だけを同梱局面集で試す場合は `--sprt-group development` を指定できますが、棋力の採用判定には使わないでください。

`summary.json` の勝率・ペア単位の bootstrap 95%区間は記述的な集計で、途中の結果を見て任意停止するための逐次信頼区間ではありません。関連する戦型間の相関、複数条件を試す影響にも留意してください。`--max-plies`（既定320、開始局面までの手数も含む）での打切りは人工的な引分けです。`terminal_reasons` に占める `runner_ply_cap` の割合を確認し、必要なら上限を変えた別実験を行います。

## 探索設計

反復深化・PVS・aspiration window・SEE・静止探索・null move・LMR を基礎にしています。SEE は交換を継続しない選択を扱い、置換表はクラスタ単位でキーと値の整合性を守ります。置換表キーには手数・ルール・履歴全体の文脈を含め、履歴の異なる同一盤面で値を混用しません。この保守的な設計は合流による再利用を減らすため、速度との比較が必要です。並列探索は有力な初手を先行して探索し、残りの初手で共有αを使います。探索局面の make/unmake、再利用する手のバッファ、置換表の手→得な駒取り・成り→静かな手→損な駒取りの段階的生成、history/continuation history、履歴に応じた LMR、静止探索のキャッシュを備えます。通常の持ち時間では最善手の安定性と評価の悪化を使って目標時間を調整し、別の上限時間を設けます。これらの実装と回帰テストの成立は、比較対局による棋力向上の実証とは別です。
