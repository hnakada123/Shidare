<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner/shidare-banner-dark.svg">
    <img src="assets/banner/shidare-banner.svg" alt="Shidare" width="800">
  </picture>
</p>

<h1 align="center">Shidare</h1>

C++17 で実装した USI 対応の将棋エンジンです。通常探索、詰み探索、手作り評価関数（HCE）、独自形式の NNUE、および教師データ生成・学習・比較対局のツールを含みます。**既定の評価は HCE** です。ただし実行ファイルと同じ場所に `eval/shidare.nnue` があるとき（NNUE を同梱した配布 ZIP）は、`EvalFile` を指定しなくても `isready` でその NNUE を読み込みます。リポジトリからビルドした `build/shidare` の横には `eval/` がないため、HCE で動きます。棋力や段級位は外部の対局基準に対して未校正です。

## ダウンロード

[Releases](https://github.com/hnakada123/Shidare/releases/latest) に、NNUE 評価関数と自己生成定跡を同梱した実行ファイルの ZIP を置いています。現在配布しているのは次のとおりです。

| OS | ZIP | 選び方 |
|---|---|---|
| Linux（x86_64） | `shidare-<版>-linux-x86_64-avx2.zip`、`shidare-<版>-linux-x86_64-portable.zip` | AVX2 対応 CPU なら avx2 版、それ以外は portable 版（`grep -q -w avx2 /proc/cpuinfo && echo AVX2 対応` で確かめられます）。完全静的リンクなので、ディストリビューションや glibc の版に依存しません |
| Windows（x86_64） | `shidare-<版>-windows-x86_64-avx2.zip`、`shidare-<版>-windows-x86_64-portable.zip` | AVX2 対応 CPU なら avx2 版、分からなければ portable 版（avx2 版は AVX2 のない CPU では起動できません）。C++ ランタイムを静的リンクしているので、Visual C++ 再頒布可能パッケージは不要です |
| macOS（Apple Silicon） | `shidare-<版>-macos-arm64-portable.zip` | macOS 11 以降。署名していないので、展開したあと `xattr -dr com.apple.quarantine <展開したフォルダー>` を実行してください（しないと Gatekeeper に止められ、GUI からはエンジンが起動中のまま止まって見えます）。Intel Mac 用の ZIP はありません |

ZIP 全体を展開し、将棋 GUI のエンジン登録で展開先の実行ファイル（`shidare`。Windows では `shidare.exe`）を選びます。実行ファイルと `eval/`・`book/` フォルダーの位置関係は変えないでください。配布 ZIP のない OS では、後述の「[ビルドと検証](#ビルドと検証)」の手順でビルドします。

## ディレクトリ構成

| パス | 内容 | Git |
|---|---|---|
| `src/` | エンジン本体（USI、探索、評価、詰み探索） | 管理 |
| `tests/` | C++ 単体テストと、USI・各ツールの検証（CTest から実行） | 管理 |
| `tools/` | 教師生成・学習・比較対局・定跡・配布の Python ツール。共有部品は `tools/shidare_tools/` | 管理 |
| `tools/native/` | C++ 製ツール（`shidare_datagen`、`shidare_sdata_tool`、`shidare_match_referee`、`shidare_book_positions`、`libshidare_sdata.so`） | 管理 |
| `bench/` | 速度計測（旧版の実行ファイルとの比較） | 管理 |
| `assets/` | README 冒頭のバナー（`banner/`、文字をアウトライン化した SVG と 2 倍解像度の PNG。配布 ZIP と `cmake --install` にも README と同じ位置関係で入る）とアイコン（`icon/`、SVG、16〜1024px の PNG、`favicon.ico`。48px 以下は葉を省いた `shidare-icon-small.svg` から書き出す） | 管理 |
| `docs/index.html`、`docs/options.html`、`docs/assets/` | 紹介ページ・エンジンオプション解説ページ（GitHub Pages 用）と、そのスタイルシート・アイコン（`assets/icon/shidare-icon-small.svg` の写し） | 管理 |
| `docs/dev/` | 開発記録（[NNUE 強化学習の記録](docs/dev/nnue_reinforcement_learning.md)、[Gen 2B + Retrace TD(λ) の記録](docs/dev/gen2b_td_2026_12_07.md)、[探索の改良と評価関数の蒸留](docs/dev/search_distill_2026_12_27.md)、[優勢な将棋を自分から攻めて勝ち切る](docs/dev/attack_finish_2026_12_29.md)、[MultiPV 兄弟対照 QAT による評価関数の強化](docs/dev/contrastive_nnue_2026_12_30.md)、[今後の計画](docs/dev/future_rl_roadmap.md)） | 管理 |
| `book/` | Shidare 自己生成定跡本体・生成記録・配布条件（[book/README.md](book/README.md)）。候補の本体（`variants/*/*.db`）は除外 | 一部 |
| `build/`、`build-avx2/`、`build-release-*/` | CMake の出力（`build-release-*/` は配布 ZIP 用の静的リンクビルド）。いつ消してもよい | 除外 |
| `work/` | 学習データ・モデル・実験記録・配布 ZIP。作り直せないので消さないこと。GitHub に上がらないため、別途バックアップを推奨。採用中の NNUE モデルは GitHub のモデル用リリースにもあり、`tools/fetch_model.py` で `work/models/` に取得できる | 除外 |
| `.venv/`、`.venv-gpu/` | Python 仮想環境（CPU 用の NumPy/SciPy、GPU 学習用の PyTorch） | 除外 |

## ビルドと検証

CMake 3.16 以上、C++17 対応コンパイラ、スレッドライブラリ、Python 3（PGO 標準ビルド用）が必要です。通常は **PGO（Profile-Guided Optimization）+ LTO** を有効にする `tools/build_pgo.py` でのビルドを標準とします（Linux の GCC/Clang、macOS の AppleClang、Windows の MSVC/MinGW に対応）。

```sh
python3 tools/build_pgo.py --jobs 4 --run-tests
```

既定のビルドは `--arch portable`（出力先 `build/`）です。x86-64 では、portable の実行ファイルにも AVX2 の NNUE 推論が入っていて、起動した PC の CPU を見て使うかどうかを決めます（読み込んだときに `info string NNUE kernel avx2` か `generic` を表示します）。AVX2 のある CPU だけで使うなら、`--arch avx2`（出力先 `build-avx2/`、または実行マシン専用最適化の `--arch native`）を指定すると、探索などのほかの処理も AVX2 向けになって、もう少し速くなります。配布 ZIP 用には `--static`（`-DSHIDARE_STATIC=ON`）で実行ファイルを静的リンクします（Linux・MinGW は完全静的リンク、MSVC は C/C++ ランタイムの静的リンク。macOS では使えません）。OS ごとの配布手順は[開発記録の §8 ステップ 4](docs/dev/nnue_reinforcement_learning.md#ステップ-4-採用と配布)にあります。

```sh
python3 tools/build_pgo.py --arch avx2 --jobs 4 --run-tests
```

開発中の高速な差分ビルドやクロスコンパイルなど、PGO を省略したい場合は CMake を直接実行します（既定は `-DSHIDARE_PGO=OFF`）。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSHIDARE_BUILD_TESTS=ON -DSHIDARE_BUILD_BOOK_TOOLS=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

実行ファイルは `build/shidare`、合法手・終局の検証器は `build/shidare_match_referee` です。C++ 単体テストは `build/shidare_tests` 単体でも実行でき、`build/shidare_tests --list` でテスト名を一覧し、`build/shidare_tests nnue_v3` のように名前の一部を渡すと該当するテストだけを実行します。Python 3 があると Python の検証も CTest に登録されます。NumPy がない場合は NNUE 学習テストの該当項目がスキップされ、NumPy/SciPy がない場合は HCE 調整テストが登録されません。学習まで検証する環境は次の手順で用意できます。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy scipy
mkdir -p work/experiments/strength
python -m pip freeze > work/experiments/strength/requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSHIDARE_BUILD_TESTS=ON -DSHIDARE_BUILD_BOOK_TOOLS=ON \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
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

`go mate <ミリ秒|infinite>` は、現在の手番を攻方として王手の連続による詰みを調べ、`checkmate` に続けて詰みまでの手順（攻方は最短で詰ませる手、玉方は最長抵抗の応手）を返します。詰まないと確かめたときは `checkmate nomate`、時間内に分からなかったときは `checkmate timeout` です。反復深化の探索と証明数探索（df-pn）を同時に動かすので、`Threads=1` でも 2 本のスレッドを使います（`Threads >= 2` では証明数探索が空間ピグー混雑課金＋ロックフリー Bloom 前置付きシャード結論共有＋ポートフォリオを用いた常駐並列 df-pn として最大 8 本を使い、反復深化の探索が残りまたは 1 本を使います）。証明数探索の総メモリ上限は `Hash` / `USI_Hash`（最小 16MB）に単調連動し、探索中は通常探索用置換表を一時退避して二重確保を防ぎます。

`setoption name UseLearnedTsumeOrder value true` を送ると、次の `go mate` から証明数探索が学習済みの重みで王手の優先順位を決めます。既定は `false` です。

定跡は実行ファイル横の `book/shidare_book.db` を使用します。リポジトリには Shidare 自身の NNUE 探索と Minimax 後退解析のみで生成した定跡（`book/shidare_book.db`）を含めており、ビルド時に実行ファイル横の `book/` へ自動コピーされます（作成・管理の手順は [book/README.md](book/README.md)）。評価・探索の比較時には定跡を無効にしてください。`bench depth 5`、`bench current nodes 50000`、`perft depth 4`、`eval`、`eval features` は診断用の拡張コマンドです。`eval` の評価値は手番側視点、`eval features` の10成分は黒側視点です。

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

NNUE は玉位置を条件とする多層量子化ネットワークで、**バージョン 3（`HalfKA_hm` + Pairwise CReLU + 8 位相バケット + PSQT、`l1_half` 64〜1024）** および **バージョン 4（SCReLU / 可変 `l2` 対応）** をサポートします。探索中は遅延差分更新と Finny キャッシュ、AVX2 のある CPU では SIMD 非ゼロ探索（NNZ）による高速推論を行います。ファイル形式は **Shidare 独自の `SHIDNN01`（v3/v4）** で、他エンジン向けの評価関数モデルをそのまま `EvalFile` に指定することはできません。HCE の重みファイルは `SHIDARE_HCE 1` で始まり、10成分の係数を保存します。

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
  --seed 2026 --output work/experiments/strength/pilot.jsonl

./build/shidare_sdata_tool \
  --convert-jsonl work/experiments/strength/pilot.jsonl \
  --output work/experiments/strength/pilot.sdata

python tools/tune_evaluation.py \
  --engine build/shidare --data work/experiments/strength/pilot.jsonl \
  --output work/experiments/strength/pilot.weights \
  --validation-fraction 0.25 --ridge 0.01 --seed 2026
```

`generate_teacher.py` は標準ライブラリで動き、HCE の10係数の調整には NumPy と SciPy、NNUE v3/v4 の学習（`tools/train_nnue_gpu.py`）には PyTorch と NumPy が必要です。HCE の調整は既定の係数1を基準に正則化し、係数を0～4に制限します。NNUE は検証誤差でチェックポイントを選ぶため、最終評価にはさらに別のデータ・対局が必要です。

教師を変更するときは `--engine /absolute/path/to/teacher` に置き換え、必要に応じて `--option EvalDir=/absolute/path/to/eval` などを追加します。指定したオプションは教師の USI 応答に存在する必要があります。異なるスコア尺度の教師には `--score-scale` で換算を指定できます。既存局面を分析する場合は、`sfen` と `source_game` を含む JSONL を `--positions` に渡します。この入力は SFEN から開始するため、それ以前の千日手履歴は復元しません。

出力には入力・実行ファイル・モデルのハッシュ、乱数種、条件、誤差などを記録した `.json` が付きます。既存出力は通常上書きせず、別名を使います。意図して置換するときだけ `--force` を指定してください。**上の小規模自己生成データは動作確認用です。教師への誤差低下だけでは棋力向上を示せず、この候補モデルにも競争力・Elo の保証はありません。**

## 比較対局と結果監査

### 教師生成と学習を大規模化する

外部教師からの生成は分割・並列化でき、同じコマンドを再実行すると完了済みの分割ファイルを検証して再開します。`--games` は**分割ファイル1個あたりの対局数**で、次の例は64×64局です。乱数種と `source_game` は分割ごとに分けます。設定・教師モデル・生成プログラムを変更する場合は新しい出力先を使ってください。`--workers` だけの変更は再開時に許容します。

```sh
python tools/generate_teacher_batch.py \
  --engine /absolute/path/to/teacher --referee build/shidare_match_referee \
  --option EvalDir=/absolute/path/to/eval \
  --shards 64 --games 64 --workers 4 --nodes 10000 \
  --seed 71000 --output work/experiments/strength/teacher-run1

cat work/experiments/strength/teacher-run1/shard-*.jsonl > work/experiments/strength/teacher-run1.jsonl
./build/shidare_sdata_tool \
  --convert-jsonl work/experiments/strength/teacher-run1.jsonl \
  --output work/experiments/strength/teacher-run1.sdata
```

変換後の `.sdata`（112 バイト固定長レコード）は、C++ 共有ライブラリ `libshidare_sdata.so` によって対局 ID（`game_id % 100 < val_percent`）単位で学習・検証に分離され、オンザフライの左右反転拡張と並列プリフェッチを行いながら `tools/train_nnue_gpu.py` へ供給されます。`.sdata` の統計・件数確認には `./build/shidare_sdata_tool --inspect <file.sdata>` を使用できます。

### ネイティブ自己対局と PyTorch GPU 学習（NNUE v3/v4）

大規模な NNUE v3/v4 モデルの生成・学習には、C++ ネイティブ高速データ生成器 `shidare_datagen`（バイナリ `.sdata` 形式）および PyTorch CUDA 学習スクリプト `tools/train_nnue_gpu.py`（C++ 共有ライブラリ `libshidare_sdata.so` 連携・仮想ファクタライザ・SWA 対応）を使用できます。

```sh
# 1. PyTorch CUDA 学習用仮想環境をセットアップ（.venv-gpu）。
#    tools/requirements-gpu.txt の版と SHA-256 に一致するものだけを入れる。版の更新は --lock で作り直す
bash tools/setup_gpu_venv.sh

# 2. Shidare 自身によるマルチスレッド自己対局データの生成（.sdata）
./build-avx2/shidare_datagen \
  --output work/experiments/strength/selfplay.sdata \
  --eval-file /absolute/path/to/model.nnue \
  --positions 2000000 --threads 8 --nodes 8000 --depth 16 \
  --min-random-plies 2 --max-random-plies 5 --min-record-ply 14 \
  --random-move-prob 0.16 --opening-eval-limit 500 --record-prob 0.70

# 3. GPU での NNUE v3/v4 学習（SHIDNN01 v3/v4 出力）
.venv-gpu/bin/python tools/train_nnue_gpu.py \
  --data work/experiments/strength/selfplay.sdata \
  --output work/experiments/strength/shidare_v3_512.nnue \
  --l1-half 512 --l2 32 --activation pairwise --no-kzone \
  --epochs 5 --warmup-epochs 0 --batch-size 16384 \
  --lr 2.5e-3 --spec-lr 1.5e-3 --spec-eps 8e-7 --spec-wd 0.025 \
  --eval-weight 0.88 --cp-loss-weight 0.08 --loss-type bce --swa-epochs 4
```

`shidare_datagen` は `--usi-teacher /absolute/path/to/engine` を指定することで外部 USI 教師による初期データ生成にも対応します。全オプション（判定勝ち・判定引き分けの閾値、`--usi-depth` など）は `shidare_datagen --help` で確認できます。外部で作った教師データ（JSONL）は `shidare_sdata_tool --convert-jsonl`（または互換の `shidare_datagen --convert-jsonl`）で `.sdata` に変換できます。`score_cp` と `wdl`（1=勝ち、0.5=引き分け、0=負け）は同じ視点の値として扱い、`"perspective": "black"` なら後手番の局面で両方を手番側の視点に直します。Retrace TD(λ) のターゲット学習には `tools/build_td_sidecars.py` で `.td.i16` サイドカーを作成し、`train_nnue_gpu.py --td-sidecars ... --td-blend ...` で読み込みます。また `train_nnue_gpu.py` は `--resume` によるアーキテクチャ検証付きファインチューニングや `--activation screlu` / `--l2 64` による v4 モデル出力にも対応しています。学習の設定と入力（`.sdata`、`.td.i16`、`libshidare_sdata.so`、`--resume` のチェックポイント、学習コード）の SHA-256 は `<output>.manifest.json` に固定され、同じ出力先へ異なる設定で学習し直すには新しい出力先か `--force` が必要です。SHIDNN01 v3/v4 の量子化・書き出しは PyTorch に依存しない `tools/shidare_tools/nnue/format.py`、`.sdata` ローダーの結合は `tools/shidare_tools/sdata.py` にあり、テストはこれらで書き出したモデルをエンジンに読ませて評価値を照合します。

教師には情報出力の間隔を0に設定し、短い探索でも評価値を採取します。初期化失敗や定跡使用を検出した場合は停止します。各分割の生成中はその分割の局面をメモリに保持するため、`--games` を小さくして `--shards` を増やすことでメモリを抑えられます。局面数やネットワーク幅の増加だけでは棋力向上を保証しません。

### 教師の多様性と学習の汎化を改善する

次は中盤以降にも変化を入れ、教師探索の深さと評価範囲を指定する例です。`--multipv` を増やすと同じノード数での探索が浅くなるため、ノード数と実際に採用した深さの分布を合わせて確認してください。

```sh
python tools/generate_teacher_batch.py \
  --engine /absolute/path/to/teacher --referee build/shidare_match_referee \
  --option EvalDir=/absolute/path/to/eval \
  --shards 16 --games 32 --workers 4 --nodes 20000 --plies 192 \
  --random-plies 12 --multipv 4 --exploration-rate 0.25 --exploration-margin 120 \
  --random-move-rate 0.03 --min-depth 4 --max-score 2500 --skip-capture-targets \
  --seed 81000 --output work/experiments/strength/teacher-diverse
```

`--exploration-rate` は、同一深さで確定評価が揃ったMultiPV候補のうち、最良値との差が `--exploration-margin` 以内の手を選ぶ確率です。`--random-move-rate` は、それに先立って任意の合法手を選ぶ確率で、不利な局面や立て直しの局面を増やすために使います。採取する評価は探索で得た最良手の値です。`--skip-capture-targets` は最良手が駒取り・成りの局面を除きますが、王手や全ての戦術的局面を除くものではありません。各分割の報告には、除外理由、採用した評価値・深さの分布、探索による変化とランダムな手の数が残ります。

`--sample-every 2` など偶数間隔で同じ手番だけを採らないよう、採取開始位置を対局ごとに変えます。間隔数と同じ対局数のブロック内で全ての開始位置を使い、その順序は乱数種から再現可能に決まります。着手選択の乱数には影響しません。間隔1では従来どおり全局面が採取対象です。報告の `sampling.game_offsets` と手番別の採取・採用・除外件数で確認できます。品質フィルターや早い終局による先後の件数差は残るため、学習・検証の両方で手番と評価値帯の分布も確認してください。生成器の修正前に作ったデータは変わらず、再生成には新しい出力先が必要です。

NNUE v3/v4 の学習（`tools/train_nnue_gpu.py`）は既定で仮想ファクタライザ（玉位置に依存しない `FT_base`、玉相対位置 `FT_krel`、玉領域 `FT_kzone`、自玉バイアス `FT_king`）を `HalfKA_hm` 固有の `FT_spec` と合成して学習し、書き出し時に単一の `SHIDNN01` v3/v4 重みへ厳密に畳み込みます。学習時だけ共通特徴を加え、出力時に既存の特徴へ合成する手法は [Stockfish の NNUE 解説](https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md#feature-factorization) を参考にしています。実行時のファイル形式・特徴数・探索処理は変わりません。

主損失は WDL ターゲット（探索評価 `sigmoid(score_cp/600)` と勝敗 `wdl` の加重平均）に対する BCE（`--loss-type bce`、`wdl_mse` / `sf25` も選択可）に Huber CP アンカー（`--cp-loss-weight`）を組み合わせます。検証損失が最小のエポックを自動保存し、`--swa-epochs` で上位チェックポイントの重み平均（SWA）、`--patience` で早期打ち切りを行います。`--no-factorizer`・`--no-kzone` で仮想ファクタライザを外した比較もできます。

最終評価用の対局・教師局面は、モデル選択用の検証データと別に確保します。次のツールはエンジン自身の静的評価を測り、`--exclude` に渡した学習・検証用 JSONL と同じ対局 ID、同一局面、左右反転局面を除外します。`--eval-file` を省略すると既定評価との比較になります。

```sh
python tools/score_teacher.py \
  --eval-file work/experiments/strength/candidate256.nnue \
  --data work/experiments/strength/test-games/shard-*.jsonl \
  --exclude work/experiments/strength/teacher-diverse/shard-*.jsonl \
  --output work/experiments/strength/candidate256-test.json
```

### 敗局と探索中の評価局面を調べる

`analyze_losses.py` は保存済み比較対局の敗局を再生し、候補の各着手を外部教師で調べます。教師が推奨した手と実際の手をそれぞれ盤上で指した後、同じ完了深さの探索で比較します。駒打ちの `searchmoves` 制限を扱えない教師にも対応するためです。最初の300 CP以上の損失などを抽出し、`regressions.json` にまとめます。駒損・玉の危険などの分類は教師PVからの推測で、原因の証明ではありません。元の手順、比較深さ、得られなかった評価、再開用のチェックサムも保存します。

```sh
python tools/analyze_losses.py \
  --matches work/experiments/strength/match --teacher /absolute/path/to/teacher \
  --option EvalDir=/absolute/path/to/eval --nodes 100000 --compare-nodes 200000 \
  --workers 4 --output work/experiments/strength/loss-analysis

python tools/ablate_search.py \
  --positions work/experiments/strength/loss-analysis/regressions.json \
  --engine build/shidare --eval-file work/experiments/strength/candidate64.nnue \
  --teacher /absolute/path/to/teacher --teacher-option EvalDir=/absolute/path/to/eval \
  --nodes 30000 --workers 4 --output work/experiments/strength/ablations
```

`UseReverseFutility`、`UseNullMove`、`UseQsearchPruning` は既定で有効です。実験では個別に無効化でき、設定の変更時は置換表と探索履歴を消去します。`ablate_search.py` は候補ごと・局面ごとに新しいプロセスで探索します。敗局から選んだ回帰集は原因調査用なので、採用判定には別の開始局面の対局を使ってください。

診断用USIコマンド `eval qsearch nodes 100000 maxply 12` は、実際の静止探索のPV・末端SFEN・評価・完了状態をJSONで返します。深さやノード上限への到達、王手中の末端、終局、PVと評価の不一致などは不完了になります。`eval sample nodes 3000 limit 4 seed 2026` は通常探索中に評価した局面を抽出し、null moveの経路を除き、合法手順の再生を確認します。通常対局ではこれらの収集処理を行いません。

`generate_leaf_teacher.py` は末端を強い教師で改めて評価し、Black視点の新しいラベルを作ります。次は保存済み対局の根局面から実際の探索中の局面を4個ずつ採取する例です。既存教師を静止探索の末端へ変換するだけなら、`--matches` 以下を `--data ...jsonl` に置き換え、`--sample-leaves` を省略します。

```sh
python tools/generate_leaf_teacher.py \
  --engine build/shidare --eval-file work/experiments/strength/candidate64.nnue \
  --teacher /absolute/path/to/teacher --teacher-option EvalDir=/absolute/path/to/eval \
  --matches work/experiments/strength/match --match-positions roots \
  --sample-leaves 4 --sample-nodes 3000 --nodes 20000 --max-score 6000 \
  --exclude work/experiments/strength/reserved-test.jsonl \
  --workers 4 --output work/experiments/strength/leaf-teacher

./build/shidare_sdata_tool \
  --convert-jsonl work/experiments/strength/leaf-teacher/data.jsonl \
  --output work/experiments/strength/leaf-dataset.sdata
```

教師生成は SQLite のチェックサム付きキャッシュ（`ResultCache`）から再開でき、各末端までの手順を審判で検証します。派生局面は元の `source_game` を維持し、対局データの先後交換は同じ開始局面ファミリーにまとめます。`--exclude` は対局 ID・同一局面・反転局面を、元局面と末端の両方で除外します。最終評価用の教師も別に変換し、変換後の重複が学習データにないことを `score_teacher.py --exclude` で再確認してください。

### 外部比較用の開始局面を作る

教師のMultiPVから評価差の小さい手を選んで変化を作り、最後に評価の偏りを確認します。調整を始める前に乱数種・条件・開始局面を固定してください。

```sh
python tools/generate_openings.py \
  --engine /absolute/path/to/teacher --referee build/shidare_match_referee \
  --option EvalDir=/absolute/path/to/eval \
  --count 1000 --nodes 10000 --multipv 4 --margin 100 --max-score 150 \
  --min-plies 12 --max-plies 24 --seed 91000 \
  --output work/experiments/strength/holdout.json
```

これは教師が選ぶ戦型に偏りがある局面集で、戦型間の独立性や外部レーティングを保証するものではありません。選択には同じ深さの全候補が揃った確定評価だけを使い、詰み・終局・重複局面を除きます。最終判定には別の戦型・持ち時間でも確認してください。

合法手生成は、外部 USI エンジンの診断コマンド `moves` と独立に照合できます。教師JSONLを `--data` に渡し、不一致があれば両者だけに存在する手を保存します。千日手や入玉などの終局判定を独立検証するツールではありません。

```sh
python tools/compare_legal_moves.py \
  --engine /absolute/path/to/usi-engine --option EvalDir=/absolute/path/to/eval \
  --referee build/shidare_match_referee \
  --data work/experiments/strength/teacher-run1/shard-*.jsonl \
  --output work/experiments/strength/legal-move-audit.json
```

### 対局条件を指定する

`match_search.py` は同じ開始局面で候補の先後を交換し、2局を1組として比較します。定跡・ponder・棋力制限を無効にし、MultiPV=1、入玉ルール=CSARule24で実行します。`--threads` は両エンジンに同じ値を適用します。

次は同じ実行ファイルの「NNUE 候補」と「既定 HCE」を比較する例です。ソース変更の比較では `--baseline` を変更前に保存した実行ファイルに置き換え、評価を同条件に揃えてください。HCE 調整候補を比べる場合は `--engine-option EvalFile=...` を `--engine-option EvalWeights=work/experiments/strength/pilot.weights` に置き換えます。

固定ノード数で、探索・評価の選択を比較します。

```sh
python tools/match_search.py \
  --engine build/shidare --baseline build/shidare \
  --engine-option EvalFile=work/experiments/strength/pilot.nnue \
  --openings tests/fixtures/search_openings.json \
  --nodes 10000 50000 --threads 1 4 --workers 1 --max-plies 320 \
  --output work/experiments/strength/match-nodes
python tools/validate_matches.py --output work/experiments/strength/match-nodes
```

固定時間では、実装速度も含めて比較します。

```sh
python tools/match_search.py \
  --engine build/shidare --baseline build/shidare \
  --engine-option EvalFile=work/experiments/strength/pilot.nnue \
  --openings tests/fixtures/search_openings.json \
  --movetime 100 1000 --threads 1 4 --workers 1 --clock-tolerance-ms 20 \
  --output work/experiments/strength/match-time
python tools/validate_matches.py --output work/experiments/strength/match-time
```

持ち時間を実測して減算する対局では、時間配分も比較できます。次は各側10秒、1手ごとに100ミリ秒加算です。秒読みを使う場合は `--byoyomi 1000` などを追加します。

```sh
python tools/match_search.py \
  --engine build/shidare --baseline build/shidare \
  --engine-option EvalFile=work/experiments/strength/pilot.nnue \
  --openings tests/fixtures/search_openings.json \
  --time-control 10000+100 --threads 1 4 --workers 1 --clock-tolerance-ms 20 \
  --output work/experiments/strength/match-clock
python tools/validate_matches.py --output work/experiments/strength/match-clock
```

`--workers` は同時進行する対局ペア数で、既定は8です。時間比較では他プロセスの負荷を抑え、まず1を推奨します。実測時間にはコマンド送受信の費用を含み、許容超過は `--clock-tolerance-ms`（既定100ミリ秒）として記録します。時間切れ・異常終了・違法手・投了は負けとして保存されます。

外部相手は `--baseline /absolute/path/to/teacher --baseline-option EvalDir=/absolute/path/to/eval` などで指定します。`EvalDir` 内の `.bin`・`.nnue`・`.onnx` ファイルもハッシュを保存し、モデルの変更を検出します。時間比較では相手の `MinimumThinkingTime`・`NetworkDelay` なども確認し、USIで公開される範囲内の値を設定してください。範囲外の値は黙って丸めずエラーにします。

各出力ディレクトリに `manifest.json`、`openings.json`、個別の `games/*.json`、`summary.json` が残ります。モデルを含む入力ハッシュと設定が一致する場合は、同じコマンドで未実施の対局を再開できます。条件や候補を変更したときは新しい出力先を使ってください。`validate_matches.py` は棋譜、先後、時計、終局理由、集計を再検証し `validation.json` を作ります。ただし検証器も Shidare の局面実装を使用しており、独立したルール実装との照合ではありません。

## Holdout と SPRT

同梱の `tests/fixtures/search_openings.json` は手書きの小規模な開発用局面集です。`development` と `startpos` を分けて集計し、独立した棋力検証用 holdout とは扱いません。最終比較では学習・調整に使っていない開始局面を十分な数用意し、次の構造で `work/experiments/strength/holdout.json` などに保存します。

```json
{"schema_version":1,"openings":[{"id":"heldout_0001","group":"holdout","moves":["7g7f","3c3d"]}]}
```

これは形式の例で、1局面での検定は不十分です。`id` を一意にし、実際の独立した開始局面群に置き換え、並び順も事前に固定してください。学習後に好結果だった開始局面だけを選ぶと検証になりません。

```sh
python tools/match_search.py \
  --engine build/shidare --baseline build/shidare \
  --engine-option EvalFile=work/experiments/strength/pilot.nnue \
  --openings work/experiments/strength/holdout.json \
  --time-control 10000+100 --threads 4 --workers 1 --clock-tolerance-ms 20 \
  --sprt 0 5 --sprt-group holdout --sprt-min-pairs 20 \
  --sprt-alpha 0.05 --sprt-beta 0.05 \
  --output work/experiments/strength/match-sprt
python tools/validate_matches.py --output work/experiments/strength/match-sprt
```

SPRT は先後2局の5種類の結果を観測単位とする、正則化した一般化尤度比による検定です。`--sprt 0 5` は対比較相手の Elo 差0と5を仮説として指定するもので、外部レーティングの測定値ではありません。既定の誤り率目標は各5%で、有限標本での厳密な保証ではありません。事前に決めたペアのバッチごとに判定し、局面を使い切っても境界に達しなければ `inconclusive` と記録します。動作だけを同梱局面集で試す場合は `--sprt-group development` を指定できますが、棋力の採用判定には使わないでください。

`summary.json` の勝率・ペア単位の bootstrap 95%区間は記述的な集計で、途中の結果を見て任意停止するための逐次信頼区間ではありません。関連する戦型間の相関、複数条件を試す影響にも留意してください。`--max-plies`（既定320、開始局面までの手数も含む）での打切りは人工的な引分けです。`terminal_reasons` に占める `runner_ply_cap` の割合を確認し、必要なら上限を変えた別実験を行います。

## 探索設計

通常探索は、反復深化・PVS・段階拡張型 aspiration window・SEE・静止探索・null move pruning（適応削減および深部検証）・LMR・王手延長・IIR・Singular Extension / Multi-Cut・ProbCut・Razoring・LMP・Futility / History / SEE 枝刈りを組み合わせています。reverse futility pruning は、王手されていない非PVノードの残り深さ1～7で静的評価がβを十分上回る場合に探索を省きます（余裕は `90 + 115 × 残り深さ - 60 × improving` CP、詰み・入玉などの確定スコア付近には適用しません）。これらは選択的探索のヒューリスティックであり、全幅探索との一致を保証するものではありません。

置換表はロックレス XOR 方式の 64 バイト整列クラスタで構成され、通常ノードでは盤面・持駒・手番・ルール（および引き分け手数上限付近の手数）に基づく位置キーで合流局面を再利用します。履歴中に千日手候補が現れた局面や探索中に反復を検出した経路では履歴込みキー・保存抑止に切り替えることで千日手・連続王手の千日手の誤判定を防ぎます。

3〜51手詰の25,000題を使った検証は[詰み探索の王手順序の学習](docs/dev/tsume_ordering.md)、自己対局による NNUE 候補の対局成績は[実戦終盤の強化実験](docs/dev/endgame_51.md)にまとめています。

並列探索では、通常の単一 PV 探索に深さスタッガリングを用いた Lazy SMP を採用し、複数スレッドがロックレス置換表を共有して独立に反復深化します（MultiPV・反駁手順表示・棋力制限などでは従来のルート並列探索を使用します）。補助スレッドは主スレッドと同じ根の探索部品（手の並べ替え・aspiration window・根での LMR と再探索）を使います。手生成は置換表の手→得な駒取り・成り→静かな手→損な駒取りの段階的生成と部分選択を行い、キラー手・カウンター手・2手先読みの continuation / followup history・capture history で並べ替えます。評価関数は既定 HCE の静的評価キャッシュをワーカーごとに保持し、持ち時間対局では状態空間カルマンフィルタ（`UseStateSpaceTime`）と進行度に応じた残り手数見積もり・最善手の安定性・評価下落・ルート手ノード比率・強制手／詰み確定の早期終了を組み合わせて目標時間を調整します。反復の途中で時間が来たときは、その反復で最善手を上回ると確かめた手があれば、それを指します。

詰み探索（`go mate`）は、性質の違う 2 つの探索を同時に動かし、先に出た結論を使います。

| 探索 | 調べ方 | 得意・不得意 |
| --- | --- | --- |
| 反復深化の探索（`TsumeSearch`） | 深さを 1、3、5… と延ばしながら、全部の王手と応手を調べる | 短い問題はすぐ解ける。調べるのは 63 手までで、長手数の問題は時間内に調べきれない。「何手かけても詰まない」ことは、王手が尽きる局面でしか確かめられない |
| 証明数探索（`TsumeDfpnSearch`、df-pn） | 結論に近い手から調べる | 長手数の詰み（最大 4095 手まで）と、王手が続くだけで詰まない局面の不詰を確かめられる。盤の空いた、合駒の多い局面は遅いことがある |

どちらの結論も「最短の手数の詰み」か「不詰」なので、食い違いません。同じ手数の詰みが複数あるときに手順が実行のたびに変わらないよう、証明数探索が先に手順を出しても、開始から 0.5 秒までは反復深化の探索の結論を待ちます（短い問題は、いつも反復深化の探索の手順になります）。証明数探索は、まず手数を限らずに詰みか不詰かを調べ、詰みが見つかったら、それより 2 手短い手数では詰まないことを確かめて最短の手数を決めます。詰みの結論は、盤面と「その証明に要る攻方の持駒（証明駒）」で覚え、盤面が同じで攻方の持駒がそれ以上ある局面にも使います。独自拡張の `go tsume` と、ライブラリとしての `TsumeSearch` は、反復深化の探索だけを使います。

証明数探索は [ShogiBoardQ](https://github.com/hnakada123/ShogiBoardQ) の `TsumeProofNumberSearch` を移植したものです（移植の時点で、同じ局面の結果と調べる局面の数が移植元と一致することを確かめています）。

### ソースの構成

| ファイル | 内容 |
| --- | --- |
| `src/usi_protocol.cpp`、`src/usi_options.cpp`、`src/usi_controller.cpp`、`src/usi_format.cpp`、`src/usi_engine.cpp` | USI トークン解析・宣言的オプション定義・実行制御/メモリ予算管理・出力整形・コマンドディスパッチ |
| `src/search.cpp`、`src/search_root.cpp`、`src/search_reporter.cpp`、`src/search_worker.cpp`、`src/search_diagnostics.cpp` | 通常探索の入口 `Search`、ルート探索（aspiration / PVS / MultiPV / Lazy SMP）、進捗通知、ノード探索（negamax / 静止探索）、独立診断探索 |
| `src/search_eval.cpp`、`src/nnue.cpp`、`src/nnue_io.cpp`、`src/nnue_state.cpp`、`src/nnue_kernels_generic.cpp`、`src/nnue_kernels_avx2.cpp`、`src/evaluation.cpp` | 探索中の静的評価、SHIDNN01 v3/v4 NNUE（推論・バイナリ I/O・遅延差分スタック＋Finny キャッシュ・実行時に選ぶ計算カーネル）、HCE 評価 |
| `src/position.cpp`、`src/attacks.cpp`、`src/movegen.cpp`、`src/rules.cpp`、`src/notation.cpp`、`src/search_see.cpp` | 盤面・128-bit ビットボード・利き（Magic Bitboard）・指し手生成・千日手/入玉判定・SFEN/USI 表記・SEE |
| `src/tsume.cpp` | 詰み探索のうち、反復深化の探索 `TsumeSearch`（64B 整列 4-way 置換表、並列探索、手順復元） |
| `src/tsume_dfpn.cpp`、`src/tsume_dfpn_core.cpp`、`src/tsume_line_resolver.cpp`、`src/tsume_proof_types.h`、`src/tsume_proof_table.cpp`、`src/tsume_proof_store.cpp`、`src/tsume_parallel_dfpn.cpp` | 証明数探索 `TsumeDfpnSearch`・最短手順復元・ドメイン値型・共通チェインストア基盤の優越結論表・シャード並列結論ストア・常駐並列 df-pn |
| `src/tsume_session.cpp`、`src/tsume_solver.cpp` | 攻方・玉方両対応の二刀流詰み探索セッション管理と公開 `solve_tsume` API・プール生成ファクトリ |

単一スレッドの `bench` はノード数まで決定的です。ただし、同じ点数の手の並び順は C++ 標準ライブラリの `std::sort` の実装で変わるので、ノード数や評価値まで一致するのは、同じ標準ライブラリ（Linux の GCC の libstdc++、macOS の Apple clang の libc++、Windows の MSVC など）でビルドした実行ファイルどうしです（avx2 版と portable 版は一致します）。探索の構造を変えるときは、`bench depth 10` などのノード数が変わらないことを確かめると、意図しない挙動の変化を検出できます。

## ライセンス

Shidare のソースコードは GNU General Public License v3.0 で公開しています（[LICENSE](LICENSE)）。配布 ZIP にも同じ LICENSE を同梱します。定跡の出典と配布条件は [book/README.md](book/README.md) と [book/NOTICE.txt](book/NOTICE.txt) に従います（同梱の自己生成定跡は Shidare の GPL-3.0 LICENSE の下で再配布されます）。
