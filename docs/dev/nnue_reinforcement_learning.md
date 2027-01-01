# Shidare NNUE 強化学習・自己対局開発記録（Gen 0〜Gen 2A）

本書は、Shidare における NNUE 評価関数アーキテクチャの刷新、ネイティブ自己対局データ生成パイプラインの構築、PyTorch CUDA による世代別強化学習（Gen 0 → Gen 1A → Gen 1B → Gen 2A、累計 3,535 万局面）、および実験・検証から得られた知見をまとめた開発ドキュメントです。

---

## 1. 全体アーキテクチャと実行環境

### 1.1 強化学習ループの全体像

```mermaid
flowchart LR
    A["現世代エンジン + NNUE"] -->|"shidare_datagen (C++ マルチスレッド自己対局)"| B[".sdata バイナリ局面データ (112B/局面)"]
    B -->|"libshidare_sdata.so (C++ 高速ローダー + 鏡像拡張)"| C["tools/train_nnue_gpu.py (PyTorch CUDA + Factorizer + SWA)"]
    C -->|"SHIDNN01 v3 量子化エクスポート"| D["次世代 .nnue モデル"]
    D -->|"tools/match_search.py (64局先後入替ペア対局)"| E["tools/validate_matches.py (全棋譜合法手監査)"]
    E -->|"採用判定 (勝率・信頼区間・外部基準)"| A
```

### 1.2 検証・学習環境
- **CPU**: AMD Ryzen 7 2700X（8 コア / 16 スレッド, AVX2 / FMA / BMI2 対応）
- **GPU**: NVIDIA GeForce GTX 1060 6GB（CUDA 12.4 / `.venv-gpu/`）
- **RAM**: 31 GiB
- **ビルド構成**（どれも CMake の出力だけを置くので、いつ削除・再構成してもよい）:
  - `build-avx2/`（`-DSHIDARE_ARCH=avx2`）: 本番・データ生成・ベンチマーク用
  - `build/`（`-DSHIDARE_ARCH=portable`）: 汎用 CPU 互換検証用
  - `build-release-avx2/`・`build-release-portable/`（`-DSHIDARE_STATIC=ON`）: 配布 ZIP 用（§8 ステップ 4）
- **成果物の置き場所**（`work/` は Git 管理外で GitHub にも上がらない。作り直せないので消さず、別途バックアップする）:
  - `work/training/`: 自己対局データ（`.sdata`）、各世代・各実験のモデル（`shidare_v3_*.nnue`）、ゲート対局の記録（`gate_*`・`confirm_*`・`final_*`）
  - `work/models/`: 採用したモデル（現在は `shidare_v3_contrastive_512.nnue`。以前の `shidare_v3_attack_512.nnue`・`shidare_v3_distill_512.nnue`・`shidare_v3_gen2b_td35_512.nnue` と `shidare_v3_gen2a_final_512.nnue` も併存）。1 ファイル 100 MB を超えて Git に入らないので、GitHub のモデル用リリース（プレリリース。現在はタグ `nnue-contrastive`、旧版 `nnue-attack`・`nnue-distill`・`nnue-gen2b-td35`・`nnue-gen2a-final`）にも置き、名前と SHA-256 を `tools/nnue_models.json` に記録している。clone しただけの PC では `tools/fetch_model.py` で取得する（§8 ステップ 4）
  - `work/experiments/`: 診断・検証の実験記録（`diagnostic-next/`・`learning-next/`・`strength-*/`・`midgame-verify/`・`gen2b-today/`）
  - `work/release/`: 配布 ZIP と SHA256SUMS（§8 ステップ 4）。`v1.0.0`・`v1.0.1` は Gen 2A 最終モデルを同梱（`v1.0.1` から Windows / macOS 対応）、`v1.0.2` は Gen 2B-TD35 モデルを同梱（2026-12-07 に Linux 版を先行公開、Windows / macOS 版は後日追加予定）、`v1.0.7` は蒸留モデル `shidare_v3_distill_512` を同梱、`v1.0.8` は `shidare_v3_attack_512` を同梱、`v1.0.9` からは `shidare_v3_contrastive_512` を同梱。`v1.0.0` 差し替え前の ZIP は `work/release/superseded-v1.0.0/` に残している
  - `.venv-gpu/`: GPU 学習用の Python 環境（`tools/setup_gpu_venv.sh` が作成）
  - 2026-12-03 に `build/` から移動したため、それ以前の実験記録 JSON が指す学習ファイルは、現在の `work/training/` で同名のファイルを参照する

---

## 2. NNUE アーキテクチャ（`SHIDNN01` v3 / v4）

実装ファイル: `src/nnue.h`, `src/nnue.cpp`

### 2.1 特徴量表現（`HalfKA_hm`）
- **自玉バケット（水平鏡像付き）**: 盤上 9×9 の自玉位置を先後視点正規化（後手は 180 度回転）し、左半面（`col < 4`）にある場合は盤面全体を左右反転（`col -> 8 - col`）することで、自玉位置を **45 バケット（9段 × 5筋）＋玉なし 1 バケット = 46 バケット** に圧縮しています。
- **1 玉バケットあたりの特徴量数（2,263 次元）**:
  - 盤上駒: 27 プレーン × 81 マス = 2,187（自駒 13 種＋敵駒 13 種＋敵玉 1 種。自玉はバケット側で表現）
  - 持駒: 先後各 38 スロット（歩18・香4・桂4・銀4・金4・角2・飛2）× 2 = 76
- **総特徴量数**: `46 × 2,263 = 104,098`（片視点あたり）

### 2.2 ネットワーク構造と推論最適化
- **標準採用構成（`SHIDNN01` v3）**:
  - 入力特徴変換層（FT）: `104,098 → l1_half=512`（int16 量子化、視点ごと）＋ PSQT ブランチ（8 出力バケット）
  - 活性化関数: **Pairwise 乗算**（v3、`512 → 256` / 視点、計 512 次元）または **SCReLU**（v4、`l1_half` 出力）
  - 隠れ層: `512 → l2=32 → 32 → 1` × **8 出力バケット**（盤上駒数ベースの進行度で切替）
- **高速化手法**:
  - **差分アキュムレータ更新**: 指し手・戻し手ごとに変化した駒特徴のみを `int16` 加減算
  - **Finny キャッシュ**: 自玉移動時の再計算コストを抑えるため、42 エントリのキャッシュから差分のみ適用
  - **AVX2 SIMD NNZ（Non-Zero）カーネル**: 活性化後の非ゼロブロックをビットマスク抽出し、疎積和（`vpmaddwd` 等）で高速計算。x86-64 のビルドにはいつも入り（`src/nnue_kernels_avx2.cpp`）、使うかどうかは実行時に CPU を見て決める。AVX2 のない CPU では同じ値を返す汎用版（`src/nnue_kernels_generic.cpp`）を使う

---

## 3. データ形式と自己対局データ生成

実装ファイル: `src/sdata.h`（レコード形式と特徴量の復元）, `src/sdata_encode.h`（局面からの作成）, `src/nnue_features.h`（エンジンと共有する特徴量定義）, `tools/native/datagen.cpp`, `tools/native/sdata_loader.cpp`

### 3.1 `.sdata` バイナリ形式（112 バイト固定長）
`SdataRecord` はパディングなしの 112 バイト固定長構造体で、すべての評価値・勝敗ラベルは**手番側（side-to-move）視点**で統一されています。

| フィールド | 型 | 内容 |
|---|---|---|
| `pieces[40]` | `uint16_t[40]` | 盤上駒 `(sq << 5) \| code`（最大 40 駒） |
| `hands[2][7]` | `uint8_t[2][7]` | 先後の持駒枚数（歩〜飛） |
| `king_sq[2]` | `int8_t[2]` | 先後玉のマス番号（不在時 `-1`） |
| `piece_count`, `stm`, `wdl`, `bucket` | `uint8_t × 4` | 盤上駒数、手番、勝敗（`0=負/1=分/2=勝`）、出力バケット（`0..7`） |
| `score_cp` | `int16_t` | 探索評価値（手番視点・cp） |
| `ply` | `uint16_t` | 対局手数 |
| `game_id` | `uint64_t` | 対局固有 ID（訓練／検証分割時の同一対局リーク防止に使用） |

ファイルにヘッダーはなく、記録を並べただけです。そのため `--append` での追記や、分割ファイルの単純な連結がそのまま使えます。形式の取り違えや破損は読み込み時に検出します。`libshidare_sdata.so` の `sdata_open` は、次のいずれかに当たるファイルが 1 つでもあると全体を開かず、理由を `sdata_last_error()` に残します（Python 側の `tools/shidare_tools/sdata.py` はその理由を `SdataError` として送出します）。

- 開けない
- 大きさが 112 バイトの倍数でない
- 値域外の欄（盤上駒数 > 40、手番 > 1、勝敗 > 2、バケット > 7、玉の位置）を持つ記録がある

`shidare_datagen --append` も、既存ファイルの大きさが 112 バイトの倍数でなければ追記しません。

### 3.2 `shidare_datagen` の設計とデータ汚染対策
ネイティブ C++ 自己対局生成器 `shidare_datagen` では、各ワーカースレッドが独立した置換表（4〜8 MB）と探索器を保持し、プロセス起動オーバーヘッドなしで大量の自己対局を並列生成します。

初期データ生成の分析から、以下の**非汚染フィルタ設定**が評価精度に大きく寄与することを確認しました（Gen 2A で全面適用）：
- **開局の多様化と極端局面の除外**: `--min-random-plies 2 --max-random-plies 5` でランダム開局しつつ、`--opening-eval-limit 500` で開局直後に大差がついた対局を棄却
- **中盤の探索ゆらぎ**: `--random-move-prob 0.16` により一定確率で探索ゆらぎを挿入（ゆらぎ手自体は記録対象外としてラベル汚染を防止）
- **序盤ノイズの除外と間引き**: `--min-record-ply 14`・`--record-prob 0.70` で序盤偏重と同一対局内の強相関を軽減
- **終盤・詰み帯の安定化**: `--score-limit 3500`・`--adjudicate-cp 2500`・`--adjudicate-count 5` で決定的な終局を早期裁定

---

## 4. GPU 学習パイプライン

実装ファイル: `tools/train_nnue_gpu.py`（学習の段取り）, `tools/nnue_v3_model.py`（PyTorch のモデルと書き出し用の畳み込み）, `tools/shidare_tools/nnue_v3.py`（PyTorch に依存しない量子化と SHIDNN01 v3/v4 の書き出し）, `tools/shidare_tools/sdata.py`（`libshidare_sdata.so` の ctypes 結合）, `tools/setup_gpu_venv.sh`（`.venv-gpu/` に Python 3.12 + PyTorch 2.6.0 / CUDA 12.4 の環境を、ハッシュ固定の `tools/requirements-gpu.txt` から作る。uv がなければ `tools/requirements-uv.txt` の版を PyPI から `work/tools/` に入れる）

### 4.1 仮想 Factorizer と正則化設計
`HalfKA_hm` の 104,098 特徴量を直接学習すると出現頻度の低い玉位置・駒配置で過学習しやすいため、学習時のみ入力特徴変換層を以下の合成和として表現し、エクスポート時に 1 枚の `int16` 重みテーブルへ畳み込みます：

$$W_{\text{export}}(k, p) = W_{\text{base}}(p) + W_{\text{krel}}(\Delta(k, p)) + W_{\text{king}}(k) + W_{\text{spec}}(k, p)$$

- `FT_base`: 玉位置に依存しない駒・持駒の基本重み
- `FT_krel`: 自玉との相対座標（9×9 差分）ベースの重み（`--krel-wd 0.08`）
- `FT_king`: 自玉バケット固有バイアス
- `FT_spec`: `HalfKA_hm` 固有の残差重み（専用学習率 `--spec-lr 1.5e-3`、周波数減衰 `--spec-eps 8e-7`、`--spec-wd 0.025`、PSQT 勾配スケール `--spec-psqt-grad-scale 0.08`）
- `FT_kzone` は実験の結果 `--no-kzone` とした方が汎化・速度ともに良好だったため無効化しています。

### 4.2 損失関数・データ拡張・SWA
- **複合損失関数（Champion レシピ）**:
  - 主損失: 探索評価値のシグモイド確率と実戦勝敗（WDL）を `--eval-weight 0.88`（評価値 88% : 勝敗 12%）で混合した **BCE（Binary Cross-Entropy）**
  - 補助アンカー: `--cp-loss-weight 0.08` の Huber CP 損失で評価値スケールのドリフトを防止
- **訓練／検証分割**: `game_id` のハッシュにより **対局単位で 95% / 5% 分割**（同一対局の局面が訓練と検証に混ざるリークを完全排除）
- **データ拡張**: `libshidare_sdata.so` 側で 50% の確率による水平鏡像反転（`--mirror-prob 50`）をオンザフライ適用
- **SWA（Stochastic Weight Averaging）**: 検証損失上位 4 エポックの重みを平均化（`--swa-epochs 4`）し、単一エポックより低い検証損失・MAE を達成したモデルを量子化エクスポート（全採用モデルで `clipped_ft=0, clipped_fc=0`）

---

## 5. 世代別データセットと学習履歴（Gen 0 → Gen 2A）

### 5.1 構築した学習コーパス（累計 35,348,826 局面）

データセットはすべて `work/training/` にあります。

| 世代 | データセット名 | 局面数 | 主な生成条件・役割 |
|---|---|---:|---|
| Gen 0 | `gen0_bootstrap.sdata` | 2,000,000 | 初期ブートストラップ局面（外部エンジンの対局と評価値、1 手 2,000 ノード） |
| Gen 0 | `gen0_boot2_clean.sdata` | 3,348,826 | クリーン設定による第 2 段ブートストラップ（外部エンジンの対局と評価値、1 手 1,500 ノード） |
| Gen 0 | `gen0_boot3_d6.sdata` | 10,000,000 | 大規模初期基盤（外部エンジンの対局と評価値、深さ 6） |
| Gen 1A | `gen1a_selfplay.sdata` | 6,000,000 | Gen 0 512 NNUE を用いたネイティブ自己対局 |
| Gen 1B | `gen1b_selfplay.sdata` | 8,000,000 | Gen 1A `HalfKA_hm` NNUE を用いた強化自己対局 |
| **Gen 2A** | **`gen2a_deep8k.sdata`** | **6,000,000** | **Gen 1B 512 NNUE + 最終探索器による深探索 8,000 ノード・非汚染設定自己対局（172,821 局・227.3 pos/s・先勝 87,035 / 分 1,732 / 後勝 84,042）** |
| **合計** | **全 6 データセット結合** | **35,348,826** | **訓練 33,579,936 局面 / 検証 1,768,890 局面** |

**Gen 0 の出どころ**: Gen 0 の 3 ファイル（計 15,348,826 局面）は、`shidare_datagen --usi-teacher` で外部エンジンどうしを対局させ、その指し手・評価値・勝敗を記録したものです。Gen 1A 以降は、Shidare どうしの自己対局で作りました。Gen 0 は Gen 2A、Gen 2B-TD35、蒸留モデルの学習にも使っているので、公開している NNUE モデルはどれも外部エンジンの評価値と指し手の影響を受けています。

### 5.2 世代別モデル推移と監査済みゲート結果

すべての採用判定は `tools/match_search.py`（先後入替ペア対局）＋ `tools/validate_matches.py`（全棋譜合法手再生監査）で検証しました。表のモデルのファイルとゲート対局の記録は `work/training/` にあります（例: `gen1b_512` → `shidare_v3_gen1b_512.nnue`）。Gen 2A 最終モデルは `work/models/` にも置いています。

| 世代 | モデル | 学習局面数 | アーキテクチャ | 検証損失 / MAE (SWA) | クリップ (FT/FC) | ゲート結果（監査 PASS） |
|---|---|---:|---|---:|:---:|---|
| Gen 0 | `gen0d` | 2.00M | `l1=256`, Pairwise v3 | `0.6418` | 0 / 0 | vs HCE: **18-14-0** (56.2%, 32 局) |
| Gen 0 | `gen0_15m_512` | 15.35M | `l1=512`, Pairwise v3 | `0.5784` | 0 / 0 | vs 5M: **19-13-0** (59.4%, 32 局) |
| Gen 1A | `gen1a_512_realhalfka` | 21.35M | `l1=512`, `HalfKA_hm` | `0.5873` | 0 / 0 | vs Gen 0: **34-29-1** → **33-29-2** (64 局) |
| Gen 1B | `gen1b_512` | 29.35M | `l1=512`, `HalfKA_hm` | `0.5912` / `226.3 cp` | 0 / 0 | vs Gen 1A: **32-31-1** (50.8%, 64 局) |
| **Gen 2A 最終** | **`shidare_v3_gen2a_final_512`** | **35.35M** | **`l1=512`, `l2=32`, Pairwise v3, 8 buckets** | **`0.59199` / `215.9 cp`** | **0 / 0** | **vs Gen 1B: 37-26-1 (58.6%, +60 Elo, 64 局)** |

#### Gen 2A 最終学習の収束曲線（全 35.35M・5 エポック＋SWA-4・GTX 1060 約 66 分）
- Epoch 1: `train_loss=0.602110 (253.1 cp)` / `val_loss=0.594959 (229.1 cp)` (`42,766 pos/s`)
- Epoch 2: `train_loss=0.584878 (205.3 cp)` / `val_loss=0.594053 (225.7 cp)` (`42,914 pos/s`)
- Epoch 3: `train_loss=0.579933 (190.1 cp)` / `val_loss=0.592984 (221.0 cp)` (`42,941 pos/s`)
- Epoch 4: `train_loss=0.575784 (175.7 cp)` / `val_loss=0.592630 (217.8 cp)` (`42,698 pos/s`)
- Epoch 5: `train_loss=0.573201 (165.9 cp)` / `val_loss=0.592644 (217.4 cp)` (`42,140 pos/s`)
- **SWA-4 平均化**: **`val_loss=0.591993` / `val_mae=215.9 cp`**（過去最良・単一最良比 `-1.9 cp` 改善）

---

## 6. アブレーション実験と重要な知見

### 6.1 ネットワーク幅・活性化の比較
| 実験構成 | 変更点 | 検証損失 / MAE | NPS 影響 | ゲート結果 | 判定 |
|---|---|---:|---:|---|---|
| `l1=512, l2=32` (v3 Pairwise) | 標準採用 | `0.5912` / `226.3 cp` | 基準 | 基準 | **採用** |
| `l1=512, l2=64` (v4 Pairwise) | 第 2 層倍増 | `0.5913` / `226.7 cp` | `-2.3%` | 31-33-0 (-11 Elo) | 不採用 |
| `l1=768, l2=32` (v3 Pairwise) | FT 幅 1.5 倍 | `0.5904` / `224.1 cp` | `-21%` | 等時間 32-32-0 / 等ノード 28-36-0 | 不採用 |

- 現在のデータ規模（約 3,500 万局面）および GTX 1060 / Ryzen 7 2700X 環境では、**`l1_half=512, l2=32` Pairwise v3** が精度と探索速度（NPS）のバランスで最も優れていました。`l1_half=768` 以上への拡張はデータ量が 1 億局面規模へ達してから再評価するのが適切です。

### 6.2 学習データ配合・ファインチューニングの比較
Gen 2A データの活用方法について、以下の 4 方式を比較検証しました：

1. **過去自己対局を除外したクリーン単体学習（`boot2 + boot3_d6 + gen2a×2`）**:
   - ユニーク局面が 1,680 万へ半減し、Epoch 3 で早期過学習。Gen 1B 比 `30-34-0`（`-22 Elo`）、中盤相関係数も `0.717 → 0.627` へ悪化。
2. **全データ学習後に `boot2 + boot3_d6 + gen2a` へ低 LR 微調整**:
   - 構成比の 73% が浅探索ブートストラップへ偏るため、評価値相関こそ上がったものの実戦終盤力が低下し、Gen 1B 比 `26-38-0`・外部 50k vs 10k 基準も `12-20` へ後退。
3. **全データ学習後に上位自己対局のみ（`gen1b + gen2a`）へ低 LR 微調整**:
   - Gen 1B に対しては `42-20-2`（`+125 Elo`）と大きく勝ち越したものの、全データ結合版との直接対決で `28-33-3`（`-27 Elo`）、外部 50k vs 10k 基準でも `12-20` と全データ結合版（`15-17`）に劣後。
4. **全世代ユニーク局面（3,535 万局面）を 1× 均等結合し 5 エポック＋SWA-4 で一括学習（採用）**:
   - 稀少特徴量の汎化性能を保ったまま深探索 Gen 2A 600 万局面の高精度ラベルを吸収でき、`val_mae` が `226.3 → 215.9 cp` へ大幅改善。Gen 1B 比 **37-26-1（+60 Elo）** を達成。

> **教訓**: `HalfKA_hm` のような大規模疎特徴量空間（10 万次元超）では、古い世代の自己対局データを捨てたり一部データへ偏った微調整を行うと稀少特徴の忘却が起きやすい。**古いデータも含めた全ユニーク局面を広く保持しつつ、新しい深探索データを順次追加し、SWA で滑らかに収束させる**アプローチが最も安定して強くなります。

### 6.3 損失関数・探索との相互作用に関する知見
- **損失関数**: `sf25` 損失は `24-38-2`、過度な WDL 比率（`eval_w=0.72`）は `20-43-1` と大きく悪化。`bce` + `eval_w=0.88` + `cp_w=0.08` が一貫して最良でした。
- **探索側の整合性**: NNUE の精度向上に伴い、補正履歴（Correction History）を非正規化のまま複数テーブルで過加算する設計は外部対戦で過補正を引き起こしたため却下し、安定した Pawn / Non-Pawn 補正履歴と 4T Lazy SMP 投票クランプ（NNUE オフセット `40`）および YBWC 浅探索（`iteration_depth_ < 5`）決定性修正に確定しています。

---

## 7. 最終検証結果（Gen 2A 最終モデル）

### 7.1 アイドル CPU ベンチマーク（Hash 256 MB・`go movetime 2000`・3 局面平均）
| 構成 | スレッド | 平均 NPS | 平均探索深さ | 備考 |
|---|---:|---:|---:|---|
| 初期ベースライン（HCE） | 1T | 444,277 | 13.00 | 初期基準 |
| 最終 `portable`（Gen 2A NNUE） | 1T | 344,942 | 18.67 | 汎用 CPU 向け |
| **最終 `avx2`（Gen 2A NNUE）** | **1T** | **481,661** | **19.67** | **`portable` 比 1.40倍・初期 HCE 比 +6.67 手** |
| **最終 `avx2`（Gen 2A NNUE）** | **4T** | **1,873,398** | **20.67** | **3.89倍スケーリング（初期局面 2.05M NPS 超）** |

### 7.2 監査済み対局結果（完全未接触ホールドアウト）
- **vs 初期ベースライン（1T・100ms・64 局・監査 PASS）**: **63勝1敗0分（勝率 98.44%、+720 Elo、95%CI [95.3%, 100.0%]、pentanomial `[0, 0, 1, 0, 31]`）**
- **vs 外部参照 USI エンジン（秒読み 5 秒・同一 `Threads` / `Hash=256 MB`・定跡無効・16 局・監査 PASS）**:
  - **1T**: 0勝16敗（平均 **133.2 手**・最大 180 手、Shidare **583,992 NPS**＝参照比 **89.6%**、平均深さ `18.14` vs `23.36`）
  - **4T**: 0勝16敗（平均 **122.0 手**・最大 151 手、Shidare **2,195,659 NPS**＝参照比 **84.3%**、平均深さ `19.08` vs `23.42`）
  - **50k vs 10k 非対称ノード基準（32 局）**: **14勝18敗0分（43.8%、平均 131.8 手）**

---

## 8. 次世代学習（Gen 3 以降）の再現・継続手順

> **2026-12-29 更新**: 優勢な局面で相手玉を早く詰ませるように追加学習した **`shidare_v3_attack_512.nnue`** を採用しました（詳細は [`docs/dev/attack_finish_2026_12_29.md`](attack_finish_2026_12_29.md)）。以下の例の `--eval-file` と `--baseline-option` には、採用中のモデルを指定してください。
>
> **2026-12-28 更新**: 7 モデルの平均を教師にした蒸留モデル **`shidare_v3_distill_512.nnue`** を採用しました（詳細は [`docs/dev/search_distill_2026_12_27.md`](search_distill_2026_12_27.md)）。
>
> **2026-12-07 更新**: Gen 2B（300 万局面・10,000 ノード、累計 3,835 万局面）＋全世代一貫 Retrace TD(λ)（`td_blend=0.35`）による **`shidare_v3_gen2b_td35_512.nnue`** を正式採用・`v1.0.2` に反映済みです（詳細は [`docs/dev/gen2b_td_2026_12_07.md`](gen2b_td_2026_12_07.md)）。以下の手順でそのまま Gen 3A 以降の継続強化学習を回せます。

### ステップ 1: 深探索自己対局データの追加生成（例: Gen 3A・12,000 ノード・1,000 万局面）
```bash
./build-avx2/shidare_datagen \
  --output work/training/gen3a_deep12k.sdata \
  --eval-file work/models/shidare_v3_gen2b_td35_512.nnue \
  --opening-sfens work/training/gen2b_openings.sfen \
  --positions 10000000 \
  --threads 13 \
  --nodes 12000 \
  --depth 18 \
  --hash-mb 8 \
  --min-random-plies 1 \
  --max-random-plies 2 \
  --min-record-ply 14 \
  --random-move-prob 0.16 \
  --opening-eval-limit 500 \
  --record-prob 0.75 \
  --adjudicate-cp 2500 \
  --adjudicate-count 5 \
  --score-limit 3500 \
  --seed 2026121001
```

### ステップ 2: Retrace TD(λ) サイドカー生成 ＋ 全ユニーク局面 1× 均等結合・SWA-4 による GPU 学習
```bash
python3 tools/build_td_sidecars.py \
  --input work/training/gen3a_deep12k.sdata \
  --output work/training/td_sidecars/gen3a_deep12k.sdata.td.i16

.venv-gpu/bin/python tools/train_nnue_gpu.py \
  --data work/training/gen0_bootstrap.sdata \
         work/training/gen0_boot2_clean.sdata \
         work/training/gen0_boot3_d6.sdata \
         work/training/gen1a_selfplay.sdata \
         work/training/gen1b_selfplay.sdata \
         work/training/gen2a_deep8k.sdata \
         work/training/gen2b_deep10k.sdata \
         work/training/gen3a_deep12k.sdata \
  --td-sidecars work/training/td_sidecars/gen0_bootstrap.sdata.td.i16 \
                work/training/td_sidecars/gen0_boot2_clean.sdata.td.i16 \
                work/training/td_sidecars/gen0_boot3_d6.sdata.td.i16 \
                work/training/td_sidecars/gen1a_selfplay.sdata.td.i16 \
                work/training/td_sidecars/gen1b_selfplay.sdata.td.i16 \
                work/training/td_sidecars/gen2a_deep8k.sdata.td.i16 \
                work/training/td_sidecars/gen2b_deep10k.sdata.td.i16 \
                work/training/td_sidecars/gen3a_deep12k.sdata.td.i16 \
  --td-blend 0.35 \
  --output work/training/shidare_v3_gen3a_td35_512.nnue \
  --checkpoint work/training/shidare_v3_gen3a_td35_512.pt \
  --summary-json work/training/shidare_v3_gen3a_td35_512.json \
  --l1-half 512 --l2 32 --activation pairwise --no-kzone \
  --epochs 5 --warmup-epochs 0 --batch-size 16384 \
  --lr 2.5e-3 --min-lr 2e-5 \
  --spec-lr 1.5e-3 --spec-eps 8e-7 --spec-psqt-grad-scale 0.08 \
  --spec-wd 0.025 --krel-wd 0.08 \
  --eval-weight 0.88 --cp-loss-weight 0.08 --loss-type bce \
  --swa-epochs 4 --patience 0 --seed 2026121010
```

> **重要（Gen 2B 検証の知見）**: `--data-weights` による世代重み付け（例: `0.5..1.8`）は `HalfKA_hm` の過学習ギャップを広げて大きく悪化（`-83 Elo`）し、また一部世代のみへの TD(λ) 適用や部分データでの 1ep ポリッシュも実時間対局で悪化することが確認されています。**全ユニーク局面を 1× 均等結合し、全ファイル一貫で Retrace TD(λ) を適用する**のが最良レシピです。

`--data-weights` 自体はオプションとして残しており、`--data` と同じ順で各ファイルの倍率を指定できます（抽出後に全世代を混ぜてシャッフルし、検証には全ファイルから対局 ID で分けた検証局面を 1 回ずつ使います。各ファイルのエポックあたりの訓練件数はサマリー JSON の `train_positions_per_file` に記録されます）。

`--eval-weight 0.94 --endgame-eval-weight 0.70` を指定すると、探索評価値から作る勝率の比重を局面の位相バケット0から7まで線形に下げます。対局結果の比重は6%から30%まで上がります。位相はエンジンと同じく持ち駒と成駒の枚数で決まります。終盤側の値を省略すると、すべてのバケットに `--eval-weight` を使います。

### ステップ 3: 監査付きゲート対局による採用判定
```bash
python3 tools/match_search.py \
  --engine build-avx2/shidare \
  --baseline build-avx2/shidare \
  --openings work/training/openings_final_32p.json \
  --time-control 2500+60 --threads 1 --hash-mb 64 --workers 8 \
  --engine-option EvalFile=work/training/shidare_v3_gen3a_td35_512.nnue \
  --baseline-option EvalFile=work/models/shidare_v3_gen2b_td35_512.nnue \
  --output work/training/gate_gen3a_vs_gen2b

python3 tools/validate_matches.py --output work/training/gate_gen3a_vs_gen2b
```

### ステップ 4: 採用と配布
ゲートを通過したモデルだけを `work/models/` に置きます。

```bash
cp work/training/shidare_v3_gen2b_512.nnue work/training/shidare_v3_gen2b_512.json work/models/
```

`work/` は Git に入らないので、ほかの PC（Windows・macOS で配布 ZIP を作る PC など）でも同じモデルを使えるよう、採用したモデルを GitHub のモデル用リリースに置きます。タグは `nnue-<世代>` とし、プレリリースかつ「最新」にしない設定で作ります（README の「ダウンロード」が指す最新のリリースを変えないため）。リリースノートは [`nnue-gen2a-final`](https://github.com/hnakada123/Shidare/releases/tag/nnue-gen2a-final) が例です。

```bash
gh release create nnue-gen2b --target main --prerelease --latest=false \
  --title "NNUE モデル: Gen 2B（開発用）" --notes-file model-notes.md \
  work/models/shidare_v3_gen2b_512.nnue work/models/shidare_v3_gen2b_512.json
sha256sum work/models/shidare_v3_gen2b_512.nnue work/models/shidare_v3_gen2b_512.json
```

続いて `tools/nnue_models.json` にモデルを足し（`release_url` は `https://github.com/hnakada123/Shidare/releases/download/nnue-gen2b/`、`files` は上の SHA-256）、`adopted` をそのモデルの名前に変えてコミットします。`tools/fetch_model.py` はこの記録を見て、採用中のモデルを取得・検証します。

GitHub のリリースは版ごとのタグ（`v<版>`）に付くので、新しいモデルを公開するときは先に `src/version.h` の版を上げます（README の記載も合わせる）。

配布する実行ファイルは、そのタグのソースからビルドしたものに限ります（リリースノートで、タグのソースを実行ファイルに対応するソースとして示すため）。公開済みの版に別の OS の ZIP を後から足せるのは、その版のタグのソースがその OS で正しく動く場合だけです。v1.0.0 のタグには Windows で実行ファイルの場所を調べる処理がない（同梱の NNUE を自動で読み込めない）ので、Windows 版はこの処理を入れた v1.0.1 から配布します（v1.0.1 では、MSVC で avx2 版をビルドできるようにもした）。

#### 配布用のビルド

配布用の実行ファイルは、`build/`・`build-avx2/` とは別のディレクトリ（`build-release-avx2/`・`build-release-portable/`）に `-DSHIDARE_STATIC=ON` でビルドします。このオプションは、実行ファイルを OS 標準のライブラリ以外に依存させないためのもので、OS ごとに次のように働きます。

| OS | `SHIDARE_STATIC=ON` の効果 | 配布する種類 |
|---|---|---|
| Linux | 完全静的リンク。glibc の版に依存せず、Linux カーネル 4.4 以上で動く（開発機の Arch Linux は glibc が新しく、動的リンクのままでは Ubuntu などで起動できない） | x86_64 の avx2・portable |
| Windows | MSVC は C/C++ ランタイムを静的リンク（`/MT`。VC++ 再頒布可能パッケージが不要）。MinGW は完全静的リンク | x86_64 の avx2・portable |
| macOS | 使えない（完全な静的リンクができないので CMake がエラーにする）。代わりに `CMAKE_OSX_DEPLOYMENT_TARGET` で対応する macOS の版を決める | Apple Silicon 向けは arm64 の portable。Intel Mac 向けは x86_64 の avx2・portable |

**Linux**

```bash
for arch in portable avx2; do
  cmake -S . -B build-release-$arch -DCMAKE_BUILD_TYPE=Release -DSHIDARE_ARCH=$arch -DSHIDARE_STATIC=ON \
    -DSHIDARE_BUILD_TESTS=ON -DSHIDARE_BUILD_BOOK_TOOLS=ON
  cmake --build build-release-$arch --parallel 8
  ctest --test-dir build-release-$arch --output-on-failure
  file build-release-$arch/shidare   # 「statically linked」と表示されること
done
```

**Windows**（Visual Studio 2026 の「C++ によるデスクトップ開発」、Python 3 と numpy。numpy がないと、同梱 NNUE の自動読み込みのテストが飛ばされる。PowerShell で実行）

```powershell
$env:Path = "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;$env:Path"
foreach ($arch in 'portable', 'avx2') {
  cmake -S . -B "build-release-$arch" -G "Visual Studio 18 2026" -A x64 "-DSHIDARE_ARCH=$arch" -DSHIDARE_STATIC=ON `
    -DSHIDARE_BUILD_TESTS=ON -DSHIDARE_BUILD_BOOK_TOOLS=ON
  cmake --build "build-release-$arch" --config Release --parallel
  ctest --test-dir "build-release-$arch" -C Release --output-on-failure
}
```

- CMake は Visual Studio に同梱のもの（1 行目で PATH に足す）を使えます。Visual Studio 2022 なら `18` を `17` に、生成器を `"Visual Studio 17 2022"` に変えます。
- `"-DSHIDARE_ARCH=$arch"` は引用符で囲みます。Windows PowerShell 5.1 は `-` で始まる引数の中の変数を展開せず、`$arch` という文字のまま CMake に渡します（CMake は未知の値をエラーにし、`package_release.py` も受け付けません）。

実行ファイルは `build-release-<種類>\Release\shidare.exe` です。Developer PowerShell の `dumpbin /dependents` で、`VCRUNTIME140.dll`・`MSVCP140.dll` に依存していないことを確かめます。MSYS2 の MinGW（UCRT64）でビルドするときは `-G Ninja -DCMAKE_BUILD_TYPE=Release` に変え、`--config`・`-C` を外します（実行ファイルは `build-release-<種類>\shidare.exe`）。

**macOS**（Xcode Command Line Tools、CMake、Python 3）

```bash
cmake -S . -B build-release-portable -DCMAKE_BUILD_TYPE=Release -DSHIDARE_ARCH=portable \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0 -DSHIDARE_BUILD_TESTS=ON -DSHIDARE_BUILD_BOOK_TOOLS=ON
cmake --build build-release-portable --parallel 8
ctest --test-dir build-release-portable --output-on-failure
otool -L build-release-portable/shidare   # /usr/lib の libc++ と libSystem だけであること
```

- Apple Silicon の Mac では、この手順で arm64 の portable 版ができます。AVX2 は x86_64 だけの命令なので、arm64 に avx2 版はありません。NNUE の SIMD による高速化は今のところ AVX2 だけで、arm64 では SIMD を使わずに計算します。
- Intel Mac 向けは `-DCMAKE_OSX_ARCHITECTURES=x86_64` を加え、avx2・portable をビルドします。`std::filesystem` を使うため、`CMAKE_OSX_DEPLOYMENT_TARGET` は 10.15 以上にします。Apple Silicon の Mac で作った x86_64 版は、`package_release.py` が Rosetta 2 で起動して版を読みます。
- 署名していない実行ファイルは、ダウンロードした ZIP から展開すると Gatekeeper に止められます。`package_release.py` は macOS 版の USAGE.txt に `xattr -dr com.apple.quarantine` での解除方法を入れます。Apple Developer Program の Developer ID で署名・公証すれば、この手順は不要になります。

#### 配布 ZIP

配布 ZIP は、実行ファイルをビルドした OS の上で `work/release/` に作ります（`package_release.py` が実行ファイルを起動して版を確かめるため）。ZIP には実行ファイル、`eval/shidare.nnue`（起動時の `isready` で自動的に読み込まれる）、`book/shidare_book.db` 等（`--book` 指定時。v1.0.3 以降は自己生成定跡を同梱）、README（冒頭のバナー `assets/banner/` を含む）、LICENSE（GPL-3.0）、USAGE.txt、manifest.json（同梱物の SHA-256）が入ります。

README、LICENSE、バナーは作業ツリーのファイルをそのまま入れ、ZIP の中身がタグのファイルとバイト単位で同じになるようにします。リポジトリの `.gitattributes` により、テキストファイルは OS や `core.autocrlf` の設定にかかわらず LF で取り出されます。ただし、`.gitattributes` を入れる前（v1.0.1 まで）に Windows で clone した作業ツリーには、CRLF のファイルが残っています。その場合は、コミットしていない変更がない状態で `git rm -r --cached -q .` と `git reset --hard -q` を続けて実行し、LF で取り出し直します（追跡していないファイルと `work/` はそのまま残ります。`git checkout-index --force` は、前回から変わっていないファイルを書き直さないので使えません）。`package_release.py` は、README・LICENSE・SVG のバナーが CRLF だと ZIP を作りません。

ZIP 内のフォルダー名（例: `shidare-1.0.0-linux-x86_64-avx2/`）は、版・OS・CPU・ビルド種別からできています。OS と CPU（`linux`・`windows`・`macos` と `x86_64`・`arm64`）は実行ファイルのヘッダーから、ビルド種別（avx2 / portable）は実行ファイル横の `CMakeCache.txt`（Visual Studio ではその 1 つ上）から読み取ります。そのため、ZIP を作るマシンの表記（`AMD64`・`Darwin` など）に左右されず、複数の ZIP を同じ場所に展開しても混ざりません。ビルド種別が分からない実行ファイルや `native` のビルドからは、配布用の ZIP を作りません。`--output` のファイル名もフォルダー名と同じ形にそろえます。ファイル名に版が入るので、既存の ZIP は上書きされません。

同梱する NNUE は、`tools/nnue_models.json` に記録した採用中のモデル（現在は `shidare_v3_contrastive_512.nnue`）です。`tools/fetch_model.py` は、そのモデルを GitHub のモデル用リリースから `work/models/` に取得し、記録した SHA-256 で検証します。すでに `work/models/` にあれば検証だけをします。標準出力にはモデルのパスだけが出るので、そのまま `--eval-file` に渡します。clone しただけの PC でも、この手順でモデルがそろいます。

```bash
# Linux（macOS では linux-x86_64 を macos-arm64 などに変える）
version=$(build-release-portable/shidare --version | cut -d' ' -f2)
model=$(python3 tools/fetch_model.py)
for arch in avx2 portable; do
  python3 tools/package_release.py --engine build-release-$arch/shidare \
    --eval-file "$model" \
    --book book/shidare_book.db \
    --output work/release/shidare-$version-linux-x86_64-$arch.zip
done
```

```powershell
# Windows
$version = (& build-release-portable\Release\shidare.exe --version).Split(' ')[1]
$model = py tools\fetch_model.py
foreach ($arch in 'avx2', 'portable') {
  py tools\package_release.py --engine build-release-$arch\Release\shidare.exe `
    --eval-file $model `
    --book book\shidare_book.db `
    --output work\release\shidare-$version-windows-x86_64-$arch.zip
}
```

#### 公開前の確認

Linux 版は、開発機より glibc の古いディストリビューションのコンテナで ZIP を展開し、同梱の NNUE を自動で読み込むこと（`info string evaluation NNUE`）と、探索して `bestmove` を返すことを確かめます。

```bash
check=$(mktemp -d)
for arch in avx2 portable; do
  unzip -q work/release/shidare-$version-linux-x86_64-$arch.zip -d "$check"
  docker run --rm --network none -v "$check":/c:ro ubuntu:24.04 sh -c \
    "(printf 'usi\nisready\nposition startpos\ngo depth 8\n'; sleep 5; echo quit) | /c/shidare-$version-linux-x86_64-$arch/shidare" \
    | grep -E 'evaluation NNUE|bestmove'
done
```

Windows 版と macOS 版は実機で確かめます。ZIP を日本語を含むフォルダー（例: `C:\Users\<名前>\Downloads\将棋エンジン\`）に展開して GUI に登録し、エンジンの出力に `info string evaluation NNUE` が出ること（同梱の NNUE を読み込めていること）と、対局で指すことを見ます。Windows ではファイルを幅広文字のパスで開くようにしてあり（`src/path_text.cpp`）、日本語のフォルダーで読み込めることが実機で確かめる要点です。macOS 版は、ブラウザでダウンロードした ZIP を展開した状態で、Gatekeeper の解除手順も確かめます。

同じ局面を 1 スレッド・同じ深さで探索すると、avx2 版と portable 版は評価値・ノード数・最善手まで一致します。OS が違うと、C++ 標準ライブラリの `std::sort` が同じ点数の手を違う順に並べるため、ノード数や評価値が変わることがあります（v1.0.1 の確認では、Linux と macOS で初期局面の深さ 12 が 34,210 ノードと 42,710 ノード）。OS をまたいで比べるのは、`bestmove` を返すことと強さの傾向までにします。

#### リリースの作成

各 OS の ZIP を `work/release/` に集め、1 つの `SHA256SUMS` にまとめます。リリースノートには、OS ごとの ZIP の選び方（AVX2 対応 CPU なら avx2 版）、動作環境、使い方、同梱物、SHA-256 を書きます（[v1.0.0 のリリース](https://github.com/hnakada123/Shidare/releases/tag/v1.0.0)が例）。README の「ダウンロード」と紹介ページは最新のリリースを指すので、リンクを書き換える必要はありません。新しい OS の ZIP を配布し始めたときは、README の「ダウンロード」の表に行を足し、紹介ページの「入手する」の説明もそろえます。

```bash
sums=$(mktemp -d)/SHA256SUMS
(cd work/release && sha256sum shidare-$version-*.zip) > "$sums"
cp "$sums" work/release/shidare-$version-SHA256SUMS
git tag -a v$version -m "Shidare $version" && git push origin v$version
gh release create v$version --verify-tag --title "Shidare $version" --notes-file release-notes.md \
  work/release/shidare-$version-*.zip "$sums"
```

`work/` は GitHub に上がらないため、世代を採用したら `work/training/` と `work/models/` をバックアップしてください。
