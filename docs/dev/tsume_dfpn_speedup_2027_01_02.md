# 詰み探索（df-pn）の長手数対応と高速化（2027-01-02）

超長手数詰将棋「ミクロコスモス」（1525手詰）を目標ベンチマークとして、df-pn 詰み探索エンジンを 2 段階で抜本改修した。

- **第 1 段階（`ed5e28e` / v1.0.11）**: ミクロコスモス（1525手詰）を解けなかった根本要因を解消し、完全解答（厳密最短 1525 手）を達成した（`PostSearchLevel=None`: 35.71 秒、`MinLength`: 140.66 秒）。
- **第 2 段階（`76f4bbd`）**: 盤面キー共有統合置換表・ビットボード直結演算・無駄合一括証明・Phase 2 並列局所短縮・64 スレッド拡張を導入し、同一マシン（Ryzen 7 2700X, `Hash=4096`）で **`PostSearchLevel=None` を 6.30 秒（約 5.7 倍高速化・ノード数約 1/9.5）、`PostSearchLevel=MinLength` を 20.68 秒（約 6.8 倍高速化・ノード数約 1/8.3、厳密 1525 手）** まで短縮した。

## 対象問題とベンチマーク推移

対象 SFEN（ミクロコスモス・1525手詰）:

```text
g1+P1k1+P+P+L/1p3P3/+R+p2pp1pl/1NNsg+p2+R/+b+nL+P1+p3/1P3ssP1/2P1+Ps2N/4+P1P1L/+B5G1g b - 1
```

計測環境: AMD Ryzen 7 2700X（8 コア 16 スレッド, Zen+）/ `build-avx2/shidare` / `Hash=4096`

| 版・設定 | 経過時間 | 初回詰み発見 | 出力手数 | 探索ノード数 | NPS | hashfull |
|---|---:|---:|---:|---:|---:|---:|
| v1.0.10 以前 | 解答不可 | — | — | — | — | — |
| v1.0.11 (`ed5e28e`) `None` / 8T | 35.71s | — | 1553手 | 303,700,000 | 8.51M | 845 |
| v1.0.11 (`ed5e28e`) `MinLength` / 8T | 140.66s | — | **1525手** | 1,110,772,299 | 7.90M | 997 |
| **高速化後 (`76f4bbd`) `None` / 8T** | **6.76s** | 6.74s | 1553手 | **31,933,979** | 4.74M | **170** |
| **高速化後 (`76f4bbd`) `None` / 16T** | **6.30s** | **6.01s** | 1541手 | **38,455,230** | 6.13M | **201** |
| **高速化後 (`76f4bbd`) `MinLength` / 8T** | **25.56s** | 6.75s | **1525手** | **123,997,537** | 4.86M | **439** |
| **高速化後 (`76f4bbd`) `MinLength` / 16T** | **20.68s** | 6.26s | **1525手** | **133,293,213** | 6.45M | **442** |

※ v1.0.11 は df-pn スレッド上限が 8 だったため、16 スレッド指定時も実質 8 スレッド動作だった。また、v1.0.11 の NPS が高く見えるのは、並走する反復深化ソルバが長手数探索中ずっと CPU を回し続けてノード数を水増ししていた影響が大きい。  
※ 参考として、高速詰将棋ソルバ `naniwazume` の公表ベンチマーク（Ryzen 7 9700X 16T / 4GB）は詰み発見 2.3 秒・最短確定 8.7 秒である。本機（Ryzen 7 2700X）は Zen+ 世代でコア単体性能が Zen 5 比で概ね半分程度であるため、同世代 CPU 換算では詰み発見約 3 秒前後・最短確定約 10 秒前後相当に到達している。

---

## 第 1 段階: ミクロコスモス解答達成（`ed5e28e`）

v1.0.10 以前では 1,000 手を超える超長手数・馬鋸（うまのこ）型の詰将棋で df-pn が探索停滞・置換表枯渇・手順復元タイムアウトを起こしていた。以下の 6 点の改修により完全解答を可能にした。

1. **df-pn+ 初期 `(pn, dn)` ヒューリスティックと即時 1 手詰み判定**（`src/tsume_dfpn_core.cpp`, `src/movegen.cpp`）
   - 未訪問王手に対して玉の逃げ場所数・玉以外の応手数・合駒可否・駒捨てペナルティから初期 `pn`/`dn` を付与し、逃げ場所 0 かつ非玉応手なしの 1 手詰みを即座に確定させるようにした。
2. **玉方 AND ノードの同一升合駒 `max` 集約**（`src/tsume_dfpn_core.cpp`）
   - 玉方が同一升に複数駒種を合駒打ちする枝の `pn` を単純加算すると無駄合の個数分だけ証明数が膨張する。同一升への打ち合いグループごとに最大値 `max` で集約するよう改めた。
3. **有限値飽和 `kMaxFinite` と真の無限大 `kInfinite` の分離**（`src/tsume_dfpn_core.cpp`）
   - 深い木での加算結果が `kInfinite` に到達して未解決ノードを「確定済み」と誤認する問題を防ぐため、有限飽和上限を `kMaxFinite = kInfinite - 1` に分離し、真の無限大のみを閾値伝播するようにした。
4. **厳密な持ち駒優越と深い有界見積もり共有**（`src/tsume_dominance.h`, `src/tsume_dfpn_core.cpp`）
   - 詰み証明持ち駒（最小必要持ち駒）と不詰反証持ち駒（最大不詰持ち駒）の逆算・包含判定を厳密化し、馬鋸のように持ち駒が増減する反復形での再探索を大幅に削減した。
5. **手順復元（`follow_line` / `follow_unsettled_line`）の高速化と深さ耐性強化**（`src/tsume_line_resolver.cpp`）
   - `follow_line` で玉方応手が 1 手・残 2 手・既知 `(plies - 3)` 不詰・唯一候補の場合を O(1) で確定させ、不要な再探索を排除した。
   - `PostSearchLevel=None` 用の `follow_unsettled_line` を再帰から反復スタック化し、1,500 手超でもスタックオーバーフローせず、証明上界降順の αβ 枝刈りで「抽出手数 >= 真の最短手数」を保証しつつ高速に手順復元できるようにした。
6. **軽量盤面更新と差分ハッシュ計算**（`src/position.h`, `src/position.cpp`）
   - 詰み探索専用に `do_tsume_move()` と盤面を書き換えずに子局面の局面鍵・盤面鍵を算出する `tsume_keys_after()` を導入した。

---

## 第 2 段階: 大幅高速化（`76f4bbd`）

第 1 段階で判明したボトルネック（①置換表の分散と結論のみ共有による並列重複探索・メモリ帯域圧迫、②子局面展開ごとの `do_tsume_move` とループ式飛び駒利き判定、③無駄合 1 駒種ずつの再探索、④Phase 2 `MinLength` の単線的な 2 手刻み検証、⑤8 スレッド上限と補助ソルバの CPU 占有）に対し、5 本の柱で高速化を実装した。

### 1. 盤面キー共有統合置換表（`UnifiedBoardTable`）と Bloom フィルタ強化

- **関連ファイル**: `src/tsume_board_table.h`, `src/tsume_board_table.cpp`, `src/tsume_dfpn.h`, `src/tsume_dfpn.cpp`, `src/tsume_proof_store.h`, `src/tsume_proof_table.h`, `src/tsume_proof_table.cpp`, `src/tsume_proof_types.h`

従来の「結論表（共有ロック付き）・見積もり表（スレッドローカル）・反証表」の分離構造を廃止し、**盤面ハッシュ（持ち駒除く）でクラスタ化した単一の共有統合置換表 `UnifiedBoardTable`** へ統合した。

- **256 バイト（4 キャッシュライン）7-way SoA バケット設計**:
  - **CL0 (64B)**: `seq`（Seqlock）+ `overflow_epoch` + `evict_cursor` + 7 盤面鍵（ミス時は先頭 1 キャッシュライン読み込みのみで完結）。
  - **CL1 (64B)**: 7 個の `hand_meta`（持ち駒 56bit | 種別 `Empty/Estimate/Proof/Refutation` 2bit | `limited` 1bit | `est_depth` 5bit）。
  - **CL2 (64B)**: `val1` / `val2`（`Estimate`: `pn, dn`、`Proof`: `work, length`、`Refutation`: `work, valid_up_to`）。
  - **CL3 (64B)**: 世代タグ `gen` + 見積もり仕事量 `est_work` + 既知最小深さ `min_dist`。
- **ロックフリー読み出しと並列見積もり共有**:
  - 読み出し側は Seqlock + `relaxed` atomic によりロック取得・アトミック書き込みゼロ。並列ワーカー全員が結論だけでなく**途中の `(pn, dn)` 見積もりも共有**することで重複探索を劇的に削減した（ノード数が約 1/9 に低下、`hashfull` も 997 → 442 へ改善）。
- **未確定ノードの持ち駒優越上下界（`DominatedEstimate`）**:
  - 同一盤面クラスタ内の優越局面から `dn` 下界 / `pn` 上界、劣等局面から `pn` 下界 / `dn` 上界を抽出し、未訪問子の初期 `(pn, dn)` へ反映する。
- **メモリ・キャッシュ最適化**:
  - `mmap`（Linux では `MADV_HUGEPAGE` 指定）/ `VirtualAlloc` で 4GB 級テーブルを即時確保し、Lemire の高速レンジマッピング（128bit 乗算）で剰余命令を回避。
  - 2 バケットスピルと世代カウンタ（`conclusion_epoch_` / `search_epoch_`）による O(1) クリアを実装。
  - 補助的に `SharedProofStore` の Bloom フィルタ拡大（`kBloomWords = 256`）、`kMaxDependencies = 8`、`PathDisproofTable` の 8 KiB L1 Bloom フィルタ追加も行った。

### 2. ビットボード直結のホットパス高速化

- **関連ファイル**: `src/position.h`, `src/position.cpp`, `src/movegen.h`, `src/movegen.cpp`, `src/tsume_dfpn_core.h`, `src/tsume_dfpn_core.cpp`

- **飛び駒利き判定の O(1) 化**:
  - `Position::is_square_attacked` / `is_square_attacked_except` / `slider_attackers_to` の飛車・角・香の利き探索から方向ループを撤廃し、`attacks::rook_attacks` / `bishop_attacks` / `lance_attacks` のビットボード攻撃テーブル参照へ置き換えた。
- **盤面非破壊 1 手詰み打ち駒判定 `movegen::find_drop_mate_in_one()`**:
  - 攻め方ノード展開前に、金・飛・角・銀・桂・香の打ち駒 1 手詰みを盤面更新ゼロのビットボード演算で検出する（玉の安全逃げ升 `safe_escapes` は候補が見つかったときのみ遅延計算）。
- **`prepare_children()` の `do_tsume_move` レス化と 2 パス一括プリフェッチ**:
  - **Pass 1**: 全子ノードの差分鍵（`tsume_keys_after`）を計算しながら `UnifiedBoardTable::prefetch()` を先行発行し、DRAM レイテンシを隠蔽。
  - **Pass 2**: 未訪問の王手子ノードの初期 `(pn, dn)` を純ビットボード演算のみで算出（玉の逃げ場所が 0 になり得る 1 手詰み候補のみ `do_tsume_move` で厳密検証）。
  - 探索後に親へ戻る際、置換表から読んだ見積もりと変化がない場合は `store_estimate()` をスキップし、不要な Seqlock 競合とキャッシュライン無効化を防いだ。

### 3. 無駄合の数学的厳密一括証明と真のサイクル限定 TCA

- **関連ファイル**: `src/tsume_dfpn_core.cpp`, `src/tsume_dfpn_core.h`

- **`DfpnCore::bulk_prove_sibling_drops()`**:
  - 玉方ノードで同一升 `drop_sq` への合駒打ちの 1 つが証明された際、王手駒等で `drop_sq` を取って王手を維持する攻め方取り手（最大 8 候補）を列挙する。
  - 取り後の盤面 `B_after` はどの駒を合駒しても同一であり、変化するのは攻め方持ち駒 `H + {sib}` のみである。そこで未証明の兄弟合駒それぞれに対し、
    1. 取り後が即詰み（`L_after == 0`）かつ `hand_after.covers(leaf_hand)` を満たす場合
    2. 取り後が `L_after >= 1` で `find_proof_copy({B_after, H + {sib}}, search_rem, p)` に優越ヒットする場合
    の双方を O(1) で一括証明し、対応する最小持ち駒（`best_ph.remove(sib)`）で置換表へ登録する。
  - 攻め方玉が存在する局面では逆王手合駒の可能性を避けるため安全側でスキップする。
- **真のサイクル限定 TCA**:
  - `VisitFrame::has_cycle` で実際に経路上の循環（千日手合流）を検出したフレームでのみ TCA（Threshold Controlling Algorithm）を発動するよう限定し、通常木での不要な閾値膨張を防いだ。

### 4. Phase 2（`PostSearchLevel=MinLength` 最短手数確定）の高速化

- **関連ファイル**: `src/tsume_line_resolver.h`, `src/tsume_line_resolver.cpp`, `src/tsume_dfpn_core.cpp`

`PostSearchLevel=None`（約 6 秒）と `MinLength`（改善前 140.7 秒）の差分の大半は、初回発見した冗長な詰み（1541〜1619 手）を 2 手ずつ縮めて最短（1525 手）を証明する Phase 2 にあった。

- **並列ストライド局所短縮 `ShortestLineResolver::shorten_proven_line()`**:
  - `settle_attack()` の本探索に入る前に、証明済み主手順上の攻め方ノード `t` を全ワーカーが `(my_ord % worker_count) == worker_index` でストライド分担する。
  - 主手順 `main_mv` 以外の別王手 `chk` だけを子局面から小予算（10,000 ノード/手、ワーカー総予算 50 万ノード）でプローブし、短縮証明を見つけ次第共有 `UnifiedBoardTable` へ書き込む。これにより `1573〜1619 手 → 1525 手` への上界圧縮が約 1〜2 秒で完了する。
- **ワーカー間 `shared_best_plies` 即時追従**:
  - あるワーカーがより短い手数を証明して `shared_best_plies` を更新した際、他ワーカーの探索中ルートを即座に打ち切って新上界へジャンプさせるようにした。
- **超過手数に応じた `over_proof` 優先誘導と `PrevEstimate` の `dn` 保存**:
  - 有界探索で残手数を超過した既証明詰みがある子ノードに対し、超過幅 `excess = over_proof_len - child_rem` に比例した小さい `pn`（`clamp((excess + 1) / 2, 1, 16)`）を与えて最短候補の幹を優先展開する。
  - 前世代の見積もり（`PrevEstimate`）を引き継ぐ際、`pn` だけでなく `dn` も保存して不詰側の探索方向を維持するようにした。

### 5. 64 スレッド並列拡張と反復深化ソルバの早期打ち切り

- **関連ファイル**: `src/tsume_parallel_dfpn.h`, `src/tsume_parallel_dfpn.cpp`, `src/tsume_dfpn.h`, `src/tsume_dfpn.cpp`, `src/tsume_session.cpp`, `src/tsume_solver.h`

- **スレッド上限の `8 → 64` 拡張**:
  - `TsumeParallelDfpnSearch::kMaxThreads` を `64` へ引き上げ、ポートフォリオ設定（`margin_div`, `attack_pn_variant`, `use_settle_prev_pn_prior`, `unguarded_drop_penalty`, `tie_break_seed`）をモジュロ 8＋スレッド固有シードで安全に拡張。`kMargins[5]` を `0 → 5` へ調整し、`pigou_depth_limit` を `12 → 64` へ引き上げた。
- **補助反復深化ソルバの早期打ち切り**:
  - `TsumeSession::solve_attack()` で df-pn と並走する反復深化ソルバ `iterative_solver_` は短手数特化であり、長手数問題で放置すると CPU コアを延々と消費していた。上限時間 `iter_cap_ms`（`MinLength` 等 `grace > 0` 時は `max(grace, 1500ms)`、`None` 時は `300ms`）で切り上げ、全コアを並列 df-pn へ明け渡すようにした。

---

## 検証して棄却（リバート）した施策

開発中に試験実装・ベンチマークし、悪化が確認されたため明示的に棄却したアイデアを記録しておく。

1. **汎用 DAG 合流枝への広域 `max` 集約（`min_dist <= depth` / `min_dist < depth`）および無条件 `tca_edge`**
   - 同一局面への合流による二重計上を防ぐ目的で、`tally()` において任意の合流子ノードの `dn`（OR ノード）や `pn`（AND ノード）を `max` 集約する案を検証した。
   - 結果: 難解な不詰・難詰枝のコストが過小評価されて df-pn の枝選択が大きく乱れ、探索ノード数が **35M → 65〜73M（約 2 倍）** に悪化したため棄却した。同一升合駒の `max` 集約と、真のサイクル限定 TCA に絞るのが最善だった。
2. **ボトムアップ波動短縮（`main_mv` を含む `run_at(pos_t, L - 2 - t, 60000)`）**
   - `shorten_proven_line()` で攻め方ノード自体（`main_mv` 含む）を下から順に 60,000 ノード予算で再探索して詰み手数を縮める案を検証した。
   - 結果: 深い局面で 1 箇所でも 60,000 ノードを超過すると、その上流の全局面でも `main_mv` の再検証が連鎖的に上限まで浪費され、約 48M ノードの無駄が発生（`MinLength` 16T: **20.4s → 27.2s** に悪化）したため棄却した。主手順以外の別王手 `chk != main_mv` のみを子局面から小予算プローブする現行方式が最も高速・安定だった。

---

## コンパイラ・ビルド最適化（GCC 16 vs Clang 23 / `native` / PGO）

`76f4bbd` に対して、GCC 16.2.1 と Clang 23.1.7（`lld` + LTO）の `avx2` / `native` / PGO の 5 構成を同一マシン（Ryzen 7 2700X）で比較した。PGO のプロファイル収集にはミクロコスモスを含めない独立ワークロード（NNUE `bench depth 12`＋31〜59手詰の標準テスト問題群）を対話的に実行して収集した。  
※ Intel oneAPI（`/opt/intel/oneapi/compiler/2026.3/bin/`）は本機に `icpx` 本体・フロントエンドが未導入（ランタイム・補助ツールのみ）であり、また AMD Zen+ 上の整数・分岐・DRAM 支配コードに対する優位性も限定的であるため、LLVM 系の検証には手元の最新 Clang 23.1.7 を用いた。

### 1. 通常探索 NNUE（`bench depth 13` / 1T / 全構成 424,864 ノード一致）

| ビルド構成 | 時間 | NPS | 対 現行比 |
|---|---:|---:|---:|
| GCC 16 `avx2` + LTO（現行） | 504 ms | 842,984 | 基準 |
| GCC 16 `native` + LTO | 487 ms | 872,410 | +3.5% |
| GCC 16 `native` + LTO + PGO | 482 ms | 881,460 | +4.6% |
| Clang 23 `native` + LTO | 471 ms | 902,046 | +7.0% |
| **Clang 23 `native` + LTO + PGO** | **466 ms** | **911,725** | **+8.2%** |

### 2. 中手数詰将棋群（1T・7題合計: 31〜59手詰、df-pn＋補助反復深化）

| ビルド構成 | 合計時間 | 合計 NPS | 対 現行 NPS 比 |
|---|---:|---:|---:|
| GCC 16 `avx2` + LTO（現行） | 2.950 s | 6,328,594 | 基準 |
| GCC 16 `native` + LTO | 2.919 s | 6,733,395 | +6.4% |
| GCC 16 `native` + LTO + PGO | 2.893 s | 7,267,588 | +14.8% |
| Clang 23 `native` + LTO | 2.890 s | 7,361,005 | +16.3% |
| **Clang 23 `native` + LTO + PGO** | **2.875 s** | **7,844,497** | **+24.0%** |

### 3. ミクロコスモス（1525手詰 / 16T / `Hash=4096`）

#### `PostSearchLevel=None`（2 回計測）

| ビルド構成 | 1 回目 (wall / 初回詰み / NPS) | 2 回目 (wall / 初回詰み / NPS) | 平均 NPS（対 現行比） |
|---|---|---|---|
| GCC 16 `avx2` + LTO（現行） | 5.274s / 5.01s / 6.18M | 5.873s / 5.75s / 6.43M | 6.30M（基準） |
| GCC 16 `native` + LTO | 5.734s / 5.50s / 6.45M | 5.447s / 5.25s / 6.37M | 6.41M（+1.7%） |
| **GCC 16 `native` + LTO + PGO** | **5.200s** / 5.00s / 6.68M | **5.346s** / 5.25s / 6.76M | **6.72M（+6.6%）** |
| Clang 23 `native` + LTO | 5.682s / 5.51s / 6.40M | **4.802s** / 4.75s / 6.43M | 6.42M（+1.8%） |
| **Clang 23 `native` + LTO + PGO** | **4.912s** / **4.50s** / 6.53M | 5.617s / 5.50s / **6.80M** | **6.66M（+5.7%）** |

#### `PostSearchLevel=MinLength`（厳密 1525 手確定）

| ビルド構成 | 完了時間 | 初回詰み発見 | 出力手数 | ノード数 | NPS | 対 現行 NPS 比 |
|---|---:|---:|---:|---:|---:|---:|
| GCC 16 `avx2` + LTO（現行） | 19.346 s | 5.26 s | 1525手 | 125.9M | 6,514,515 | 基準 |
| GCC 16 `native` + LTO | 19.115 s | 5.26 s | 1525手 | 125.3M | 6,564,425 | +0.8% |
| **GCC 16 `native` + LTO + PGO** | **18.733 s** | 5.51 s | 1525手 | 130.4M | **6,968,511** | **+7.0%** |
| Clang 23 `native` + LTO | 20.163 s | 6.26 s | 1525手 | 134.5M | 6,678,883 | +2.5% |
| **Clang 23 `native` + LTO + PGO** | **19.154 s** | 6.01 s | 1525手 | 132.5M | **6,927,589** | **+6.3%** |

**所見**:
- **PGO の効果が最も安定して大きい**: 4GB 置換表のランダム DRAM アクセスが支配的なミクロコスモス 16T でも GCC・Clang 双方で **+6〜7% NPS** 向上し、`MinLength` は **18.73s**、`None` の初回詰み発見は最速 **4.50s** まで短縮した。
- **総合最速は `Clang 23 + native + LTO + PGO`**: NNUE 通常探索（+8.2%）と中手数詰将棋（+24.0% NPS）で首位、長手数ミクロコスモス `MinLength` でも **GCC 16 + `native` + LTO + PGO**（18.73s / 6.97M NPS）とほぼ互角（19.15s / 6.93M NPS）だった。

---

## 追加の高速化と最短手数の検証

`8606758` を基準に、同じミクロコスモスで最短 1525 手の確定までを比較した。Ryzen 7 2700X で `Threads=16`、`Hash=4096`、`PostSearchLevel=MinLength`、`PvInterval=2000` を指定した。毎回エンジンを起動し直し、`isready` の完了後に `go mate 90000` を実行した。時間は最終の `info` 行の `time` を秒に換算した。ノード数も各 3 回の中央値を示す。

| Release ビルド | 変更前の時間（秒） | 変更後の時間（秒） | 中央値の変化 | 時間短縮率 | ノード数の変化 |
|---|---|---|---|---:|---|
| portable | 20.608、21.386、20.562 | 13.542、14.255、13.455 | 20.608 → 13.542 秒 | 34.3% | 129,247,496 → 114,381,920 |
| AVX2 + PGO | 18.523、18.405、18.861 | 12.851、12.194、12.596 | 18.523 → 12.596 秒 | 32.0% | 129,587,569 → 119,022,400 |

- **手生成**　玉の位置と駒種ごとに、直接王手が可能な移動元を成りも含めて事前計算する。開き王手の候補は別に残す。合駒できない単王手には、玉の移動と王手駒を取れる駒だけを調べる。
- **置換表**　256 バイトのバケットの先頭に 7 個の盤面鍵を残し、各局面の持ち駒・世代・探索値を 24 バイトにまとめた。空き枠ではこれらの読み込みを省く。
- **df-pn**　一本道では子の証明数と反証数を直接使う。手数制限付きの探索で初期見積もりが閾値に達したときは子の展開を遅らせ、未確定の値だけを返す。置換表使用率の集計間隔を広げ、中断の確認頻度は維持した。
- **手順の短縮**　復元中に証明できた短い手数の上界を置換表で共有する。100 手以上の手順では、まず 10 手先までに現れる王手を前倒しできるか調べる。短縮候補にも全応手の証明を求め、最後に従来の手数制限付き探索で最短を確認する。

全 12 回とも最短 1525 手を確定した。得られた 10 通りの手順を変更前のエンジンで再生し、各手の合法性、攻方の全 763 手が王手であること、最終手の詰みを確認した。回帰テストでは成り王手・開き王手・ピン・桂王手などの合法手を照合した。さらにミクロコスモスの 1494 手目直後から、29 手以内の不詰と 31 手詰の両方を検証した。

---

## テストと再現方法

### テスト結果
- `tests/test_tsume_dfpn.cpp` に `dfpn_unified_table_mate1ply_interposition_and_parallel16` を追加し、`UnifiedBoardTable` の優越検索、`find_drop_mate_in_one`、多手無駄合一括証明の健全性（`TsumeSearch` とのクロスチェック）、16 スレッド並列 df-pn の動作を検証。
- `cmake --build build-avx2 -j16` / `ctest --test-dir build-avx2 --output-on-failure`: 警告 0、**16/16 通過**（`shidare_tests` 85 件全通過）。
- `cmake --build build -j16` / `ctest --test-dir build --output-on-failure`: 警告 0、**17/17 通過**（`shidare_tests` 85 件全通過）。

### USI コマンドでの再現方法

```text
usi
setoption name Threads value 16
setoption name Hash value 4096
setoption name PostSearchLevel value MinLength
isready
position sfen g1+P1k1+P+P+L/1p3P3/+R+p2pp1pl/1NNsg+p2+R/+b+nL+P1+p3/1P3ssP1/2P1+Ps2N/4+P1P1L/+B5G1g b - 1
go mate infinite
```

※ 最短手数検証を省略して最速で詰み手順のみを得る場合は `PostSearchLevel` に `None` を指定する。

---

## 主要変更ファイル一覧

| ファイル | 役割・主な変更内容 |
|---|---|
| `src/tsume_board_table.h` / `.cpp` | 新設。盤面キー共有統合置換表 `UnifiedBoardTable`（7-way SoA・256B・Seqlock・`mmap`+THP・優越見積もり） |
| `src/tsume_dfpn_core.h` / `.cpp` | `UnifiedBoardTable` 統合、ビットボード `prepare_children`・2 パスプリフェッチ、`bulk_prove_sibling_drops`、真のサイクル限定 TCA、`over_proof` 誘導 |
| `src/tsume_line_resolver.h` / `.cpp` | `shorten_proven_line` 並列ストライド局所短縮、`shared_best_plies` 連携、O(1) `follow_line`、反復スタック `follow_unsettled_line` |
| `src/tsume_parallel_dfpn.h` / `.cpp` | 共有 `UnifiedBoardTable` 管理、`kMaxThreads = 64` 拡張、ポートフォリオ・`worker_index`/`worker_count` 連携 |
| `src/tsume_dfpn.h` / `.cpp` | `TableLimits::memory_budget_bytes` / `recommended_board_buckets()`、`pigou_depth_limit = 64` |
| `src/position.h` / `.cpp` | O(1) ビットボード飛び駒利き（`is_square_attacked*`, `slider_attackers_to`）、`do_tsume_move`、`tsume_keys_after` |
| `src/movegen.h` / `.cpp` | 盤面非破壊 1 手詰み打ち駒検出 `find_drop_mate_in_one()` |
| `src/tsume_dominance.h` | 厳密な証明・反証持ち駒の逆算および包含判定 |
| `src/tsume_proof_store.h` / `tsume_proof_table.*` / `tsume_proof_types.h` | Bloom フィルタ強化（`kBloomWords = 256`、`PathDisproofTable` 8 KiB L1 Bloom）、`kMaxDependencies = 8` |
| `src/tsume_session.cpp` | 補助反復深化ソルバの早期打ち切り上限時間設定 |
| `tests/test_tsume_dfpn.cpp` | 長手数・優越・1 手詰み・無駄合一括証明・16 スレッド並列 df-pn のユニットテスト追加 |
