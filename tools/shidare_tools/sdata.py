"""libshidare_sdata.so（tools/native/sdata_loader.cpp）の ctypes バインディング。NumPy のみ、PyTorch 不要。

.sdata（shidare_datagen の出力）を対局 ID で学習・検証に分け、HalfKA_hm 特徴量の
EmbeddingBag 形式（添字と各局面の開始位置）でバッチを返す。C ABI は固定として扱う。
"""
import ctypes
from pathlib import Path
import queue
import threading

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# 1 局面・1 視点あたりの特徴量数の上限（盤上 40 枚 + 持ち駒で 64 未満）。
MAX_FEATURES_PER_POSITION = 64

# 112B バイナリレコード定義（tools/native/sdata.h の SdataRecord と厳密一致）。
SDATA_DTYPE = np.dtype([
    ('pieces', '<u2', 40),
    ('hands', 'u1', (2, 7)),
    ('king_sq', 'i1', 2),
    ('piece_count', 'u1'),
    ('stm', 'u1'),
    ('wdl', 'u1'),
    ('bucket', 'u1'),
    ('score_cp', '<i2'),
    ('ply', '<u2'),
    ('game_id', '<u8'),
])
assert SDATA_DTYPE.itemsize == 112

# 584B MultiPV グループ記録定義（tools/native/sdata.h の SdataMpvGroup と厳密一致）。
SDATA_MPV_DTYPE = np.dtype([
    ('root', SDATA_DTYPE),
    ('leaves', SDATA_DTYPE, 4),
    ('child_scores_cp', '<i2', 4),
    ('root_static_cp', '<i2'),
    ('root_qsearch_cp', '<i2'),
    ('num_children', 'u1'),
    ('signs', 'i1', 4),
    ('best_to_sq', 'u1'),
    ('best_from_or_drop', 'u1'),
    ('best_piece_action', 'u1'),
    ('child_to_sq', 'u1', 4),
])
assert SDATA_MPV_DTYPE.itemsize == 584

_i32p, _i64p, _u64p, _f32p = (ctypes.POINTER(t) for t in (ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float))


REF_RECORD_BITS = 40
REF_RECORD_MASK = (1 << REF_RECORD_BITS) - 1


def unpack_refs(refs):
    """sdata_next_batch_with_refs の uint64 参照配列 (file_idx<<40 | rec_idx) を分解する。"""
    arr = np.asarray(refs, dtype=np.uint64)
    return (arr >> np.uint64(REF_RECORD_BITS)).astype(np.int64), (arr & np.uint64(REF_RECORD_MASK)).astype(np.int64)


def default_library():
    for candidate in (ROOT / 'build-avx2' / 'libshidare_sdata.so', ROOT / 'build' / 'libshidare_sdata.so'):
        if candidate.exists():
            return candidate
    raise FileNotFoundError('libshidare_sdata.so not found in build-avx2/ or build/')


def load_library(path=None):
    lib = ctypes.CDLL(str(path or default_library()))
    lib.sdata_open.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_uint64]
    lib.sdata_open.restype = ctypes.c_void_p
    if hasattr(lib, 'sdata_open_weighted'):
        lib.sdata_open_weighted.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int,
                                            ctypes.c_uint64, ctypes.POINTER(ctypes.c_double)]
        lib.sdata_open_weighted.restype = ctypes.c_void_p
        lib.sdata_file_epoch_count.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.sdata_file_epoch_count.restype = ctypes.c_uint64
    lib.sdata_close.argtypes = [ctypes.c_void_p]
    lib.sdata_close.restype = None
    lib.sdata_count.argtypes = [ctypes.c_void_p]
    lib.sdata_count.restype = ctypes.c_uint64
    lib.sdata_reset.argtypes = [ctypes.c_void_p]
    lib.sdata_reset.restype = None
    lib.sdata_shuffle.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.sdata_shuffle.restype = None
    lib.sdata_last_error.argtypes = []
    lib.sdata_last_error.restype = ctypes.c_char_p
    # handle, batch_size, mirror_prob_pct, stm_idx, stm_off, nstm_idx, nstm_off,
    # max_indices, out_stm_len, out_nstm_len, buckets, scores, wdls
    lib.sdata_next_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                     _i32p, _i64p, _i32p, _i64p, ctypes.c_int32, _i32p, _i32p,
                                     _i64p, _f32p, _f32p]
    lib.sdata_next_batch.restype = ctypes.c_int
    if hasattr(lib, 'sdata_next_batch_with_refs'):
        lib.sdata_next_batch_with_refs.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            _i32p, _i64p, _i32p, _i64p, ctypes.c_int32, _i32p, _i32p,
            _i64p, _f32p, _f32p, _u64p]
        lib.sdata_next_batch_with_refs.restype = ctypes.c_int
    if hasattr(lib, 'sdata_stream_open'):
        lib.sdata_stream_open.argtypes = [
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int]
        lib.sdata_stream_open.restype = ctypes.c_void_p
        lib.sdata_stream_close.argtypes = [ctypes.c_void_p]
        lib.sdata_stream_close.restype = None
        lib.sdata_stream_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            _i32p, _i64p, _i32p, _i64p, ctypes.c_int32, _i32p, _i32p,
            _i64p, _f32p, _f32p, _i64p]
        lib.sdata_stream_batch.restype = ctypes.c_int
    if hasattr(lib, 'sdata_mpv_open'):
        lib.sdata_mpv_open.argtypes = [
            ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
        lib.sdata_mpv_open.restype = ctypes.c_void_p
        lib.sdata_mpv_close.argtypes = [ctypes.c_void_p]
        lib.sdata_mpv_close.restype = None
        lib.sdata_mpv_count.argtypes = [ctypes.c_void_p]
        lib.sdata_mpv_count.restype = ctypes.c_uint64
        lib.sdata_mpv_reset.argtypes = [ctypes.c_void_p]
        lib.sdata_mpv_reset.restype = None
        lib.sdata_mpv_shuffle.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.sdata_mpv_shuffle.restype = None
        _mpv_tail = [
            _i32p, _i64p, _i32p, _i64p, ctypes.c_int32,
            _i32p, _i32p, _i32p, _i64p,
            _f32p, _f32p, _f32p, _f32p,
            _i32p, _i64p, _f32p, _f32p,
            _i64p, _i64p, _i64p, _i64p,
        ]
        lib.sdata_mpv_next_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, *_mpv_tail]
        lib.sdata_mpv_next_batch.restype = ctypes.c_int
        lib.sdata_mpv_stream_open.argtypes = [
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int]
        lib.sdata_mpv_stream_open.restype = ctypes.c_void_p
        lib.sdata_mpv_stream_close.argtypes = [ctypes.c_void_p]
        lib.sdata_mpv_stream_close.restype = None
        lib.sdata_mpv_stream_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, *_mpv_tail]
        lib.sdata_mpv_stream_batch.restype = ctypes.c_int
    return lib


class SdataError(ValueError):
    """ローダーが .sdata を開けなかった（開けない、112 バイトの倍数でない、値域外の記録がある）。"""


class _BatchBuffers:
    """C ローダーへ渡す事前確保バッファ 1 スロット。"""
    __slots__ = ('stm_idx', 'nstm_idx', 'stm_off', 'nstm_off', 'buckets', 'scores', 'wdls', 'refs')

    def __init__(self, batch_size, max_indices, with_refs):
        self.stm_idx = np.empty(max_indices, dtype=np.int32)
        self.nstm_idx = np.empty(max_indices, dtype=np.int32)
        self.stm_off = np.empty(batch_size, dtype=np.int64)
        self.nstm_off = np.empty(batch_size, dtype=np.int64)
        self.buckets = np.empty(batch_size, dtype=np.int64)
        self.scores = np.empty(batch_size, dtype=np.float32)
        self.wdls = np.empty(batch_size, dtype=np.float32)
        self.refs = np.empty(batch_size, dtype=np.uint64) if with_refs else None


class SdataReader:
    """検証は game_id % 100 < val_percent の対局。weights は訓練集合のファイル別抽出倍率。"""

    def __init__(self, lib, paths, batch_size, validation, val_percent, mirror_prob_pct, seed, weights=None,
                 return_refs=False):
        if return_refs and not hasattr(lib, 'sdata_next_batch_with_refs'):
            raise SdataError('Rebuild the shidare_sdata target for TD sidecar refs (sdata_next_batch_with_refs missing)')
        self.lib = lib
        self.return_refs = return_refs
        encoded = [str(path).encode('utf-8') for path in paths]
        files = (ctypes.c_char_p * len(encoded))(*encoded)
        if weights is None:
            self.handle = lib.sdata_open(files, len(files), int(validation), val_percent, seed)
        else:
            if validation or len(weights) != len(files) or not all(np.isfinite(w) and w >= 0 for w in weights):
                raise ValueError('Expected one finite, nonnegative weight per training file')
            if not hasattr(lib, 'sdata_open_weighted'):
                raise SdataError('Rebuild the shidare_sdata target for weighted sampling')
            self.handle = lib.sdata_open_weighted(files, len(files), val_percent, seed,
                                                  (ctypes.c_double * len(files))(*weights))
        if not self.handle:
            raise SdataError(lib.sdata_last_error().decode('utf-8', 'replace'))
        self.count = int(lib.sdata_count(self.handle))
        self.file_epoch_counts = ([int(lib.sdata_file_epoch_count(self.handle, i)) for i in range(len(files))]
                                  if hasattr(lib, 'sdata_file_epoch_count') else None)
        if batch_size <= 0:
            raise ValueError(f'batch_size must be positive: {batch_size}')
        max_indices = batch_size * MAX_FEATURES_PER_POSITION
        if max_indices > 0x7FFFFFFF:
            raise ValueError(f'batch_size={batch_size} exceeds int32 feature buffer limit')
        self.batch_size = batch_size
        self.mirror_prob_pct = mirror_prob_pct
        self.max_indices = max_indices
        self._scratch = _BatchBuffers(batch_size, self.max_indices, return_refs)

    def close(self):
        if self.handle:
            self.lib.sdata_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def shuffle(self, seed):
        self.lib.sdata_shuffle(self.handle, seed)

    def reset(self):
        self.lib.sdata_reset(self.handle)

    def _fill_batch(self, buf, *, copy):
        stm_len, nstm_len = ctypes.c_int32(0), ctypes.c_int32(0)
        if self.return_refs:
            n = self.lib.sdata_next_batch_with_refs(
                self.handle, self.batch_size, self.mirror_prob_pct,
                buf.stm_idx.ctypes.data_as(_i32p), buf.stm_off.ctypes.data_as(_i64p),
                buf.nstm_idx.ctypes.data_as(_i32p), buf.nstm_off.ctypes.data_as(_i64p), self.max_indices,
                ctypes.byref(stm_len), ctypes.byref(nstm_len),
                buf.buckets.ctypes.data_as(_i64p), buf.scores.ctypes.data_as(_f32p), buf.wdls.ctypes.data_as(_f32p),
                buf.refs.ctypes.data_as(_u64p))
            if n < 0:
                reason = self.lib.sdata_last_error().decode('utf-8', 'replace')
                raise SdataError(reason or 'sdata_next_batch_with_refs failed')
            if n == 0:
                return None
            arrays = (buf.stm_idx[:stm_len.value], buf.stm_off[:n], buf.nstm_idx[:nstm_len.value], buf.nstm_off[:n],
                      buf.buckets[:n], buf.scores[:n], buf.wdls[:n], buf.refs[:n])
            return tuple(a.copy() for a in arrays) if copy else arrays
        n = self.lib.sdata_next_batch(
            self.handle, self.batch_size, self.mirror_prob_pct,
            buf.stm_idx.ctypes.data_as(_i32p), buf.stm_off.ctypes.data_as(_i64p),
            buf.nstm_idx.ctypes.data_as(_i32p), buf.nstm_off.ctypes.data_as(_i64p), self.max_indices,
            ctypes.byref(stm_len), ctypes.byref(nstm_len),
            buf.buckets.ctypes.data_as(_i64p), buf.scores.ctypes.data_as(_f32p), buf.wdls.ctypes.data_as(_f32p))
        if n < 0:
            reason = self.lib.sdata_last_error().decode('utf-8', 'replace')
            raise SdataError(reason or 'sdata_next_batch failed')
        if n == 0:
            return None
        arrays = (buf.stm_idx[:stm_len.value], buf.stm_off[:n], buf.nstm_idx[:nstm_len.value], buf.nstm_off[:n],
                  buf.buckets[:n], buf.scores[:n], buf.wdls[:n])
        return tuple(a.copy() for a in arrays) if copy else arrays

    def next_batch(self):
        """(stm_idx, stm_off, nstm_idx, nstm_off, buckets, scores_cp, wdls[, refs])、終わりなら None。"""
        return self._fill_batch(self._scratch, copy=True)

    def batches(self, prefetch=4, *, reuse_buffers=False):
        """別スレッドで先読みしながら現在の順序でバッチを返す。

        reuse_buffers=True は prefetch+2 個の事前確保リングバッファを再利用しコピーを省く
        （呼び出し側が 1 バッチずつ消費する学習ループ向け）。既定 False は独立配列を返す。
        """
        pending, done, error_tag, stop = queue.Queue(maxsize=prefetch), object(), object(), threading.Event()
        ring = ([_BatchBuffers(self.batch_size, self.max_indices, self.return_refs)
                 for _ in range(prefetch + 2)]
                if reuse_buffers and hasattr(self, 'max_indices') else None)

        def produce():
            slot = 0
            try:
                while not stop.is_set():
                    if ring is not None:
                        batch = self._fill_batch(ring[slot], copy=False)
                        slot = (slot + 1) % len(ring)
                    else:
                        batch = self.next_batch()
                    if batch is None:
                        break
                    pending.put(batch)
            except BaseException as exc:
                pending.put((error_tag, exc))
            finally:
                pending.put(done)

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        try:
            while (item := pending.get()) is not done:
                if isinstance(item, tuple) and len(item) == 2 and item[0] is error_tag:
                    raise item[1]
                yield item
        finally:
            stop.set()
            # 生産側が満杯の queue で待っていれば空けて終了させる。
            while thread.is_alive():
                try:
                    pending.get(timeout=.1)
                except queue.Empty:
                    pass
            thread.join()


class _StreamBuffers:
    """SdataStream ワーカースレッド用の事前確保リングバッファ 1 スロット。"""
    __slots__ = ('stm_idx', 'nstm_idx', 'stm_off', 'nstm_off', 'buckets', 'scores', 'wdls', 'sources')

    def __init__(self, batch_size, max_indices, with_sources):
        self.stm_idx = np.empty(max_indices, dtype=np.int32)
        self.nstm_idx = np.empty(max_indices, dtype=np.int32)
        self.stm_off = np.empty(batch_size, dtype=np.int64)
        self.nstm_off = np.empty(batch_size, dtype=np.int64)
        self.buckets = np.empty(batch_size, dtype=np.int64)
        self.scores = np.empty(batch_size, dtype=np.float32)
        self.wdls = np.empty(batch_size, dtype=np.float32)
        self.sources = np.empty(batch_size, dtype=np.int64) if with_sources else None


class SdataStream:
    """1 億局面規模の事前シャッフル済み .sdata 群を一定メモリ（MADV_SEQUENTIAL）で並列先読みする無限ストリーム。"""

    def __init__(self, lib, paths, batch_size, *, weights=None, mirror_prob_pct=50, seed=1,
                 threads=3, ring=4, return_sources=False):
        if not hasattr(lib, 'sdata_stream_open'):
            raise SdataError('Rebuild the shidare_sdata target for streaming (sdata_stream_open missing)')
        if not paths:
            raise ValueError('paths must not be empty')
        if batch_size <= 0:
            raise ValueError(f'batch_size must be positive: {batch_size}')
        if threads <= 0 or ring <= 0:
            raise ValueError('threads and ring must be positive')
        max_indices = batch_size * MAX_FEATURES_PER_POSITION
        if max_indices > 0x7FFFFFFF:
            raise ValueError(f'batch_size={batch_size} exceeds int32 feature buffer limit')
        if weights is not None:
            if len(weights) != len(paths) or not all(np.isfinite(w) and w >= 0 for w in weights):
                raise ValueError('Expected one finite, nonnegative weight per stream file')
            if sum(weights) <= 0:
                raise ValueError('Sum of stream weights must be positive')

        self.lib = lib
        self.batch_size = batch_size
        self.max_indices = max_indices
        self.return_sources = return_sources
        self.file_counts = [Path(p).stat().st_size // SDATA_DTYPE.itemsize for p in paths]
        self.total_records = sum(self.file_counts)

        encoded = [str(p).encode('utf-8') for p in paths]
        c_files = (ctypes.c_char_p * len(encoded))(*encoded)
        c_weights = (ctypes.c_double * len(weights))(*weights) if weights is not None else None

        self._handles = []
        self._threads = []
        self._stop = threading.Event()
        self._ready = queue.Queue(maxsize=threads * ring)
        self._error_tag = object()

        try:
            for part in range(threads):
                handle = lib.sdata_stream_open(
                    c_files, c_weights, len(encoded), part, threads, int(seed), int(mirror_prob_pct))
                if not handle:
                    reason = lib.sdata_last_error().decode('utf-8', 'replace')
                    raise SdataError(reason or 'sdata_stream_open failed')
                self._handles.append(handle)
        except BaseException:
            for handle in self._handles:
                lib.sdata_stream_close(handle)
            self._handles.clear()
            raise

        for handle in self._handles:
            free_q = queue.Queue()
            for _ in range(ring):
                free_q.put(_StreamBuffers(batch_size, max_indices, return_sources))
            worker = threading.Thread(target=self._produce, args=(handle, free_q), daemon=True)
            worker.start()
            self._threads.append(worker)

    def _produce(self, handle, free_q):
        while not self._stop.is_set():
            try:
                buf = free_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if self._stop.is_set():
                break
            stm_len, nstm_len = ctypes.c_int32(0), ctypes.c_int32(0)
            src_ptr = buf.sources.ctypes.data_as(_i64p) if self.return_sources else ctypes.cast(0, _i64p)
            n = self.lib.sdata_stream_batch(
                handle, self.batch_size,
                buf.stm_idx.ctypes.data_as(_i32p), buf.stm_off.ctypes.data_as(_i64p),
                buf.nstm_idx.ctypes.data_as(_i32p), buf.nstm_off.ctypes.data_as(_i64p),
                self.max_indices, ctypes.byref(stm_len), ctypes.byref(nstm_len),
                buf.buckets.ctypes.data_as(_i64p), buf.scores.ctypes.data_as(_f32p),
                buf.wdls.ctypes.data_as(_f32p), src_ptr)
            if n <= 0:
                reason = self.lib.sdata_last_error().decode('utf-8', 'replace')
                item = (self._error_tag, SdataError(reason or 'sdata_stream_batch failed'))
            else:
                item = (n, stm_len.value, nstm_len.value, buf, free_q)
            while not self._stop.is_set():
                try:
                    self._ready.put(item, timeout=0.05)
                    break
                except queue.Full:
                    continue
            if isinstance(item, tuple) and len(item) == 2 and item[0] is self._error_tag:
                break

    def close(self):
        self._stop.set()
        for worker in self._threads:
            while worker.is_alive():
                try:
                    self._ready.get_nowait()
                except queue.Empty:
                    pass
                worker.join(timeout=0.05)
        self._threads.clear()
        for handle in self._handles:
            self.lib.sdata_stream_close(handle)
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __iter__(self):
        while not self._stop.is_set():
            try:
                item = self._ready.get(timeout=0.1)
            except queue.Empty:
                if not any(w.is_alive() for w in self._threads):
                    break
                continue
            if isinstance(item, tuple) and len(item) == 2 and item[0] is self._error_tag:
                raise item[1]
            n, stm_len, nstm_len, buf, free_q = item
            try:
                if self.return_sources:
                    yield (buf.stm_idx[:stm_len], buf.stm_off[:n],
                           buf.nstm_idx[:nstm_len], buf.nstm_off[:n],
                           buf.buckets[:n], buf.scores[:n], buf.wdls[:n], buf.sources[:n])
                else:
                    yield (buf.stm_idx[:stm_len], buf.stm_off[:n],
                           buf.nstm_idx[:nstm_len], buf.nstm_off[:n],
                           buf.buckets[:n], buf.scores[:n], buf.wdls[:n])
            finally:
                if not self._stop.is_set():
                    free_q.put(buf)


class _MpvBatchBuffers:
    """MultiPV 兄弟グループバッチ用の事前確保バッファ 1 スロット。"""
    __slots__ = (
        'stm_idx', 'nstm_idx', 'stm_off', 'nstm_off', 'buckets',
        'root_scores', 'root_wdls', 'root_statics', 'root_qsearches',
        'child_counts', 'child_pos_idx', 'child_signs', 'child_scores',
        'best_to_sq', 'best_from_drop', 'best_action', 'child_to_sq',
    )

    def __init__(self, group_batch_size, max_indices):
        max_pos = 5 * group_batch_size
        self.stm_idx = np.empty(max_indices, dtype=np.int32)
        self.nstm_idx = np.empty(max_indices, dtype=np.int32)
        self.stm_off = np.empty(max_pos, dtype=np.int64)
        self.nstm_off = np.empty(max_pos, dtype=np.int64)
        self.buckets = np.empty(max_pos, dtype=np.int64)
        self.root_scores = np.empty(group_batch_size, dtype=np.float32)
        self.root_wdls = np.empty(group_batch_size, dtype=np.float32)
        self.root_statics = np.empty(group_batch_size, dtype=np.float32)
        self.root_qsearches = np.empty(group_batch_size, dtype=np.float32)
        self.child_counts = np.empty(group_batch_size, dtype=np.int32)
        self.child_pos_idx = np.empty((group_batch_size, 4), dtype=np.int64)
        self.child_signs = np.empty((group_batch_size, 4), dtype=np.float32)
        self.child_scores = np.empty((group_batch_size, 4), dtype=np.float32)
        self.best_to_sq = np.empty(group_batch_size, dtype=np.int64)
        self.best_from_drop = np.empty(group_batch_size, dtype=np.int64)
        self.best_action = np.empty(group_batch_size, dtype=np.int64)
        self.child_to_sq = np.empty((group_batch_size, 4), dtype=np.int64)

    def slice_dict(self, g, num_pos, stm_len, nstm_len, *, copy):
        out = {
            'num_groups': g,
            'stm_idx': self.stm_idx[:stm_len],
            'stm_off': self.stm_off[:num_pos],
            'nstm_idx': self.nstm_idx[:nstm_len],
            'nstm_off': self.nstm_off[:num_pos],
            'buckets': self.buckets[:num_pos],
            'root_scores': self.root_scores[:g],
            'root_wdls': self.root_wdls[:g],
            'root_statics': self.root_statics[:g],
            'root_qsearches': self.root_qsearches[:g],
            'child_counts': self.child_counts[:g],
            'child_pos_idx': self.child_pos_idx[:g],
            'child_signs': self.child_signs[:g],
            'child_scores': self.child_scores[:g],
            'best_to_sq': self.best_to_sq[:g],
            'best_from_drop': self.best_from_drop[:g],
            'best_action': self.best_action[:g],
            'child_to_sq': self.child_to_sq[:g],
        }
        if copy:
            return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in out.items()}
        return out


class MpvReader:
    """584B .mpv MultiPV グループ記録の検証・エポック順次読み込み器。"""

    def __init__(self, lib, paths, group_batch_size, validation=False, val_percent=0, mirror_prob_pct=0, seed=1):
        if not hasattr(lib, 'sdata_mpv_open'):
            raise SdataError('Rebuild shidare_sdata target for MultiPV groups (sdata_mpv_open missing)')
        if group_batch_size <= 0:
            raise ValueError(f'group_batch_size must be positive: {group_batch_size}')
        max_indices = 5 * group_batch_size * MAX_FEATURES_PER_POSITION
        if max_indices > 0x7FFFFFFF:
            raise ValueError(f'group_batch_size={group_batch_size} exceeds int32 feature buffer limit')
        self.lib = lib
        encoded = [str(p).encode('utf-8') for p in paths]
        c_files = (ctypes.c_char_p * len(encoded))(*encoded)
        self.handle = lib.sdata_mpv_open(c_files, len(encoded), int(validation), int(val_percent), int(seed))
        if not self.handle:
            raise SdataError(lib.sdata_last_error().decode('utf-8', 'replace'))
        self.count = int(lib.sdata_mpv_count(self.handle))
        self.group_batch_size = group_batch_size
        self.mirror_prob_pct = mirror_prob_pct
        self.max_indices = max_indices
        self._scratch = _MpvBatchBuffers(group_batch_size, max_indices)

    def close(self):
        if self.handle:
            self.lib.sdata_mpv_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def reset(self):
        self.lib.sdata_mpv_reset(self.handle)

    def shuffle(self, seed):
        self.lib.sdata_mpv_shuffle(self.handle, int(seed))

    def next_batch(self, *, copy=True):
        buf = self._scratch
        num_pos, stm_len, nstm_len = ctypes.c_int32(0), ctypes.c_int32(0), ctypes.c_int32(0)
        g = self.lib.sdata_mpv_next_batch(
            self.handle, self.group_batch_size, self.mirror_prob_pct,
            buf.stm_idx.ctypes.data_as(_i32p), buf.stm_off.ctypes.data_as(_i64p),
            buf.nstm_idx.ctypes.data_as(_i32p), buf.nstm_off.ctypes.data_as(_i64p),
            self.max_indices,
            ctypes.byref(num_pos), ctypes.byref(stm_len), ctypes.byref(nstm_len),
            buf.buckets.ctypes.data_as(_i64p),
            buf.root_scores.ctypes.data_as(_f32p), buf.root_wdls.ctypes.data_as(_f32p),
            buf.root_statics.ctypes.data_as(_f32p), buf.root_qsearches.ctypes.data_as(_f32p),
            buf.child_counts.ctypes.data_as(_i32p), buf.child_pos_idx.ctypes.data_as(_i64p),
            buf.child_signs.ctypes.data_as(_f32p), buf.child_scores.ctypes.data_as(_f32p),
            buf.best_to_sq.ctypes.data_as(_i64p), buf.best_from_drop.ctypes.data_as(_i64p),
            buf.best_action.ctypes.data_as(_i64p), buf.child_to_sq.ctypes.data_as(_i64p),
        )
        if g < 0:
            reason = self.lib.sdata_last_error().decode('utf-8', 'replace')
            raise SdataError(reason or 'sdata_mpv_next_batch failed')
        if g == 0:
            return None
        return buf.slice_dict(g, num_pos.value, stm_len.value, nstm_len.value, copy=copy)

    def batches(self):
        while (b := self.next_batch(copy=True)) is not None:
            yield b


class MpvStream:
    """584B .mpv MultiPV 兄弟グループ記録を並列先読みする一定メモリストリーム。"""

    def __init__(self, lib, paths, group_batch_size, *, weights=None, mirror_prob_pct=50,
                 seed=1, threads=2, ring=4):
        if not hasattr(lib, 'sdata_mpv_stream_open'):
            raise SdataError('Rebuild shidare_sdata target for MultiPV streaming (sdata_mpv_stream_open missing)')
        if not paths:
            raise ValueError('paths must not be empty')
        if group_batch_size <= 0 or threads <= 0 or ring <= 0:
            raise ValueError('group_batch_size, threads, and ring must be positive')
        max_indices = 5 * group_batch_size * MAX_FEATURES_PER_POSITION
        if max_indices > 0x7FFFFFFF:
            raise ValueError(f'group_batch_size={group_batch_size} exceeds int32 feature buffer limit')
        if weights is not None:
            if len(weights) != len(paths) or not all(np.isfinite(w) and w >= 0 for w in weights) or sum(weights) <= 0:
                raise ValueError('Expected finite, nonnegative stream weights with positive sum')

        self.lib = lib
        self.group_batch_size = group_batch_size
        self.max_indices = max_indices
        self.file_counts = [Path(p).stat().st_size // SDATA_MPV_DTYPE.itemsize for p in paths]
        self.total_groups = sum(self.file_counts)

        encoded = [str(p).encode('utf-8') for p in paths]
        c_files = (ctypes.c_char_p * len(encoded))(*encoded)
        c_weights = (ctypes.c_double * len(weights))(*weights) if weights is not None else None

        self._handles = []
        self._threads = []
        self._stop = threading.Event()
        self._ready = queue.Queue(maxsize=threads * ring)
        self._error_tag = object()

        try:
            for part in range(threads):
                handle = lib.sdata_mpv_stream_open(
                    c_files, c_weights, len(encoded), part, threads, int(seed), int(mirror_prob_pct))
                if not handle:
                    reason = lib.sdata_last_error().decode('utf-8', 'replace')
                    raise SdataError(reason or 'sdata_mpv_stream_open failed')
                self._handles.append(handle)
        except BaseException:
            for handle in self._handles:
                lib.sdata_mpv_stream_close(handle)
            self._handles.clear()
            raise

        for handle in self._handles:
            free_q = queue.Queue()
            for _ in range(ring):
                free_q.put(_MpvBatchBuffers(group_batch_size, max_indices))
            worker = threading.Thread(target=self._produce, args=(handle, free_q), daemon=True)
            worker.start()
            self._threads.append(worker)

    def _produce(self, handle, free_q):
        while not self._stop.is_set():
            try:
                buf = free_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if self._stop.is_set():
                break
            num_pos, stm_len, nstm_len = ctypes.c_int32(0), ctypes.c_int32(0), ctypes.c_int32(0)
            g = self.lib.sdata_mpv_stream_batch(
                handle, self.group_batch_size,
                buf.stm_idx.ctypes.data_as(_i32p), buf.stm_off.ctypes.data_as(_i64p),
                buf.nstm_idx.ctypes.data_as(_i32p), buf.nstm_off.ctypes.data_as(_i64p),
                self.max_indices,
                ctypes.byref(num_pos), ctypes.byref(stm_len), ctypes.byref(nstm_len),
                buf.buckets.ctypes.data_as(_i64p),
                buf.root_scores.ctypes.data_as(_f32p), buf.root_wdls.ctypes.data_as(_f32p),
                buf.root_statics.ctypes.data_as(_f32p), buf.root_qsearches.ctypes.data_as(_f32p),
                buf.child_counts.ctypes.data_as(_i32p), buf.child_pos_idx.ctypes.data_as(_i64p),
                buf.child_signs.ctypes.data_as(_f32p), buf.child_scores.ctypes.data_as(_f32p),
                buf.best_to_sq.ctypes.data_as(_i64p), buf.best_from_drop.ctypes.data_as(_i64p),
                buf.best_action.ctypes.data_as(_i64p), buf.child_to_sq.ctypes.data_as(_i64p),
            )
            if g <= 0:
                reason = self.lib.sdata_last_error().decode('utf-8', 'replace')
                item = (self._error_tag, SdataError(reason or 'sdata_mpv_stream_batch failed'))
            else:
                item = (g, num_pos.value, stm_len.value, nstm_len.value, buf, free_q)
            while not self._stop.is_set():
                try:
                    self._ready.put(item, timeout=0.05)
                    break
                except queue.Full:
                    continue
            if isinstance(item, tuple) and len(item) == 2 and item[0] is self._error_tag:
                break

    def close(self):
        self._stop.set()
        for worker in self._threads:
            while worker.is_alive():
                try:
                    self._ready.get_nowait()
                except queue.Empty:
                    pass
                worker.join(timeout=0.05)
        self._threads.clear()
        for handle in self._handles:
            self.lib.sdata_mpv_stream_close(handle)
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __iter__(self):
        while not self._stop.is_set():
            try:
                item = self._ready.get(timeout=0.1)
            except queue.Empty:
                if not any(w.is_alive() for w in self._threads):
                    break
                continue
            if isinstance(item, tuple) and len(item) == 2 and item[0] is self._error_tag:
                raise item[1]
            g, num_pos, stm_len, nstm_len, buf, free_q = item
            try:
                yield buf.slice_dict(g, num_pos, stm_len, nstm_len, copy=False)
            finally:
                if not self._stop.is_set():
                    free_q.put(buf)
