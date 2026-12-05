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

_i32p, _i64p, _u64p, _f32p = (ctypes.POINTER(t) for t in (ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float))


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
    return lib


class SdataError(ValueError):
    """ローダーが .sdata を開けなかった（開けない、112 バイトの倍数でない、値域外の記録がある）。"""


class SdataReader:
    """検証は game_id % 100 < val_percent の対局。weights は訓練集合のファイル別抽出倍率。"""

    def __init__(self, lib, paths, batch_size, validation, val_percent, mirror_prob_pct, seed, weights=None,
                 return_refs=False):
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
        self.batch_size = batch_size
        self.mirror_prob_pct = mirror_prob_pct
        self.max_indices = batch_size * MAX_FEATURES_PER_POSITION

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

    def next_batch(self):
        """(stm_idx, stm_off, nstm_idx, nstm_off, buckets, scores_cp, wdls)、終わりなら None。"""
        stm_idx = np.empty(self.max_indices, dtype=np.int32)
        nstm_idx = np.empty(self.max_indices, dtype=np.int32)
        stm_off = np.empty(self.batch_size, dtype=np.int64)
        nstm_off = np.empty(self.batch_size, dtype=np.int64)
        buckets = np.empty(self.batch_size, dtype=np.int64)
        scores = np.empty(self.batch_size, dtype=np.float32)
        wdls = np.empty(self.batch_size, dtype=np.float32)
        stm_len, nstm_len = ctypes.c_int32(0), ctypes.c_int32(0)
        if self.return_refs:
            refs = np.empty(self.batch_size, dtype=np.uint64)
            n = self.lib.sdata_next_batch_with_refs(
                self.handle, self.batch_size, self.mirror_prob_pct,
                stm_idx.ctypes.data_as(_i32p), stm_off.ctypes.data_as(_i64p),
                nstm_idx.ctypes.data_as(_i32p), nstm_off.ctypes.data_as(_i64p), self.max_indices,
                ctypes.byref(stm_len), ctypes.byref(nstm_len),
                buckets.ctypes.data_as(_i64p), scores.ctypes.data_as(_f32p), wdls.ctypes.data_as(_f32p),
                refs.ctypes.data_as(_u64p))
            if n <= 0:
                return None
            return (stm_idx[:stm_len.value], stm_off[:n], nstm_idx[:nstm_len.value], nstm_off[:n],
                    buckets[:n], scores[:n], wdls[:n], refs[:n])
        n = self.lib.sdata_next_batch(
            self.handle, self.batch_size, self.mirror_prob_pct,
            stm_idx.ctypes.data_as(_i32p), stm_off.ctypes.data_as(_i64p),
            nstm_idx.ctypes.data_as(_i32p), nstm_off.ctypes.data_as(_i64p), self.max_indices,
            ctypes.byref(stm_len), ctypes.byref(nstm_len),
            buckets.ctypes.data_as(_i64p), scores.ctypes.data_as(_f32p), wdls.ctypes.data_as(_f32p))
        if n <= 0:
            return None
        return (stm_idx[:stm_len.value], stm_off[:n], nstm_idx[:nstm_len.value], nstm_off[:n],
                buckets[:n], scores[:n], wdls[:n])

    def batches(self, prefetch=4):
        """別スレッドで先読みしながら現在の順序でバッチを返す。"""
        pending, done, stop = queue.Queue(maxsize=prefetch), object(), threading.Event()

        def produce():
            try:
                while not stop.is_set():
                    batch = self.next_batch()
                    if batch is None:
                        break
                    pending.put(batch)
            finally:
                pending.put(done)

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        try:
            while (item := pending.get()) is not done:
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
