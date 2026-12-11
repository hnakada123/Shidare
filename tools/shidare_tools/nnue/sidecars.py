"""Retrace TD(lambda) .td.i16 サイドカーの読み込み、1:1 件数検証、プロベナンス記録。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..files import digest_file
from ..sdata import SDATA_DTYPE, unpack_refs


class SidecarBundle:
    """--data と 1:1 対応する int16 TD(lambda) サイドカー配列群。

    各非マスク（'-' 以外）サイドカーについて、対応する .sdata ファイルのレコード数と
    厳密一致することを起動時に検証し、manifest 用の SHA-256 を提供する。
    """

    def __init__(self, data_paths, sidecar_paths, dtype=np.int16, cols=1):
        self.data_paths = [Path(p) for p in data_paths]
        self.sidecar_paths = list(sidecar_paths or ())
        self.dtype = np.dtype(dtype)
        self.cols = int(cols)
        self.arrays: list[np.ndarray | None] = []
        self.active_paths: list[Path] = []
        if not self.sidecar_paths:
            return
        if len(self.sidecar_paths) != len(self.data_paths):
            raise ValueError('--td-sidecars must have one entry per --data file (use "-" for files without sidecar)')
        for data_path, raw_sidecar in zip(self.data_paths, self.sidecar_paths):
            if not raw_sidecar or str(raw_sidecar) == '-':
                self.arrays.append(None)
                continue
            sidecar_path = Path(raw_sidecar)
            if not sidecar_path.is_file():
                raise FileNotFoundError(f'TD sidecar not found: {sidecar_path}')
            sdata_bytes = data_path.stat().st_size
            if sdata_bytes == 0 or sdata_bytes % SDATA_DTYPE.itemsize != 0:
                raise ValueError(f'{data_path}: byte size {sdata_bytes} is not a positive multiple of {SDATA_DTYPE.itemsize}')
            expected_records = sdata_bytes // SDATA_DTYPE.itemsize
            elem_bytes = self.dtype.itemsize * self.cols
            sidecar_bytes = sidecar_path.stat().st_size
            if sidecar_bytes != expected_records * elem_bytes:
                raise ValueError(
                    f'TD sidecar {sidecar_path} has {sidecar_bytes} bytes, '
                    f'expected {expected_records * elem_bytes} for {expected_records} records in {data_path}'
                )
            arr = np.memmap(sidecar_path, dtype=self.dtype, mode='r')
            if self.cols > 1:
                arr = arr.reshape(-1, self.cols)
            self.arrays.append(arr)
            self.active_paths.append(sidecar_path)

    @property
    def enabled(self) -> bool:
        return bool(self.active_paths)

    def manifest_entries(self) -> list[str]:
        return [str(Path(p).resolve()) if p and str(p) != '-' else '-' for p in self.sidecar_paths]

    def provenance(self) -> dict[str, str]:
        return {str(path.resolve()): digest_file(path) for path in self.active_paths}

    def gather(self, refs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """packed refs=(file_idx<<40 | rec_idx) からサイドカー値と有効マスクを抽出する。"""
        n = len(refs)
        out = np.zeros((n, self.cols) if self.cols > 1 else (n,), dtype=np.float32)
        mask = np.zeros(n, dtype=np.float32)
        fidxs, ridxs = unpack_refs(refs)
        for fi, arr in enumerate(self.arrays):
            if arr is None:
                continue
            sel = (fidxs == fi)
            if np.any(sel):
                idx = ridxs[sel]
                valid = idx < len(arr)
                if np.any(valid):
                    pos = np.flatnonzero(sel)[valid]
                    out[pos] = arr[idx[valid]].astype(np.float32)
                    mask[pos] = 1.0
        return out, mask
