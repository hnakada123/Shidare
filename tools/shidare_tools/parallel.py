"""スレッド並列実行とリソース再利用・異常時中断付きワーカープール。"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading


def parallel_jobs(jobs, function, workers):
    """jobs を最大 workers スレッドで実行し、完了順に (job, result) を返す。"""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, job): job for job in jobs}
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise


class WorkerPool:
    """スレッドごとにリソース（Engine/Referee 等）を再利用し、中断時に全リソースを強制停止するプール。

    Ctrl-C や兄弟ワーカーの例外発生時に、未開始の Future を cancel するだけでなく稼働中の
    リソース（LineProcess 等）も即座に close() してタイムアウト待ちを防ぐ。
    """

    def __init__(self, workers, factory=None, *, close=None):
        self.workers = workers
        self._factory = factory
        self._close = close or (lambda resource: resource.close())
        self._local = threading.local()
        self._lock = threading.Lock()
        self._resources = []
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=workers)

    @property
    def resources(self):
        with self._lock:
            return list(self._resources)

    def _resource(self):
        if self._factory is None:
            return None
        resource = getattr(self._local, 'resource', None)
        if resource is None:
            with self._lock:
                if self._closed:
                    raise RuntimeError('WorkerPool is closed')
            resource = self._factory()
            with self._lock:
                if self._closed:
                    self._close_one(resource)
                    raise RuntimeError('WorkerPool is closed')
                self._resources.append(resource)
            self._local.resource = resource
        return resource

    def _close_one(self, resource):
        try:
            self._close(resource)
        except Exception:
            pass

    def close_resources(self):
        with self._lock:
            self._closed = True
            active = list(self._resources)
            self._resources.clear()
        for resource in active:
            self._close_one(resource)

    def close(self):
        self.close_resources()
        self._executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _invoke(self, fn, job):
        if self._factory is None:
            return fn(job)
        return fn(self._resource(), job)

    def map(self, jobs, fn):
        """入力順を保った結果リストを返す。例外・中断時は全ワーカー資源を閉じて即座に抜ける。"""
        items = list(jobs)
        if not items:
            return []
        futures = [self._executor.submit(self._invoke, fn, job) for job in items]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            self.close_resources()
            raise

    def imap_unordered(self, jobs, fn):
        """完了順に (job, result) を返す。例外・中断時は全ワーカー資源を閉じて即座に抜ける。"""
        futures = {self._executor.submit(self._invoke, fn, job): job for job in jobs}
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            self.close_resources()
            raise
