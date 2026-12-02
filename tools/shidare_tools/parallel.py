"""スレッドで並列に仕事を回し、終わった順に結果を返す。"""
from concurrent.futures import ThreadPoolExecutor, as_completed


def parallel_jobs(jobs, function, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, job): job for job in jobs}
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
