#!/usr/bin/env python3
"""Generate reproducible, resumable teacher shards with parallel USI processes.

--games is the number of games PER SHARD. --output is a directory. Each shard
has a distinct seed/source_game namespace and is frozen with its model hashes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from build_book import digest_file, positive
from generate_teacher import argument_parser, generate
from match_book import frozen_manifest
from match_search import option_files


def run(args):
    if args.positions or args.force:
        raise ValueError('Batch generation uses self-play and immutable shards; omit --positions/--force')
    if args.shards < 1 or args.workers < 1:
        raise ValueError('Shard and worker counts must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    # A second invocation must not race a producer writing the same shard.
    with (args.output / '.lock').open('a') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                if lock.tell() == 0:
                    lock.write('0'); lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError('Another generator is using this output directory') from None
        options = dict(option.split('=', 1) for option in args.option)
        files = option_files(options)
        sources = {str(path.resolve()): digest_file(path) for path in (
            args.engine, args.referee, Path(__file__), Path(__file__).with_name('generate_teacher.py'),
            Path(__file__).with_name('match_search.py'), Path(__file__).with_name('match_book.py'),
            Path(__file__).with_name('build_book.py'))}
        sources.update(files)
        settings = {k: v for k, v in vars(args).items() if k not in ('workers', 'output', 'force')}
        settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in settings.items()}
        manifest = dict(schema_version=1, settings=settings, sources=sources)
        frozen_manifest(args.output / 'manifest.json', manifest)

        def shard(index):
            settings = vars(args).copy()
            settings.update(output=args.output / f'shard-{index:06d}.jsonl', seed=args.seed + index)
            child = argparse.Namespace(**settings)
            report_path = child.output.with_suffix('.jsonl.json')
            if child.output.exists() and report_path.exists():
                report = json.loads(report_path.read_text())
                if (digest_file(child.output) != report['data_sha256'] or report['seed'] != child.seed
                        or report['engine_sha256'] != sources[str(args.engine.resolve())]):
                    raise ValueError(f'Cached shard mismatch: {child.output}')
                return report
            if child.output.exists():
                # Recover the data/manifest rename gap by regenerating only this shard.
                child.force = True
            return generate(child)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            reports = list(pool.map(shard, range(args.shards)))
        if any(digest_file(Path(path)) != digest for path, digest in sources.items()):
            raise RuntimeError('Teacher binary/model or generator changed during generation')
        result = dict(shards=args.shards, positions=sum(r['positions'] for r in reports),
                      source_manifest=manifest, data_sha256=[r['data_sha256'] for r in reports])
        temporary = args.output / 'summary.json.tmp'
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(args.output / 'summary.json')
        print(json.dumps({k: result[k] for k in ('shards', 'positions')}), flush=True)
        return result


if __name__ == '__main__':
    parser = argument_parser()
    parser.description = __doc__
    parser.add_argument('--shards', type=positive, default=8)
    parser.add_argument('--workers', type=positive, default=4)
    run(parser.parse_args())
