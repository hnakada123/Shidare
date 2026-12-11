#!/usr/bin/env python3
"""Generate reproducible, resumable teacher shards with parallel USI processes.

--games is the number of games PER SHARD. --output is a directory. Each shard
has a distinct seed/source_game namespace and is frozen with its model hashes.
"""
import json
from pathlib import Path

from shidare_tools.analysis import generate_teacher_data, teacher_argument_parser
from shidare_tools.cli import parse_usi_options, positive
from shidare_tools.files import (changed_sources, code_fingerprint, digest_file, digest_files, frozen_manifest,
                                 option_files, output_lock, write_json)
from shidare_tools.parallel import WorkerPool


def argument_parser():
    return teacher_argument_parser(__doc__)


def run(args):
    if args.positions or args.force:
        raise ValueError('Batch generation uses self-play and immutable shards; omit --positions/--force')
    if args.shards < 1 or args.workers < 1:
        raise ValueError('Shard and worker counts must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    # A second invocation must not race a producer writing the same shard.
    with output_lock(args.output / '.lock'):
        options = parse_usi_options(args.option)
        files = option_files(options)
        sources = digest_files((args.engine, args.referee))
        sources.update(code_fingerprint(__file__))
        sources.update(files)
        settings = {k: v for k, v in vars(args).items() if k not in ('workers', 'output', 'force')}
        settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in settings.items()}
        manifest = dict(schema_version=1, settings=settings, sources=sources)
        frozen_manifest(args.output / 'manifest.json', manifest)

        def shard(index):
            child = {k: v for k, v in vars(args).items() if k not in ('shards', 'workers')}
            child.update(output=args.output / f'shard-{index:06d}.jsonl', seed=args.seed + index)
            report_path = child['output'].with_suffix('.jsonl.json')
            if child['output'].exists() and report_path.exists():
                report = json.loads(report_path.read_text())
                if (digest_file(child['output']) != report['data_sha256'] or report['seed'] != child['seed']
                        or report['engine_sha256'] != sources[str(args.engine.resolve())]):
                    raise ValueError(f'Cached shard mismatch: {child["output"]}')
                return report
            # A shard file without its report is the data/report rename gap: regenerate only this shard.
            child['force'] = child['output'].exists()
            return generate_teacher_data(entry_file=__file__, **child)

        with WorkerPool(args.workers) as pool:
            reports = pool.map(range(args.shards), shard)
        if changed_sources(sources):
            raise RuntimeError('Teacher binary/model or generator changed during generation')
        result = dict(shards=args.shards, positions=sum(r['positions'] for r in reports),
                      source_manifest=manifest, data_sha256=[r['data_sha256'] for r in reports])
        write_json(args.output / 'summary.json', result)
        print(json.dumps({k: result[k] for k in ('shards', 'positions')}), flush=True)
        return result


if __name__ == '__main__':
    parser = argument_parser()
    parser.add_argument('--shards', type=positive, default=8)
    parser.add_argument('--workers', type=positive, default=4)
    run(parser.parse_args())
