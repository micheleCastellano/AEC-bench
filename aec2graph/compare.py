"""Comparison table of all evaluated runs (every ``metrics.json`` below ``--results``)::

    aec2graph-compare                                    # results/<method>/<run>/metrics.json, all sources
    aec2graph-compare --source 6000 --csv comparison.csv
    aec2graph-compare --level plans_excl
"""
import argparse
import csv
import glob
import json
import os

from .metrics import SUMMARY_KEYS
from .pipeline import LEVELS, format_table


def collect(results_dir, level, source):
    """``{run name: summary}`` for every ``metrics.json`` with the requested level and source."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(results_dir, '**', 'metrics.json'), recursive=True)):
        with open(path) as f:
            summary = json.load(f).get(level, {}).get(source)
        if summary is not None:
            runs[os.path.relpath(os.path.dirname(path), results_dir).replace(os.sep, '/')] = summary
    return runs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', default='./results')
    p.add_argument('--level', default=LEVELS[0], choices=LEVELS)
    p.add_argument('--source', default='all', help="'all' or a source (file name prefix)")
    p.add_argument('--csv', default=None, help='also write the table to this CSV file')
    args = p.parse_args(argv)

    runs = collect(args.results, args.level, args.source)
    if not runs:
        raise SystemExit(f'no {args.level} results for source {args.source!r} below {args.results}')
    print(format_table(f'{args.level} | {args.source}', runs, name_header='run'))
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(('run',) + SUMMARY_KEYS + ('n_graphs',))
            for name, r in runs.items():
                w.writerow((name,) + tuple(r[k] for k in SUMMARY_KEYS) + (r['n_graphs'],))


if __name__ == '__main__':
    main()
