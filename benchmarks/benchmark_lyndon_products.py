# Copyright 2026 Daniil Shmelev
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

"""Compare signature words and products of Lyndon tensor-log coordinates on the paper splits."""

import argparse
import hashlib
import json
import os
import platform
from itertools import product
from math import factorial
from pathlib import Path
import queue
import subprocess
import sys
import threading
from time import perf_counter, sleep

import numpy as np

from benchmark_signature_tree_order import FOLDERS, peak_rss


def normalize(x):
    x = x - x[:, :1]
    v = abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
    return np.ascontiguousarray(x / np.where(v, v, 1.)[:, None, None])


def factors(word):
    # The smallest nonempty suffix is the final factor in the Lyndon factorisation.
    parts = []
    while word:
        j = min(range(len(word)), key=lambda k: word[k:])
        parts.append(word[j:])
        word = word[:j]
    return parts


def full_correlation(x, residual, degree, method, jobs):
    import pysiglib as ps

    words = [w for h in range(1, degree + 1) for w in product(range(x.shape[-1]), repeat=h)]
    if method != 'signature':
        raw = ps.log_sig(normalize(x), degree, method=0, n_jobs=jobs)
        coords = {w: raw[:, j] * factorial(len(w)) for j, w in enumerate(words)
                  if all(w < w[k:] for k in range(1, len(w)))}
        del raw
        if method == 'log':
            words = list(coords)
    else:
        raw = ps.sig(normalize(x), degree, n_jobs=jobs)
    highest = np.zeros(residual.shape[1])
    for j in range(0, len(words), 128):
        block_words = words[j:j + 128]
        if method == 'products':
            block = np.column_stack([np.prod([coords[u] for u in factors(w)], axis=0) for w in block_words])
        elif method == 'log':
            block = np.column_stack([coords[u] for u in block_words])
        else:
            block = raw[:, j:j + 128] * [factorial(len(w)) for w in block_words]
        highest = np.maximum(highest, abs(block.T @ residual).max(axis=0) / len(x))
    return highest


def independent_columns(x, words, method, jobs):
    import pysiglib as ps

    x = normalize(x)
    if not words:
        return np.empty((len(x), 0))
    if method == 'signature':
        return ps.sig_coef(x, words, n_jobs=jobs) * [factorial(len(w)) for w in words]
    parts = [factors(w) for w in words]
    atoms = {u for fs in parts for u in fs}
    subwords = sorted({u[a:b] for u in atoms for a in range(len(u)) for b in range(a + 1, len(u) + 1)})
    sig = dict(zip(subwords, ps.sig_coef(x, subwords, n_jobs=jobs).T))
    z = {}
    for u in atoms:
        value = sig[u].copy()
        for mask in range(1, 1 << (len(u) - 1)):
            cuts = [0] + [j for j in range(1, len(u)) if mask & (1 << (j - 1))] + [len(u)]
            k = len(cuts) - 1
            value += ((-1)**(k - 1) / k) * np.prod([sig[u[a:b]] for a, b in zip(cuts, cuts[1:])], axis=0)
        z[u] = value * factorial(len(u))
    return np.column_stack([np.prod([z[u] for u in fs], axis=0) for fs in parts])


def worker(args, case, method):
    import pysiglib as ps
    from pysiglib.load_siglib import CPSIG
    from threadpoolctl import threadpool_limits

    name, level = case.split('-')
    degree = int(level)
    paper = json.loads(args.paper.read_text())
    frozen = (paper['dictionary_comparison']['log' if method == 'log' else 'sig'][0] if name == 'dictionary' else
              next(r['tree'] for r in paper['classification'] if r['dataset'] == name and r['degree'] == degree))
    directory = FOLDERS['arabic' if name == 'dictionary' else name]
    path = args.data / directory / 'results/normalized/integral_comparison/prepared.npz'
    with np.load(path) as data, threadpool_limits(limits=1):
        x, y = (np.array(data[k], dtype=np.float64, copy=True, order='C') for k in ('train', 'response'))
        is_product = method == 'products'
        alpha = (np.asarray(frozen['alpha']) * args.scale).tolist()
        if name == 'dictionary' and is_product:
            alpha = json.loads((args.output / 'dictionary-alpha.json').read_text())
        fit = ps.sig_lasso if method == 'signature' else ps.log_sig_lasso
        options = dict(products=is_product) if method != 'signature' else {}
        ps.sig_lasso(x[:8].copy(), y[:8].copy(), 1, 1., n_jobs=args.jobs)
        print(os.getpid(), flush=True)
        input()
        rss_before = peak_rss()
        start = perf_counter()
        model = fit(x, y, degree, alpha, tol=1e-8, max_iter=3000, n_jobs=args.jobs, **options)
        seconds = perf_counter() - start
        high_water = peak_rss() - rss_before
        print('fitted', flush=True)
        input()
        assert np.all(model['converged']) and model['stats']['full_transform_calls'] == 0
        train = model['signatures'] @ model['coef'] + model['intercept']
        objective = .5 * np.mean((y - train)**2, axis=0) + alpha * np.abs(model['coef']).sum(axis=0)
        np.testing.assert_allclose(objective, model['objective'], rtol=1e-10, atol=1e-12)
        words = model['words']
        audit = 0.
        scores = {}
        for split, label in [('validation', 'labels'), ('test', 'test_labels')]:
            paths = np.array(data[split], copy=True, order='C')
            start = perf_counter()
            pred = ps.sig_lasso_predict(paths, model, n_jobs=args.jobs)
            pred_seconds = perf_counter() - start
            correct = pred.argmax(axis=1) == data[label]
            mse = np.mean((pred - np.eye(y.shape[1])[data[label]])**2)
            scores[split] = dict(correct=int(correct.sum()), samples=len(correct), seconds=pred_seconds, mse=float(mse),
                                 correct_bits=np.packbits(correct).tobytes().hex())
            idx = np.linspace(0, len(paths) - 1, 16, dtype=int)
            independent = independent_columns(paths[idx], words, method, args.jobs)
            audit = max(audit, float(np.max(abs(independent @ model['coef'] + model['intercept'] - pred[idx]))))
        idx = np.linspace(0, len(x) - 1, 24, dtype=int)
        cols = independent_columns(x[idx], words, method, args.jobs)
        error = float(np.max(abs(cols - model['signatures'][idx]), initial=0.))
        assert audit < 2e-9 and error < 1e-10
        if (method == 'signature' or (name == 'dictionary' and method == 'log')) and args.scale == 1.:
            assert scores['test']['correct'] == frozen['correct'], (case, scores, frozen['correct'])
        full_kkt = None
        dense_words = sum(x.shape[-1]**h for h in range(1, degree + 1))
        if len(x) * dense_words * 8 <= 256 << 20:
            correlations = full_correlation(x, y - train, degree, method, args.jobs)
            full_kkt = float(np.max(np.maximum(0., correlations - alpha)))
            assert full_kkt < 1.1e-8, (case, full_kkt)
        row = dict(case=case, method=method, seconds=seconds, high_water_increase=high_water,
                   native_bytes=model['stats']['peak_bytes'], stats=model['stats'], alpha=alpha, **scores,
                   words=len(words), per_target=np.count_nonzero(model['coef'], axis=0).tolist(),
                   by_degree=[sum(len(w) == h for w in words) for h in range(1, degree + 1)],
                   by_factors=([sum(len(fs) == k for fs in model['factors']) for k in range(1, degree + 1)]
                               if is_product else None), kkt=float(np.max(model['kkt_violation'])),
                   gap=float(np.max(model['dual_gap'])), objective=objective.tolist(),
                   feature_error=error, prediction_error=audit, exhaustive_violation=full_kkt,
                   library=hashlib.sha256(Path(CPSIG._name).read_bytes()).hexdigest())
        print(json.dumps(row), flush=True)


def measure(args, case, method, scale=1.):
    import psutil

    cmd = [sys.executable, '-u', __file__, '--worker', case, method, '--data', str(args.data),
           '--paper', str(args.paper), '--output', str(args.output), '--jobs', str(args.jobs), '--scale', str(scale)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        pid = child.stdout.readline().strip()
        if not pid.isdecimal():
            raise RuntimeError(f'{case} {method} failed to initialise')
        proc = psutil.Process(int(pid))
        start = peak = proc.memory_info().rss
        done = queue.Queue()
        threading.Thread(target=lambda: done.put(child.stdout.readline()), daemon=True).start()
        child.stdin.write('\n')
        child.stdin.flush()
        while done.empty():
            peak = max(peak, proc.memory_info().rss)
            sleep(.001)
        if done.get().strip() != 'fitted':
            raise RuntimeError(f'{case} {method} failed during fitting')
        peak = max(peak, proc.memory_info().rss)
        output, _ = child.communicate('\n')
        if child.returncode:
            raise RuntimeError(f'{case} {method} failed verification')
        row = json.loads(output)
        row.update(rss_increase=peak - start, rss_peak=peak, jobs=args.jobs)
        return row


def validation_study(args):
    import pysiglib as ps
    from threadpoolctl import threadpool_limits

    paper = json.loads(args.paper.read_text())
    grid_path = args.output / 'validation-grid.json'
    grid = json.loads(grid_path.read_text()) if grid_path.exists() else {}
    chosen = {}
    with threadpool_limits(limits=1):
        for name, folder in FOLDERS.items():
            source = args.data / folder / 'results/normalized/integral_comparison/prepared.npz'
            with np.load(source) as data:
                x, y, val = (np.array(data[k], copy=True, order='C') for k in ('train', 'response', 'validation'))
                labels = data['labels']
            for method in args.methods:
                key = name + '-' + method
                entries = grid.setdefault(key, [])
                fit = ps.sig_lasso if method == 'signature' else ps.log_sig_lasso
                options = {} if method == 'signature' else dict(products=method == 'products')
                for k in range(1, 5):
                    case = f'{name}-{k}'
                    alpha = next(r['tree']['alpha'] for r in paper['classification'] if r['dataset'] == name and r['degree'] == k)
                    for scale in (.5, 1., 2.):
                        if any(r['degree'] == k and r['scale'] == scale for r in entries):
                            continue
                        if scale == 1.:
                            val_score = json.loads((args.output / f'{case}-{method}-0.json').read_text())['validation']
                            correct, mse = val_score['correct'], val_score['mse']
                        else:
                            model = fit(x, y, k, np.asarray(alpha) * scale, n_jobs=args.jobs, tol=1e-8, max_iter=3000, **options)
                            assert np.all(model['converged'])
                            score = ps.sig_lasso_predict(val, model, n_jobs=args.jobs)
                            correct = int(np.sum(score.argmax(axis=1) == labels))
                            mse = float(np.mean((score - np.eye(y.shape[1])[labels])**2))
                        entries.append(dict(degree=k, scale=scale, correct=correct, mse=mse))
                        tmp = grid_path.with_suffix('.tmp')
                        tmp.write_text(json.dumps(grid, indent=2))
                        tmp.replace(grid_path)
                best = min(entries, key=lambda r: (-r['correct'], r['mse'], r['degree'], -r['scale']))
                chosen[key] = best
                print('validation', key, best, flush=True)
    results = {}
    for key, best in chosen.items():
        name, method = key.split('-')
        case = f"{name}-{best['degree']}"
        if best['scale'] == 1.:
            model = json.loads((args.output / f'{case}-{method}-0.json').read_text())
        else:
            model = measure(args, case, method, best['scale'])
        assert model['validation']['correct'] == best['correct']
        results[key] = dict(choice=best, fit=model)
    (args.output / 'validation-selected.json').write_text(json.dumps(results, indent=2))


def report(args):
    records = {}
    for case in args.cases:
        for method in args.methods:
            rows = [json.loads((args.output / f'{case}-{method}-{j}.json').read_text())
                    for j in range(args.repeats)]
            first = rows[0]
            for row in rows[1:]:
                for key in ('words', 'per_target', 'by_factors', 'alpha'):
                    assert row[key] == first[key], (case, method, key)
                assert row['test']['correct_bits'] == first['test']['correct_bits']
            records[case, method] = rows
    builds = {r['library'] for rows in records.values() for r in rows}
    if len(builds) != 1:
        raise RuntimeError('Measurements came from different native builds')
    cpu = platform.processor()
    if sys.platform == 'win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    lines = ['# Products of Lyndon log-signature coordinates on the paper splits', '',
             f'{cpu}, {platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}. '
             f'Native library SHA-256: `{next(iter(builds))}`.', '',
             f'Each row uses {args.repeats} fresh processes, {args.jobs} CPU workers, one BLAS thread, '
             'float64 and an intercept. All ten squared-loss fits use tolerance 1e-8. '
             'Signature and product fits alternated order. The linear log-signature reference used a separate pass. '
             'The timed fit includes the search, restricted solves and output. '
             'A degree-one warm-up, loading, calibration, verification and prediction are outside fit time.', '',
             'The classification rows reuse the published per-class penalty vectors and training splits. '
             'The separate dictionary comparison on Spoken Arabic Digit uses 0.03 times the full-dictionary '
             'training maximum for each class and each dictionary. Products are formed after normalising each factor. '
             'The penalty therefore acts in a different basis.', '',
             'Fit and prediction times and both memory columns are medians. Q1 and Q3 are empirical quartiles. '
             'Native memory is the tracked fitting allocation. RSS is the increase in resident process memory '
             'above the loaded-input baseline, sampled externally at a requested 1 ms interval. Short peaks may '
             'fall between samples. Words is the union of the ten supports.', '',
             '| Case | Dictionary | Test correct | Test % | Validation % | Words | Mean per class | Fit s [Q1, Q3] | '
             'Test prediction s | Native MiB | RSS increase MiB |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (case, method), rows in records.items():
        r = rows[0]
        q1, med, q3 = np.percentile([a['seconds'] for a in rows], [25, 50, 75])
        native = np.median([a['native_bytes'] for a in rows]) / 2**20
        rss = np.median([a['rss_increase'] for a in rows]) / 2**20
        pred = np.median([a['test']['seconds'] for a in rows])
        test, val = r['test'], r['validation']
        lines.append(f"| {case} | {method} | {test['correct']}/{test['samples']} | "
                     f"{100*test['correct']/test['samples']:.2f} | {100*val['correct']/val['samples']:.2f} | "
                     f"{r['words']} | {np.mean(r['per_target']):.1f} | {med:.4f} [{q1:.4f}, {q3:.4f}] | "
                     f"{pred:.4f} | {native:.2f} | {rss:.2f} |")
    if {'signature', 'products'}.issubset(args.methods):
        lines += ['', '## Paired held-out predictions', '',
                  '| Case | Only signature correct | Only products correct | Both correct | Both wrong |',
                  '|---|---:|---:|---:|---:|']
        for case in args.cases:
            flags = []
            for method in ('signature', 'products'):
                scores = records[case, method][0]['test']
                flags.append(np.unpackbits(np.frombuffer(bytes.fromhex(scores['correct_bits']), dtype=np.uint8))
                             [:scores['samples']].astype(bool))
            a, b = flags
            lines.append(f'| {case} | {(a & ~b).sum()} | {(b & ~a).sum()} | {(a & b).sum()} | {(~a & ~b).sum()} |')
    tuned = args.output / 'validation-selected.json'
    if tuned.exists():
        lines += ['', '## Validation-selected degree and penalty', '',
                  'For each dictionary and dataset we scored degrees 1 to 4 and multipliers 0.5, 1 and 2 '
                  'of each degree-specific paper penalty vector. The largest validation correct count wins. '
                  'Ties use lower validation MSE, then lower degree, then stronger penalty. Each reported model '
                  'was fitted on training data only. Selection used no test scores.', '',
                  '| Dataset and dictionary | Degree | Penalty multiplier | Validation correct / 300 | Test correct | Test % | Words |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for key, value in json.loads(tuned.read_text()).items():
            c, fit = value['choice'], value['fit']
            t = fit['test']
            lines.append(f"| {key} | {c['degree']} | {c['scale']:g} | {c['correct']} | {t['correct']}/{t['samples']} | "
                         f"{100*t['correct']/t['samples']:.2f} | {fit['words']} |")
    lines += ['', '## Numerical checks', '',
              'Each fit passed the native global KKT check. The benchmark independently reconstructed the '
              'objective and selected columns on sampled training and held-out paths using signature integrals '
              'and the finite tensor logarithm. It checked the full training residual correlation over every '
              'feature whenever the full tensor training design would occupy at most 256 MiB. '
              'The raw records include the residual violations, duality gaps, support by degree and factor count, '
              'per-class support, fitting timings and the native library digest.', '',
              '## Frozen inputs', '']
    for name, directory in FOLDERS.items():
        folder = args.data / directory / 'results/normalized/integral_comparison'
        sha = hashlib.sha256()
        with (folder / 'prepared.npz').open('rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                sha.update(block)
        digest = sha.hexdigest()
        assert digest == json.loads((folder / 'protocol.json').read_text())['prepared_sha256'], name
        lines.append(f'- {name}: `{digest}`')
    lines += ['', '## Reproduction', '',
              'From the branch worktree, using its Release CPU library and the saved paper datasets:', '',
              '```powershell',
              'git show 02da5ef18:benchmarks/results/prefix_suffix/paper_rerun/measurements.json | Set-Content -Encoding ascii paper.json',
              '$env:PYTHONPATH = (Get-Location).Path',
              'python benchmarks/benchmark_lyndon_products.py --data ../../sig_branch_and_bound_experiments --paper paper.json --output product_results --repeats 3',
              'python benchmarks/benchmark_lyndon_products.py --data ../../sig_branch_and_bound_experiments --paper paper.json --output product_results --repeats 3 --methods log',
              'python benchmarks/benchmark_lyndon_products.py --data ../../sig_branch_and_bound_experiments --paper paper.json --output product_results --repeats 3 --validation-study --methods signature products log',
              '```', '']
    (args.output / 'REPORT.md').write_text('\n'.join(lines), encoding='ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Root of the saved paper datasets')
    parser.add_argument('--paper', type=Path, required=True, help='Published paper_rerun/measurements.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--cases', nargs='+', default=[f'{s}-{k}' for s in FOLDERS for k in range(1, 5)] + ['dictionary-4'])
    parser.add_argument('--methods', nargs='+', choices=('signature', 'products', 'log'), default=['signature', 'products'])
    parser.add_argument('--worker', nargs=2, help=argparse.SUPPRESS)
    parser.add_argument('--scale', type=float, default=1., help=argparse.SUPPRESS)
    parser.add_argument('--validation-study', action='store_true', help='Compare degree and penalty choices on validation data after the main run')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.worker:
        return worker(args, *args.worker)
    if args.validation_study:
        validation_study(args)
        return report(args)
    if args.report_only:
        return report(args)
    args.output.mkdir(parents=True, exist_ok=True)
    if 'dictionary-4' in args.cases and 'products' in args.methods:
        with np.load(args.data / FOLDERS['arabic'] / 'results/normalized/integral_comparison/prepared.npz') as data:
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):
                y = data['response']
                alpha = (.03 * full_correlation(data['train'], y - y.mean(axis=0), 4, 'products', args.jobs)).tolist()
        (args.output / 'dictionary-alpha.json').write_text(json.dumps(alpha))
    for rep in range(args.repeats):
        for j, case in enumerate(args.cases):
            methods = args.methods if (rep + j) % 2 == 0 else args.methods[::-1]
            for method in methods:
                target = args.output / f'{case}-{method}-{rep}.json'
                if target.exists():
                    continue
                row = measure(args, case, method)
                target.write_text(json.dumps(dict(repeat=rep, **row), indent=2))
                print(case, method, f"{row['seconds']:.4f}s", row['words'], row['test']['correct'], flush=True)
    report(args)


if __name__ == '__main__':
    main()
