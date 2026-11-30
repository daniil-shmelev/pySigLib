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

"""Compare full pathwise cross-validation against independent fixed fits."""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from threadpoolctl import threadpool_limits

import pysiglib as ps


def synthetic(seed=7201):
    rng = np.random.default_rng(seed)
    increments = rng.normal(size=(512, 12, 4)) / np.sqrt(12)
    paths = np.zeros((512, 13, 4))
    paths[:, 1:] = np.cumsum(increments, axis=1)
    variation = np.abs(increments).max(axis=2).sum(axis=1)
    endpoint = paths[:, -1] / variation[:, None]
    area = (paths[:, :-1, 0] * increments[:, :, 1] - paths[:, :-1, 1] * increments[:, :, 0]).sum(axis=1) / variation**2
    signal = 4. * endpoint[:, 0] - 2.5 * endpoint[:, 1] + 12. * area
    y = signal + .35 * rng.normal(size=len(paths))
    robust = y.copy()
    robust[::10] += 6. * rng.normal(size=len(robust[::10]))
    targets = dict(squared=y, logistic=rng.binomial(1, 1. / (1. + np.exp(.2 - 1.5 * signal))).astype(float),
                   poisson=rng.poisson(np.exp(.3 + .65 * signal)).astype(float), huber=robust)
    return paths[:256].copy(), paths[256:384].copy(), paths[384:].copy(), {
        loss: (values[:256].copy(), values[256:384].copy(), values[384:].copy()) for loss, values in targets.items()}


def benchmark_data(case, arabic):
    if case == 'arabic':
        with np.load(arabic) as archive:
            x, y = archive['train'], archive['response']
        penalties = [.04, .02, .01, .005, .002, .001]
        strata = y.argmax(axis=1)
    else:
        x, _, _, targets = synthetic()
        y = targets['squared'][0]
        penalties = [.2, .1, .05, .02, .01, .005]
        strata = np.zeros(len(y), dtype=int)
    order = np.random.default_rng(7201).permutation(len(x))
    order = order[np.argsort(strata[order], kind='stable')]
    ids = np.empty(len(x), dtype=int)
    ids[order] = np.arange(len(x)) % 5
    return x, y, penalties, ids


def independent_cv(fit, x, y, degrees, penalties, ids, options):
    scores = []
    for degree in degrees:
        for alpha in penalties:
            total = 0.
            for fold in np.unique(ids):
                held = ids == fold
                model = fit(x[~held], y[~held], degree, alpha, **options)
                if not np.all(model['converged']):
                    raise RuntimeError(f'Cold fold failed certification at degree {degree}, penalty {alpha}')
                eta = ps.sig_lasso_predict(x[held], model, n_jobs=options['n_jobs'])
                total += np.mean((eta - y[held])**2, axis=-1).sum() if y.ndim > 1 else np.sum((eta - y[held])**2)
            scores.append(float(total / len(x)))
    _, degree, _, alpha = min((value, m, -a, a) for value, (m, a) in zip(
        scores, ((m, a) for m in degrees for a in penalties)))
    return fit(x, y, degree, alpha, **options), scores


def worker(args):
    x, y, penalties, ids = benchmark_data(args.case, args.arabic)
    is_log = args.case == 'synthetic-log'
    fit = ps.log_sig_lasso if is_log else ps.sig_lasso
    options = dict(n_jobs=args.jobs, max_iter=3000, tol=1e-8)
    degrees = [1, 2, 4]
    with threadpool_limits(limits=1):
        fit(x[:16].copy(), y[:16].copy(), 1, penalties[0], **options)
        print(os.getpid(), flush=True)
        input()
        start = perf_counter()
        if args.method == 'path':
            model = ps.sig_lasso_cv(x, y, degrees, alpha_grid=penalties, cv=ids,
                                    feature_type='log_products' if is_log else 'sig', **options)
            score = [row['score'] for row in model['selection']['candidates']]
            fits = model['selection']['native_fits']
        else:
            model, score = independent_cv(fit, x, y, degrees, penalties, ids, options)
            fits = len(degrees) * len(penalties) * len(np.unique(ids)) + 1
        wall = perf_counter() - start
        if not np.all(model['converged']) or model['stats']['full_transform_calls']:
            raise RuntimeError('Full-data fit did not pass the check')
        print(json.dumps(dict(seconds=wall, scores=score, degree=model['degree'], alpha=model['alpha'],
                              objective=np.asarray(model['objective']).tolist(), fits=fits,
                              words=len(model['words']))), flush=True)
        input()


def measure(args, case, method):
    import psutil

    command = [sys.executable, '-u', __file__, '--case', case, '--method', method, '--jobs', str(args.jobs)]
    if args.arabic is not None:
        command.extend(('--arabic', str(args.arabic)))
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        pid = child.stdout.readline().strip()
        if not pid.isdecimal():
            raise RuntimeError('Benchmark worker failed before the measurement')
        proc = psutil.Process(int(pid))
        start = peak = proc.memory_info().rss
        result = queue.Queue()
        reader = threading.Thread(target=lambda: result.put(child.stdout.readline()), daemon=True)
        reader.start()
        child.stdin.write('\n')
        child.stdin.flush()
        while result.empty():
            peak = max(peak, proc.memory_info().rss)
            sleep(.001)
        peak = max(peak, proc.memory_info().rss)
        row = json.loads(result.get())
        child.stdin.write('\n')
        child.stdin.flush()
        if child.wait() != 0:
            raise RuntimeError('Benchmark worker failed')
        row['peak_rss_increase_mib'] = (peak - start) / 2**20
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arabic', type=Path, help='Path to the saved Spoken Arabic Digits split')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--case', choices=('synthetic', 'synthetic-log', 'arabic'))
    parser.add_argument('--method', choices=('cold', 'path'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.method:
        worker(args)
        return

    cases = [args.case] if args.case is not None else ['synthetic', 'synthetic-log']
    if args.case is None and args.arabic is not None:
        cases.append('arabic')
    for case in cases:
        results = {k: [] for k in ('cold', 'path')}
        for rep in range(args.repeats):
            pair = ('cold', 'path') if rep % 2 == 0 else ('path', 'cold')
            for method in pair:
                row = measure(args, case, method)
                results[method].append(row)
                print(json.dumps(dict(case=case, method=method, repeat=rep, **row)), flush=True)
            cold, path = [results[method][-1] for method in ('cold', 'path')]
            assert (cold['degree'], cold['alpha'], cold['words']) == (path['degree'], path['alpha'], path['words'])
            np.testing.assert_allclose(cold['scores'], path['scores'], rtol=0., atol=3e-7)
            np.testing.assert_allclose(cold['objective'], path['objective'], rtol=0., atol=1e-8)
        for method, rows in results.items():
            medians = {name: float(np.median([row[name] for row in rows]))
                       for name in ('seconds', 'peak_rss_increase_mib', 'fits')}
            print(json.dumps(dict(case=case, method=method, median=medians)), flush=True)


if __name__ == '__main__':
    main()
