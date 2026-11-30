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

"""Five-fold comparison of signature dictionaries on the paper's audio splits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits

import pysiglib as ps
from pysiglib._lasso_selection import _penalty_grid, _walk_grid
from benchmark_signature_tree_order import FOLDERS


MODES = ('sig', 'log_products')
DEGREES = (1, 2, 3, 4)
SEED = 1031


def frames(paths, source):
    # The saved PCA retained every component, so the original resampled frames are recoverable.
    steps = paths.shape[1] - 1
    dx = np.diff(paths, axis=1) * steps
    np.testing.assert_allclose(dx[:, :, -1], 1., atol=1e-12)
    return (dx[:, :, :-1] * source['divisor']) @ source['components'] + source['mean']


def paths(raw, pca):
    n, length, d = raw.shape
    scores = pca.transform(raw.reshape(-1, d)).reshape(n, length, d)
    result = np.zeros((n, length + 1, d + 1))
    result[:, 1:, :-1] = np.cumsum(scores, axis=1) / (2 * np.sqrt(pca.explained_variance_[0]) * length)
    result[:, 1:, -1] = np.arange(1, length + 1) / length
    return result


def save(file, obj):
    tmp = file.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='ascii')
    tmp.replace(file)


def report(output, names):
    lines = ['# Five-fold audio classification results', '',
             'Each cell uses the paper split of 600 training plus 300 validation recordings for development. '
             'The official held-out samples are scored once after selection. PCA retains all components '
             'and is fitted anew on training frames in each fold, including the full-development refit. '
             'The full-rank saved transformation is inverted to recover the resampled frames.', '',
             'Folds are stratified by class, with speaker groups on Speech Commands and recording-level '
             'splits on Arabic and InsectWingbeat. All dictionaries use the same fold IDs (seed 1031). '
             'Ten one-vs-rest squared-loss fits share one absolute penalty. The highest pooled fold accuracy '
             'wins, with ties resolved by smaller degree and then stronger penalty.', '',
             'The initial grid covers degrees 1 through 4. The penalties are powers of two times 0.0000125 '
             '(seven values) on Arabic and Speech, and powers of two times 0.0001 (six values) on Insect. '
             'For each degree and dictionary, the penalty on either side of its best value is then tested '
             'at a factor of sqrt(2). A winner on the original grid boundary also adds factors of 2 and 4 '
             'beyond that boundary. The final ranking uses both rounds.', '',
             '| Dataset | Dictionary | Degree | Lambda | Out-of-fold correct | CV % | Test correct | Test % | Union features |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    attempted = passed = 0
    for name in names:
        folder = output / name
        for mode in MODES:
            for stage in ('fold', 'refine'):
                for file in folder.glob(f'{mode}-{stage}-*.json'):
                    rows = json.loads(file.read_text())
                    attempted += len(rows)
                    passed += sum(r['correct'] is not None for r in rows)
        results = json.loads((folder / 'test.json').read_text())
        for mode in MODES:
            r = results[mode]
            lines.append(f"| {name} | {mode} | {r['degree']} | {r['lambda']:.9g} | "
                         f"{r['correct']}/{r['n']} | {100*r['correct']/r['n']:.2f} | "
                         f"{r['test_correct']}/{r['test_n']} | {100*r['test_correct']/r['test_n']:.2f} | {r['words']} |")
    lines += ['', '## Highest out-of-fold accuracy at each degree', '',
              '| Dataset | Dictionary | Degree 1 (%) | Degree 2 (%) | Degree 3 (%) | Degree 4 (%) |',
              '|---|---|---:|---:|---:|---:|']
    for name in names:
        curves = json.loads((output / name / 'curves.json').read_text())
        for mode in MODES:
            rows = curves[mode]
            percentages = [max(100 * r['correct'] / r['n'] for r in rows if r['degree'] == m) for m in DEGREES]
            lines.append(f'| {name} | {mode} | ' + ' | '.join(f'{score:.2f}' for score in percentages) + ' |')
    lines += ['', f'{passed} of {attempted} fold scores passed the native convergence checks. '
              'A candidate is eligible only if all five folds pass. Selected models must '
              'also converge on the full development data.', '',
              'Fold IDs, every fold score, the combined accuracy curves and held-out predictions are '
              'in the dataset directories alongside this report.', '',
              'Reproduce from a checkout with a Release CPU library and the saved experiment inputs.', '',
              '```powershell', '$env:PYTHONPATH = (Get-Location).Path',
              'python benchmarks/benchmark_audio_dictionary_cv.py --data ../../sig_branch_and_bound_experiments --output out/audio-dictionary-cv',
              '```', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='ascii')


def experiment(args, name, stage):
    base = args.data / FOLDERS[name] / 'results'
    directory = base / 'normalized/integral_comparison'
    source = base / (name + '.npz')
    prepared = directory / 'prepared.npz'
    fingerprints = json.loads((directory / 'protocol.json').read_text())
    for f, key in [(source, 'source_sha256'), (prepared, 'prepared_sha256'),
                   (directory / 'sample_ids.json', 'sample_ids_sha256')]:
        with f.open('rb') as fp:
            assert hashlib.file_digest(fp, 'sha256').hexdigest() == fingerprints[key]
    with np.load(prepared) as archive, np.load(source) as original:
        raw = frames(np.concatenate([archive['train'], archive['validation']]), original)
        labels = np.concatenate([np.argmax(archive['response'], axis=1), archive['labels']])
        if stage == 'test':
            test_raw, test_labels = frames(archive['test'], original), archive['test_labels']
    y = np.eye(10)[labels]
    assert len(y) == 900 and np.all(y.sum(axis=0) == 90)
    if name == 'speech':
        ids = json.loads((directory / 'sample_ids.json').read_text())
        speaker = lambda s: Path(s).name.split('_nohash_')[0]
        groups = np.array([speaker(s) for s in ids['train_ids'] + ids['validation_ids']])
        assert set(groups).isdisjoint(speaker(s) for s in ids['test_ids'])
        split = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(raw, labels, groups)
    else:
        split = StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw, labels)
    penalties = (1e-4 * 2.**np.arange(6) if name == 'insect' else 1.25e-5 * 2.**np.arange(7))
    options = dict(loss='squared', fit_intercept=True, tol=1e-8, max_iter=3000, initial_words=(),
                   memory_limit=None, time_aug=False, lead_lag=False, end_time=1., n_jobs=args.jobs)
    out = args.output / name
    out.mkdir(parents=True, exist_ok=True)
    if stage == 'test':
        chosen = json.loads((out / 'selection.json').read_text())
        pca = PCA(svd_solver='full').fit(raw.reshape(-1, raw.shape[-1]))
        xt, xv = paths(raw, pca), paths(test_raw, pca)
        results = {}
        for mode in MODES:
            row = chosen[mode]
            kwargs = dict(degree=row['degree'], alpha=row['lambda'], **options)
            fit = ps.sig_lasso if mode == 'sig' else ps.log_sig_lasso
            model = fit(xt, y, **kwargs)
            assert np.all(model['converged']) and model['stats']['numerical_failures'] == 0
            assert model['stats']['full_transform_calls'] == 0
            prediction = ps.sig_lasso_predict(xv, model, n_jobs=args.jobs).argmax(axis=1)
            correct = int(np.sum(prediction == test_labels))
            results[mode] = dict(**row, test_correct=correct, test_n=len(prediction), words=len(model['words']),
                                 labels=prediction.tolist(), max_kkt=float(np.max(model['kkt_violation'])))
            print(name, mode, row['degree'], row['lambda'], row['correct'], correct, len(model['words']), flush=True)
        save(out / 'test.json', results)
        return

    coarse = json.loads((out / 'coarse.json').read_text()) if stage == 'refine' else None
    totals = {mode: [] for mode in MODES}
    fold_ids = np.full(len(labels), -1)
    for fold, (train, valid) in enumerate(split):
        if args.fold is not None and fold != args.fold:
            continue
        fold_ids[valid] = fold
        if name == 'speech':
            assert set(groups[train]).isdisjoint(groups[valid])
        pca = PCA(svd_solver='full').fit(raw[train].reshape(-1, raw.shape[-1]))
        xt, xv, yt = paths(raw[train], pca), paths(raw[valid], pca), y[train]
        for mode in MODES:
            file = out / f'{mode}-fold-{fold}.json'
            searches = [(DEGREES, penalties)]
            if stage == 'refine':
                totals[mode].extend(json.loads(file.read_text()))
                file = out / f'{mode}-refine-{fold}.json'
                searches = []
                for best in coarse[mode]:
                    a = best['lambda']
                    extra = [a / np.sqrt(2.), a * np.sqrt(2.)]
                    if a == min(penalties):
                        extra.extend([a / 2, a / 4])
                    if a == max(penalties):
                        extra.extend([a * 2, a * 4])
                    searches.append(([best['degree']], extra))
            if file.exists():
                rows = json.loads(file.read_text())
            else:
                rows = []

                def record(j, model, indices, passed, available):
                    assert np.allclose(model['alpha'], grid[j, 0]) and model['stats']['full_transform_calls'] == 0
                    pred = ps.sig_lasso_predict(xv, model, n_jobs=args.jobs) if passed else None
                    correct = int(np.sum(pred.argmax(axis=1) == labels[valid])) if passed else None
                    for index in indices:
                        rows.append({'degree': degrees[index], 'lambda': float(grid[j, 0]),
                                     'correct': correct, 'n': len(valid)})

                for degrees, values in searches:
                    grid, _ = _penalty_grid(None, values, 10)
                    _walk_grid(xt, yt, mode, degrees, grid, False,
                               dict(options, tree_order='prefix', terminal_bound='norm'), record)
                save(file, rows)
            expected = {(m, a) for degrees, values in searches for m in degrees for a in values}
            assert {(r['degree'], r['lambda']) for r in rows} == expected
            assert len(rows) == len(expected) and all(r['n'] == len(valid) for r in rows)
            totals[mode].extend(rows)
            print(name, stage, 'fold', fold + 1, mode, 'finished', flush=True)
    if args.fold is not None:
        return
    assert min(fold_ids) == 0
    save(out / 'fold_ids.json', fold_ids.tolist())
    winners = {}
    curves = {}
    for mode, rows in totals.items():
        candidates = []
        for m in DEGREES:
            for a in sorted({r['lambda'] for r in rows if r['degree'] == m}):
                scores = [r for r in rows if r['degree'] == m and r['lambda'] == a]
                assert len(scores) == 5 and sum(r['n'] for r in scores) == len(y)
                if all(r['correct'] is not None for r in scores):
                    candidates.append({'degree': m, 'lambda': a, 'correct': sum(r['correct'] for r in scores), 'n': len(y)})
        ranked = sorted(candidates, key=lambda r: (-r['correct'], r['degree'], -r['lambda']))
        winners[mode] = ([next(r for r in ranked if r['degree'] == m) for m in DEGREES]
                         if stage == 'grid' else ranked[0])
        curves[mode] = candidates
        print(name, mode, winners[mode], flush=True)
    save(out / ('coarse.json' if stage == 'grid' else 'selection.json'), winners)
    if stage == 'refine':
        save(out / 'curves.json', curves)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--datasets', nargs='+', choices=list(FOLDERS), default=list(FOLDERS))
    parser.add_argument('--stages', nargs='+', choices=['grid', 'refine', 'test'], default=['grid', 'refine', 'test'])
    parser.add_argument('--fold', type=int, choices=range(5), help='Write scores for one fold, then stop before selection')
    args = parser.parse_args()
    if args.fold is not None and (len(args.stages) != 1 or 'test' in args.stages):
        parser.error('--fold requires a single grid or refine stage')
    with threadpool_limits(limits=1):
        for stage in args.stages:
            for name in args.datasets:
                experiment(args, name, stage)
            if stage == 'test':
                report(args.output, args.datasets)
