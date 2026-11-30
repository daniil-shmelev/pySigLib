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

"""Compare Lasso signature dictionaries on four official classification splits."""

import argparse
import hashlib
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import pysiglib as ps
from pysiglib.load_siglib import CPSIG


DATASETS = ('NATOPS', 'EigenWorms', 'JapaneseVowels', 'pendigits')
MODES = {'sig': 'Signature', 'log': 'Linear log signature', 'log_products': 'Log-signature products'}
DEGREES = (1, 2, 3, 4)
SEED = 1031


def load(archive, name, split):
    with ZipFile(archive) as source:
        if name == 'pendigits':
            suffix = 'tra' if split == 'TRAIN' else 'tes'
            table = np.loadtxt(BytesIO(source.read(f'pendigits.{suffix}')), delimiter=',')
            return (table[:, :16].reshape(-1, 8, 2) / 100.,
                    table[:, 16].astype(int))
        samples, labels = [], []
        member, = (f for f in source.namelist() if Path(f).name == f'{name}_{split}.ts')
        with source.open(member) as rows:
            for row in rows:
                if row.decode('utf-8-sig').strip().lower() == '@data':
                    break
            for row in rows:
                if not row.strip():
                    continue
                *fields, label = row.decode('ascii').strip().split(':')
                values = np.stack([np.fromstring(field, sep=',') for field in fields], axis=1)
                if name == 'EigenWorms':
                    # Preserve the whole recording and smooth before downsampling.
                    values = resample_poly(values, 1, 128, axis=0, padtype='line')
                elif name == 'JapaneseVowels':
                    base = np.linspace(0, 1, len(values))
                    target = np.linspace(0, 1, 29)
                    values = np.column_stack([np.interp(target, base, v) for v in values.T])
                samples.append(values)
                labels.append(int(float(label)))
        return np.stack(samples), np.asarray(labels)


def write_json(file, data):
    tmp = file.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='ascii')
    tmp.replace(file)


def experiment(name, source, output, jobs, library, max_words):
    archive = source / f'{name}.zip'
    with archive.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    train, labels = load(archive, name, 'TRAIN')
    assert np.isfinite(train).all()
    classes, index = np.unique(labels, return_inverse=True)
    y = np.eye(len(classes))[index]
    folds = np.full(len(labels), -1)
    for fold, (_, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, labels)):
        folds[held] = fold
    assert (folds >= 0).all()
    ident = dict(name=name, sha256=digest, library_sha256=library, shape=list(train.shape),
                 classes=classes.tolist(), folds=folds.tolist())
    if max_words is not None:
        ident['max_words'] = max_words
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    inputs = folder / 'inputs.json'
    if inputs.exists() and json.loads(inputs.read_text()) != ident:
        raise ValueError(f'Inputs changed for {name}. Use a new output directory.')
    write_json(inputs, ident)

    for mode in MODES:
        target = folder / (mode + '.json')
        if target.exists():
            continue
        start = perf_counter()
        model = ps.sig_lasso_cv(train, y, DEGREES, feature_type=mode, scoring='accuracy',
                                cv=folds, time_aug=True, n_jobs=jobs, tol=1e-8, max_iter=3000,
                                max_words=max_words)
        elapsed = perf_counter() - start
        assert np.all(model['converged']) and model['stats']['numerical_failures'] == 0
        assert model['stats']['full_transform_calls'] == 0
        assert max_words is None or len(model['words']) <= max_words
        selected = model['selection']
        candidates = selected['candidates']
        best = candidates[selected['selected_index']]
        assert best['status'] == 'ok' and best['refit_status'] == 'ok'
        row = dict(degree=model['degree'], alpha=model['alpha'], alpha_ratio=best['penalty'],
                   cv_score=selected['score'], cv_candidates=candidates,
                   words_count=len(model['words']), max_kkt=float(np.max(model['kkt_violation'])),
                   peak_native_bytes=model['stats']['peak_bytes'], cv_seconds=elapsed,
                   words=model['words'], coef=model['coef'].tolist(), intercept=model['intercept'].tolist(),
                   feature_type=mode, dimension=model['dimension'], normalization=model['normalization'],
                   time_aug=model['time_aug'], lead_lag=model['lead_lag'], end_time=model['end_time'])
        write_json(target, row)
        print(name, mode, 'CV', row['cv_score'], 'degree', row['degree'],
              'ratio', row['alpha_ratio'], 'features', row['words_count'], flush=True)

    test, truth = load(archive, name, 'TEST')
    assert np.isfinite(test).all() and test.shape[1:] == train.shape[1:]
    results = {}
    for mode in MODES:
        model = json.loads((folder / (mode + '.json')).read_text())
        model['coef'] = np.asarray(model['coef']).reshape(-1, len(classes))
        model['intercept'] = np.asarray(model['intercept'])
        pred = classes[ps.sig_lasso_predict(test, model, n_jobs=jobs).argmax(axis=1)]
        correct = int((pred == truth).sum())
        results[mode] = dict(correct=correct, n=len(truth), prediction=pred.tolist())
        print(name, mode, 'test', f'{correct}/{len(truth)}', flush=True)
    write_json(folder / 'test.json', dict(truth=truth.tolist(), models=results))


def writer_comparison(output, original):
    raw = original.read_text()
    comments = re.findall(r'^\.COMMENT[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]*$', raw, re.MULTILINE)
    labels, writers, samples = np.asarray(comments, dtype=int).T
    segments = re.findall(r'^\.SEGMENT[^\n]*"(\d)"', raw, re.MULTILINE)
    truth = json.loads((output / 'pendigits' / 'test.json').read_text())
    assert np.array_equal(labels, truth['truth']) and np.array_equal(labels, np.asarray(segments, dtype=int))
    unique, groups, sizes = np.unique(writers, return_inverse=True, return_counts=True)
    assert len(unique) == 14 and sizes.min() == 249 and sizes.max() == 250
    assert len(set(zip(writers, samples))) == len(samples)
    base = (np.asarray(truth['models']['sig']['prediction']) == labels).astype(int)
    signs = np.asarray(list(product((-1, 1), repeat=len(unique))), dtype=np.int8)
    pairs = []
    for mode in ('log', 'log_products'):
        correct = (np.asarray(truth['models'][mode]['prediction']) == labels).astype(int)
        gain = np.bincount(groups, weights=correct - base).astype(int)
        p = float(np.mean(signs @ gain >= gain.sum()))
        pairs.append(dict(dictionary=MODES[mode], net_correct_gain=gain.tolist(), p=p))
    first, second = sorted(pairs, key=lambda row: row['p'])
    first['holm_p'] = min(1., 2 * first['p'])
    second['holm_p'] = max(first['holm_p'], second['p'])
    write_json(output / 'pendigits' / 'writer_comparison.json',
               dict(writers=unique.tolist(), recordings=sizes.tolist(), test_results=pairs))
    lines = ['', '## PenDigits writer-level comparison', '',
             'The second field of each original UNIPEN comment yields 14 writer groups of 249 or 250 '
             'recordings. The digit labels in the comments, segment labels and test CSV agree in order. '
             'The paired randomisation test enumerates all swaps of the two models within whole writers '
             'and compares the sum of correct-count differences. Holm adjustment covers the two variants.',
             '', '| Dictionary | Writers improved/tied/worsened | Raw p | Adjusted p |',
             '|---|---:|---:|---:|']
    for row in pairs:
        gain = np.asarray(row['net_correct_gain'])
        tally = f'{(gain > 0).sum()}/{(gain == 0).sum()}/{(gain < 0).sum()}'
        lines.append(f"| {row['dictionary']} | {tally} | {row['p']:.5g} | {row['holm_p']:.5g} |")
    return lines


def report(output, names, original):
    lines = ['# Signature dictionary comparisons on additional datasets', '',
             'Official archive train/test splits. Five common stratified folds on the training set.',
             'Whole position paths with time augmentation and the native per-path variation normalisation.',
             'NATOPS and PenDigits use every point, JapaneseVowels uses 29 interpolated points, and '
             'EigenWorms uses antialiased downsampling by 128 across each recording.', '',
             'Each dictionary chooses degree 1 to 4 and a penalty on the native 13-point ratio grid '
             '(1 to 0.001 times the largest null-fit absolute correlation across coordinates and classes). '
             'Each fold calibrates its own maximum. The models use one-vs-rest squared-loss '
             'predictors with a single penalty shared by all classes. Selection maximises pooled '
             'fold accuracy, with ties favouring smaller degree and then stronger penalty. Test labels '
             'are used only after the training refits are complete.', '',
             '| Dataset | Dictionary | M | Final lambda | CV % | Test correct | Test % | Union support |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    comparisons = []
    support_limits = set()
    for name in names:
        folder = output / name
        support_limits.add(json.loads((folder / 'inputs.json').read_text()).get('max_words'))
        test = json.loads((folder / 'test.json').read_text())
        truth = np.asarray(test['truth'])
        baseline = np.asarray(test['models']['sig']['prediction']) == truth
        for mode, label in MODES.items():
            fit = json.loads((folder / (mode + '.json')).read_text())
            result = test['models'][mode]
            n, k = result['n'], result['correct']
            assert n == len(truth) and np.sum(np.asarray(result['prediction']) == truth) == k
            lines.append(f"| {name} | {label} | {fit['degree']} | {fit['alpha']:.6g} | "
                         f"{100*fit['cv_score']:.2f} | {k}/{n} | {100*k/n:.2f} | {fit['words_count']} |")
            if mode != 'sig':
                current = np.asarray(result['prediction']) == truth
                win = int(np.sum(current & ~baseline))
                loss = int(np.sum(baseline & ~current))
                p = binomtest(win, win + loss, alternative='greater').pvalue if win + loss else 1.
                comparisons.append((name, label, win, loss, p))
    order = sorted(range(len(comparisons)), key=lambda i: comparisons[i][-1])
    adjusted = np.ones(len(order))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(
        [(len(order) - j) * comparisons[i][-1] for j, i in enumerate(order)]))
    cap, = support_limits
    if cap is not None:
        lines[8:8] = [f'Each refitted model may use up to {cap} distinct features across all classes.', '']
    lines += ['', '## Paired held-out comparisons against signatures', '',
              'One-sided exact McNemar tests for an accuracy improvement, with Holm adjustment across '
              'all included dataset/dictionary pairs. Tests treat recordings as independent units. '
              'Recordings from the same source can have dependent errors.', '',
              '| Dataset | Dictionary | Only log variant correct | Only signature correct | Raw p | Adjusted p |',
              '|---|---|---:|---:|---:|---:|']
    for (name, label, win, loss, p), q in zip(comparisons, adjusted):
        lines.append(f'| {name} | {label} | {win} | {loss} | {p:.4g} | {q:.4g} |')
    if original is not None and 'pendigits' in names:
        lines.extend(writer_comparison(output, original))
    args = '' if cap is None else f' --max-words {cap}'
    if tuple(names) != DATASETS:
        args += ' --datasets ' + ' '.join(names)
    if original is not None:
        args += ' --pendigits-original-test ARCHIVE_DIRECTORY/pendigits-orig.tes'
    lines += ['', 'The dataset folders contain the fold assignments, input checksums, candidate grids, '
              'fitted sparse models and paired held-out labels.', '',
              'Use a Release build of the CPU library and the archives named in the input records. '
              'The writer check reads the decompressed pendigits-orig.tes.Z from the PenDigits archive.', '',
              '```powershell', '$env:PYTHONPATH = (Get-Location).Path',
              'python benchmarks/benchmark_log_dictionary_datasets.py --data ARCHIVE_DIRECTORY --output ' + str(output.as_posix()) + args,
              '```', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='ascii')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--max-words', type=int)
    parser.add_argument('--pendigits-original-test', type=Path, help='Decompressed original UNIPEN test file')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if not args.report_only:
        with Path(CPSIG._name).open('rb') as native:
            library = hashlib.file_digest(native, 'sha256').hexdigest()
        with threadpool_limits(limits=1):
            for name in args.datasets:
                experiment(name, args.data, args.output, args.jobs, library, args.max_words)
    report(args.output, args.datasets, args.pendigits_original_test)
