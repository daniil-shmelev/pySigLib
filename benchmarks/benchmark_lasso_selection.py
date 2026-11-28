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

"""Time joint degree/penalty selection against a cold fit at its chosen pair."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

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


def training_objective(model, y):
    eta = model['signatures'] @ model['coef'] + model['intercept']
    if model['loss'] == 'logistic':
        values = np.logaddexp(0., (1. - 2. * y) * eta)
    elif model['loss'] == 'poisson':
        values = np.exp(eta) - y * eta
    elif model['loss'] == 'huber':
        err = abs(y - eta)
        values = np.where(err <= 1., .5 * err**2, err - .5)
    else:
        values = .5 * (y - eta)**2
    return values.mean(axis=0) + model['alpha'] * abs(model['coef']).sum(axis=0)


def test_score(y, eta, metric):
    if metric == 'accuracy':
        return float(np.mean(eta.argmax(axis=1) == y))
    if metric == 'log_loss':
        values = np.logaddexp(0., (1. - 2. * y) * eta)
    elif metric == 'poisson_deviance':
        values = 2. * (np.exp(eta) - y + y * (np.log(np.maximum(y, 1.)) - eta))
    elif metric == 'huber':
        error = abs(eta - y)
        values = np.where(error <= 1., .5 * error**2, error - .5)
    else:
        values = np.square(y - eta)
    return float(np.mean(values))


def compare(fit, train, y, val, vy, test, ty, options, selection, methods, repeats):
    validation = None if 'cv' in selection else (val, vy)
    calls = {method: partial(fit, train, y, validation_data=validation, selection_method=method, **options, **selection)
             for method in methods}
    warm = {key: call() for key, call in calls.items()}
    pairs = {method: (model['degree'], model['alpha']) for method, model in warm.items()}
    for pair in dict.fromkeys(pairs.values()):
        calls[pair] = partial(fit, train, y, *pair, **options)
        warm[pair] = calls[pair]()
    times = {key: [] for key in calls}
    errors = {method: {'objective': 0., 'test_predictor': 0., 'support_difference': 0} for method in methods}
    for i in range(repeats):
        order = list(calls)
        start_at = i % len(order)
        models = {}
        for key in order[start_at:] + order[:start_at]:
            start = perf_counter()
            models[key] = calls[key]()
            times[key].append(perf_counter() - start)
        predictors = {}
        for key, model in models.items():
            assert np.all(model['converged']) and np.max(model['kkt_violation']) <= options['tol']
            assert model['stats']['full_transform_calls'] == 0 and len(model['words']) <= options['max_words']
            np.testing.assert_allclose(model['objective'], training_objective(model, y), rtol=1e-9, atol=1e-12)
            predictors[key] = ps.sig_lasso_predict(test, model, n_jobs=options['n_jobs'])
        for method, pair in pairs.items():
            a, b = models[method], models[pair]
            assert (a['degree'], a['alpha']) == pair
            za, zb = predictors[method], predictors[pair]
            err = errors[method]
            err['objective'] = max(err['objective'], float(np.max(abs(a['objective'] - b['objective']))))
            err['test_predictor'] = max(err['test_predictor'], float(np.max(abs(za - zb))))
            err['support_difference'] = max(err['support_difference'], len(set(a['words']) ^ set(b['words'])))
            if options['loss'] == 'logistic':
                pa, pb = (np.exp(-np.logaddexp(0., -z)) for z in (za, zb))
                err['probability'] = max(err.get('probability', 0.), float(np.max(abs(pa - pb))))
            if options['loss'] == 'logistic' or selection['scoring'] == 'accuracy':
                threshold = 0. if options['loss'] == 'logistic' else .5
                ca, cb = (z.argmax(axis=1) if z.ndim == 2 else z >= threshold for z in (za, zb))
                err['test_classes'] = max(err.get('test_classes', 0), int(np.sum(ca != cb)))
    for method, pair in pairs.items():
        scores = warm[method]['selection']
        seconds = dict(automatic=times[method], fixed=times[pair])
        medians = {key: float(np.median(values)) for key, values in seconds.items()}
        yield method, dict(degree=pair[0], alpha=pair[1], words=len(warm[method]['words']), fixed_words=len(warm[pair]['words']),
                           scoring=scores['scoring'], score=scores['score'], test_score=test_score(ty, predictors[method], scores['scoring']),
                           candidates=len(scores['candidates']), validated=len(scores.get('cv_candidates', scores['candidates'])),
                           native_fits=scores['native_fits'],
                           unconverged=sum(row['status'] == 'unconverged' for row in scores['candidates']), seconds=seconds,
                           median_seconds=medians, ratio=medians['automatic'] / medians['fixed'], max_difference=errors[method])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arabic', type=Path, help='Use the saved Spoken Arabic Digits prepared.npz')
    parser.add_argument('--loss', nargs='+', choices=['squared', 'logistic', 'poisson', 'huber'])
    parser.add_argument('--features', nargs='+', choices=['sig', 'log'], default=['sig', 'log'])
    parser.add_argument('--max-degree', type=int, default=4)
    parser.add_argument('--alpha-grid', type=float, nargs='+')
    parser.add_argument('--max-words', type=int)
    parser.add_argument('--cv', type=int, help='Use training-only cross-validation in place of the validation split')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--tol', type=float, default=1e-8)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--seed', type=int, default=7201, help='Synthetic data seed')
    parser.add_argument('--selection-method', choices=['grid', 'adaptive', 'both'], default='grid')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.arabic:
        with np.load(args.arabic) as data:
            train, val, test = (data[k].copy(order='C') for k in ('train', 'validation', 'test'))
            labels = (data['response'].copy(order='C'), data['labels'].copy(), data['test_labels'].copy())
        targets = dict(squared=labels, logistic=labels)
    else:
        train, val, test, targets = synthetic(args.seed)
    with threadpool_limits(limits=1):
        for loss in args.loss or targets:
            if loss not in targets:
                parser.error(f'No {loss} targets for this dataset')
            for mode in args.features:
                fit = ps.sig_lasso if mode == 'sig' else ps.log_sig_lasso
                options = dict(loss=loss, n_jobs=args.jobs, tol=args.tol, max_iter=3000,
                               max_words=args.max_words if args.max_words is not None else (500 if args.arabic else 100))
                if mode == 'sig' and args.arabic:
                    options['tree_order'] = 'outside'
                selection = dict(max_degree=args.max_degree, alpha_grid=args.alpha_grid,
                                 scoring='accuracy' if args.arabic else 'auto')
                if args.cv is not None:
                    selection['cv'] = args.cv
                y, vy, ty = targets[loss]
                methods = ('grid', 'adaptive') if args.selection_method == 'both' else (args.selection_method,)
                for method, result in compare(fit, train, y, val, vy, test, ty, options, selection, methods, args.repeats):
                    print(json.dumps(dict(dataset='arabic' if args.arabic else 'synthetic', seed=None if args.arabic else args.seed,
                                          features=mode, **options, selection_options=dict(selection, selection_method=method),
                                          **result)), flush=True)


if __name__ == '__main__':
    main()
