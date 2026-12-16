#!/usr/bin/env python3
"""Pass 29E. Re-score live TRC2 and price paired, prompt-held-out tree plans.

Requires Python 3.9+ and a C++17 compiler. No learned target surrogate.
Only the incremental calibrator is cross-fitted. The stock Pass 26C scorer
is frozen and was itself fitted on this capture. K is limited to the rows
present, through the first changed draft inclusive (before seeing targets).
A caught fork earns one bonus. TRC2 has no alternate-path continuations.
"""
import argparse
import csv
import ctypes as C
import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from collections import Counter
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
FOLDS = 5
DEPTHS = 5
TRACE_SHA256 = 'a880071c4a07776c374d741bc93dd20a5576632bae7c0719928c4a77b7b7f0bf'

# Exact held-out (tokens, microseconds) by prompt fold. Protect the sign of
# even tiny rate deltas without depending on rounded printed rates.
EXPECTED = [
    (755, [(1895, 27514400), (1896, 27541000), (1895, 27515600), (1897, 27555750)]),
    (689, [(1894, 25354300), (1898, 25378550), (1894, 25353100), (1898, 25376150)]),
    (629, [(1906, 23453900), (1905, 23456250), (1906, 23452700), (1905, 23453300)]),
    (619, [(1569, 22476750), (1576, 22506950), (1569, 22475550), (1576, 22505750)]),
    (611, [(1585, 22295800), (1587, 22309600), (1585, 22298750), (1587, 22310800)]),
]


class Step(C.Structure):
    _fields_ = [('p', C.c_double * DEPTHS * 3), ('primary', C.c_int * DEPTHS),
                ('sibling', C.c_int * DEPTHS)] + [
        (name, C.c_int) for name in 'k rejected rank planned_k forks caught y_root cost_us'.split()]


def native(directory):
    lib = Path(directory) / 'oracle.so'
    subprocess.run([os.environ.get('CXX', 'clang++'), '-std=c++17', '-O2', '-Wall',
                    '-Wextra', '-Werror', '-shared', '-fPIC', '-I', str(ROOT / 'include'),
                    str(Path(__file__).with_suffix('.cpp')), '-o', str(lib)], check=True)
    api = C.CDLL(str(lib))
    api.score_row.argtypes = [C.c_char_p, C.c_uint64, C.POINTER(C.c_double), C.POINTER(C.c_int)]
    api.replay.argtypes = [C.POINTER(Step), C.c_int, C.POINTER(C.c_float), C.c_float, C.c_int]
    api.replay.restype = None
    api.check_model.argtypes = [C.POINTER(C.c_float), C.c_int]
    return api


class Row(NamedTuple):
    step: int
    primary: int
    sibling: int
    rank: int  # zero means outside the 16 clean candidates
    probs: tuple
    same: bool
    logged_hit: bool


def load(path, api, seed_base):
    episodes = []
    previous = -1
    with path.open('rb') as f:
        magic, version, hidden, topk, vocab, world, _ = struct.unpack('<8s6I', f.read(32))
        if (magic, version, topk, world) != (b'DS41TRC2', 2, 32, 4) or not hidden:
            raise ValueError('Expected global TP4 DS41TRC2 v2')
        stride = 576 + 2 * hidden
        size = os.fstat(f.fileno()).st_size - 32
        if size <= 0 or size % stride:
            raise ValueError('Empty or partial TRC2 record')
        for i in range(size // stride):
            buf = f.read(576)
            f.seek(2 * hidden, 1)
            sid, pos, slot, d, k, prev, draft, target, flag, conf, temp, lse = struct.unpack_from(
                '<QI7i3f', buf)
            if d == 0:
                if episodes and len(rows) < min(key[2], DEPTHS):
                    raise ValueError(f'Incomplete step {key[0]}')
                if previous < 0 or pos <= previous:
                    episodes.append([])
                previous = pos
                rows = []
                episodes[-1].append(rows)
                key = sid, slot, k
                live = True
            if (not episodes or key != (sid, slot, k) or d != len(rows)
                    or pos != previous + d or not 0 <= d < k <= 8
                    or (d and prev != last) or not 0 <= target < vocab
                    or temp != 1 or not math.isfinite(conf + lse)):
                raise ValueError(f'Invalid row {i} (step {sid}, depth {d})')
            last = draft
            live = live and draft == target
            if flag != live:
                raise ValueError(f'Bad prefix flag at row {i}')
            if d >= DEPTHS:  # no Bayes calibration for suffix rows
                rows.append(None)
                continue
            p, ids = (C.c_double * 3)(), (C.c_int * 2)()
            rank = api.score_row(buf, seed_base + len(episodes) - 1, p, ids)
            if rank < 0 or not all(0 <= x <= 1 for x in p):
                raise ValueError(f'Check Philox seed or logits at step {sid}, depth {d}')
            rows.append(Row(sid, ids[0], ids[1], rank, tuple(p), ids[0] == draft, target == draft))
    # The writer can omit non-neural suffixes, even if k_actual includes them.
    if len(rows) < min(key[2], DEPTHS):
        raise ValueError(f'Incomplete step {key[0]}')
    return [[rows[:DEPTHS] for rows in ep] for ep in episodes]


def supported(rows):
    for d, row in enumerate(rows):
        if not row.same:
            return rows[:d+1]
    return rows


def steps_for(ep):
    batch = (Step * len(ep))()
    for step, rows in zip(batch, ep):
        step.k = step.rejected = len(rows)
        for d, row in enumerate(rows):
            step.primary[d], step.sibling[d] = row.primary, row.sibling
            for r, p in enumerate(row.probs):
                step.p[r][d] = p
            if row.rank != 1 and step.rejected == step.k:
                step.rejected, step.rank = d, row.rank
    return batch


def write_ledger(path, raw, batches):
    """One row per step. Blank depths mean no rejection within the stated K."""
    with path.open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['episode', 'fold', 'step', 'logged_k_to_5', 'logged_reject',
                      'logged_bayes_rank', 'supported_k', 'bayes_reject', 'bayes_rank',
                      'planned_k', 'planned_f', 'caught', 'y_trigger_match'])
        for i, (episode, batch) in enumerate(zip(raw, batches)):
            for rows, step in zip(episode, batch):
                d = next((d for d, r in enumerate(rows) if not r.logged_hit), None)
                rejected = step.rejected < step.k
                out.writerow([i, i % FOLDS, rows[0].step, len(rows), d,
                              rows[d].rank if d is not None else None, step.k,
                              step.rejected if rejected else None, step.rank if rejected else None,
                              step.planned_k, step.forks, step.caught, step.y_root])


def ledger(episodes, logged=False):
    counts = [Counter() for _ in range(DEPTHS)]
    for ep in episodes:
        for rows in ep:
            for d, row in enumerate(rows):
                if not (row.logged_hit if logged else row.rank == 1):
                    counts[d][row.rank] += 1
                    break
    return counts


def report(counts, catches=None):
    print('d  reject absent rank1 rank2 rank3  4-8 9-16  2-16' +
          ('   F1*  F2*  F1  F2  Y-trigger' if catches else ''))
    for d, c in enumerate(counts + [sum(counts, Counter())]):
        n = sum(c.values())
        values = [n, c[0], c[1], c[2], c[3], sum(c[i] for i in range(4, 9)),
                  sum(c[i] for i in range(9, 17)), n-c[0]-c[1]]
        if catches:
            values += [c[2], c[2]+c[3]] + [sum(x.values()) if d == DEPTHS else x[d]
                                             for x in catches]
        print('Σ' if d == DEPTHS else d, *(f'{x:5}' for x in values))


def survival(episodes, fits):
    print('d    n reach  hits   P(hit)  P(hit|prefix)   ratio     S    mean(prod p)   S-prod    OOF joint')
    for d in range(DEPTHS):
        cohort = [rows[:d+1] for ep in episodes for rows in ep if len(rows) > d]
        n = len(cohort)
        reached = [rs for rs in cohort if all(row.rank == 1 for row in rs[:-1])]
        if not reached:
            print(d, n, 'no reached rows')
            continue
        hits = sum(rs[d].rank == 1 for rs in reached)
        marginal = sum(rs[d].rank == 1 for rs in cohort) / n
        conditional = hits / len(reached)
        ratio = conditional / marginal if marginal else math.nan
        estimate = sum(math.prod(row.probs[0] for row in rs) for rs in cohort) / n
        # Use the same cohort for held-out predicted S as for the observed S.
        joint = 0.
        for i, ep in enumerate(episodes):
            odds = fits[i % FOLDS]
            for rows in ep:
                if len(rows) > d:
                    pred = 1.
                    for j, row in enumerate(rows[:d+1]):
                        p = row.probs[0]
                        pred *= p*odds[j] / (1-p + p*odds[j])
                    joint += pred
        print(f'{d} {n:4} {len(reached):5} {hits:5} {marginal:9.5f} {conditional:11.5f}'
              f' {ratio:9.5f} {hits/n:8.5f} {estimate:11.5f} {hits/n-estimate:+10.5f} {joint/n:11.5f}')


def fit(train):
    # Penalized logistic intercept with the frozen logit as offset. One Newton
    # step at identity, fixed ridge 16. The last coefficient prices the rank-2
    # fork among misses when p2 >= p1/2, pooled across depths.
    residual = [0.] * (DEPTHS+1)
    curvature = [16.] * (DEPTHS+1)
    for ep in train:
        for rows in ep:
            for d, row in enumerate(rows):
                p, q, _ = row.probs
                if d:
                    residual[d] += (row.rank == 1) - p
                    curvature[d] += p * (1-p)
                if row.rank != 1:
                    if 2*q >= p and p < 1:
                        u = min(1., q/(1-p))
                        residual[-1] += (row.rank == 2) - u
                        curvature[-1] += u * (1-u)
                    break
    return [math.exp(a/b) for a, b in zip(residual, curvature)]


def replay(api, batches, odds, fork_odds=1., forks=2):
    tokens = micros = 0
    catches, triggers = Counter(), Counter()
    weights = (C.c_float * DEPTHS)(*odds) if odds else None
    for batch in batches:
        api.replay(batch, len(batch), weights, fork_odds, forks)
        for step in batch:
            tokens += 1 + min(step.rejected, step.planned_k) + step.caught
            micros += step.cost_us
            if step.caught:
                catches[step.rejected] += 1
            if step.y_root:
                triggers[step.rejected] += 1
    return (tokens, micros), catches, triggers


def rate(result):
    tokens, micros = result
    return 1e6*tokens / micros


def audit(api, raw, check, ledger_path):
    episodes = [[supported(rows) for rows in ep] for ep in raw]
    batches = [steps_for(ep) for ep in episodes]
    if len(episodes) < FOLDS:
        raise ValueError('Need at least five prompt episodes')
    print(len(batches), 'episodes,', sum(map(len, batches)), 'steps')
    print('Logged first misses by current Bayes rank (rank1 = changed primary)')
    report(ledger(raw, logged=True))
    print('Bayes first misses, supported prefixes. * oracle depth, F1/F2 planned, Y trigger only')
    _, f1, _ = replay(api, batches, None, forks=1)
    _, f2, y = replay(api, batches, None)
    report(ledger(episodes), [f1, f2, y])
    if ledger_path:
        write_ledger(ledger_path, raw, batches)
    censored = sum(len(rows) > s.k and s.rejected == s.k
                   for ep, steps in zip(raw, batches) for rows, s in zip(ep, steps))
    print(censored, 'steps stop after a changed Bayes hit with no valid next target')
    print('Depth cohorts change with available K. Each comparison uses the same rows.')
    fits = [fit(ep for i, ep in enumerate(episodes) if i % FOLDS != fold)
            for fold in range(FOLDS)]
    survival(episodes, fits)
    print('Fold  n   independent     joint       near-tie    both   (modelled tok/s)')
    records = []
    for fold, coeff in enumerate(fits):
        held = [b for i, b in enumerate(batches) if i % FOLDS == fold]
        n = sum(map(len, held))
        results = [replay(api, held, odds, fork)[0] for odds, fork in
                   [(None, 1), (coeff[:-1], 1), (None, coeff[-1]), (coeff[:-1], coeff[-1])]]
        records.append((n, results))
        print(fold, n, *(f'{rate(r):12.6f}' for r in results))
    total = sum(n for n, _ in records)
    pooled = [tuple(map(sum, zip(*group))) for group in zip(*(rs for _, rs in records))]
    print('Σ', total, *(f'{rate(r):12.6f}' for r in pooled))
    # Compare ratios exactly. A pooled win cannot rescue a regressing fold.
    passed = []
    for i, label in enumerate(('joint', 'near-tie', 'both'), 1):
        gates = [rs[i][0] * rs[0][1] > rs[0][0] * rs[i][1]
                 for _, rs in records + [(total, pooled)]]
        passed.append(all(gates))
        print(label, 'eligible' if passed[-1] else 'disabled',
              'folds with strict gain', sum(gates[:-1]), '/', FOLDS)
    refit = fit(episodes)
    print('Full-data odds (d0..4, near-tie)', *refit)
    if check:
        if len(episodes) != 29 or records != EXPECTED:
            raise AssertionError(f'Unexpected prompt CV totals {records}')
        if any(passed) or not api.check_model((C.c_float * DEPTHS)(*refit[:-1]), passed[0]):
            raise AssertionError('Review the CV gate, runtime default and refit odds')
        if (sum(f1.values()), sum(f2.values()), sum(y.values())) != (529, 716, 446):
            raise AssertionError('Changed fork recovery counts')
        print('Exact Pass 29E replay verified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path, help='path to an external sequential TP4 TRC2 capture')
    parser.add_argument('--seed-base', type=int, default=20261216)
    parser.add_argument('--ledger', type=Path, help='write baseline F<=2 step ledger (CSV)')
    parser.add_argument('--check', action='store_true', help='check reference trace and exact CV totals')
    args = parser.parse_args()
    if args.check:
        digest = hashlib.sha256()
        with args.trace.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                digest.update(chunk)
        if digest.hexdigest() != TRACE_SHA256:
            raise ValueError('Expected the original 3303-step capture for --check')
    build = ROOT / 'build'
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as directory:
        api = native(directory)
        audit(api, load(args.trace, api, args.seed_base), args.check, args.ledger)


if __name__ == '__main__':
    main()
