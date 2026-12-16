#!/usr/bin/env python3
"""Train DS41C16C on T=1 TRC2. Validate shared-noise labels before any fit."""
import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import train_p33b_b2_adapter as b2
from train_p19e_res16_adapter import fnv1a64_fast, philox_gumbel_f32_torch as gumbel

V, H, N, K = 129280, 5120, 16, 5
C, E, D, M, P, W = 64, 16, 16, 16, 32, 32


def load_trace(path):
    """Vectorized TRC2 read. Keep positions across unlogged forward jumps per slot."""
    with open(path, "rb") as f:
        header = struct.unpack("<8s6I", f.read(32))
    if header[:-1] != (b"DS41TRC2", 2, H, 32, V, 4) or header[-1] not in (0, 1):
        raise ValueError(f"expected TP4 TRC2, got {header}")
    dtype = np.dtype([
        ("step", "<u8"), ("pos", "<u4"),
        *[(k, "<i4") for k in ("slot", "depth", "k", "prev", "draft_toks", "target_toks", "accepted")],
        *[(k, "<f4") for k in ("conf", "temperature", "draft_lse", "target_lse",
                               "draft_y_logit", "target_y_logit")],
        ("draft_top_ids", "<i4", 32), ("draft_top_logits", "<f4", 32),
        ("target_top_ids", "<i4", 32), ("target_top_logits", "<f4", 32),
        ("hidden", "<f2" if header[-1] else "<u2", H)])
    assert dtype.itemsize == 576 + H*2
    raw = np.memmap(path, dtype=dtype, mode="r", offset=32)
    order = np.lexsort((raw["depth"], raw["slot"], raw["step"]))
    starts = np.flatnonzero(raw["depth"][order] == 0)
    first = order[starts]
    sizes = np.diff(np.append(starts, len(raw)))
    declared = raw["k"][first]
    if (not len(first) or starts[0] or np.any(declared > 8) or
            np.any(sizes < np.minimum(K, declared)) or np.any(sizes > declared)):
        raise ValueError("missing or duplicate TRC2 rows")
    root = np.repeat(first, sizes)
    depth = np.arange(len(order)) - np.repeat(starts, sizes)
    if (not all(np.array_equal(raw[key][order], raw[key][root]) for key in ("slot", "step", "k"))
            or not np.array_equal(depth, raw["depth"][order])
            or not np.array_equal(raw["pos"][order], raw["pos"][root] + depth)
            or np.any((depth[1:] > 0) & (raw["prev"][order[1:]] != raw["draft_toks"][order[:-1]]))):
        raise ValueError("inconsistent TRC2 step, position or prefix")
    slots, ep, count = {}, [], 0
    for slot, pos in zip(raw["slot"][first], raw["pos"][first]):
        if slot not in slots or pos <= slots[slot][0]:
            count += 1
            slots[slot] = (pos, count-1)
        episode = slots[slot][1]
        slots[slot] = (pos, episode)
        ep.append(episode)
    mask = np.arange(K) < sizes[:, None]
    index = order[starts[:, None] + np.where(mask, np.arange(K), 0)]
    tr = {name: torch.from_numpy(raw[name][index]) for name in dtype.names
          if name not in ("step", "slot", "depth", "k", "pos", "hidden")}
    hidden = torch.from_numpy(raw["hidden"][index])
    tr.update(x_norm=hidden.to(torch.bfloat16) if header[-1] else hidden.view(torch.bfloat16),
              mask=torch.from_numpy(mask), seq_pos=torch.tensor(raw["pos"][first].astype(np.int64)),
              ep_id=torch.tensor(ep), n_episodes=count, vocab_size=V, hidden_size=H, world_size=4)
    return tr


def recover_seeds(tr, args):
    """TRC2 has no seed field. Check every winner against every recorded competitor."""
    device = args.device
    n = tr["n_episodes"]
    s, d = tr["mask"].nonzero(as_tuple=True)
    episode = tr["ep_id"][s].to(device)
    pos = (tr["seq_pos"][s]+d).to(device)
    ids = torch.cat((tr["target_toks"][s, d, None], tr["target_top_ids"][s, d]), 1).to(device)
    val = torch.cat((tr["target_y_logit"][s, d, None], tr["target_top_logits"][s, d]), 1).to(device)
    # Some writers omit wrong-path winners after the first rejection. No
    # planner replay may continue past a rejected logged token.
    prefix = (tr["draft_toks"] == tr["target_toks"]) & tr["mask"]
    reached = F.pad(prefix[:, :-1].long().cumprod(1).bool(), (1, 0), value=True)
    observed = (ids[:, 0] >= 0) & (val[:, 0] > -1e20)
    if ((reached[s, d].to(device) & ~observed).any() or
            ((ids[observed] < 0) | (ids[observed] >= V)).any() or
            not torch.isfinite(val[observed]).all()):
        raise ValueError("missing reached winner or invalid target labels")

    def bad(row, seed):
        scores = val[row].double() + gumbel(seed[..., None], pos[row][..., None], ids[row])
        return scores[..., 0] + 1e-5 < scores[..., 1:].amax(-1)

    jobs = torch.arange(n, device=device)
    groups = jobs
    if args.episode_seeds:
        # Explicit [seed, group] rows also allow grouping fragments of the same request.
        pairs = json.loads(Path(args.episode_seeds).read_text())
        if len(pairs) != n or any(len(pair) != 2 or not all(type(v) is int for v in pair)
                                  for pair in pairs):
            raise ValueError(f"expected {n} [seed, group] pairs")
        if len({s for s, _ in pairs}) != len(set(map(tuple, pairs))):
            raise ValueError("cannot split a seed across groups")
        seeds, groups = torch.tensor([[signed_seed(s), g] for s, g in pairs],
                                     device=device, dtype=torch.long).T
    elif args.collector_prompts:
        prompts = args.collector_prompts
        groups = jobs % prompts
        seeds = signed_seed(args.seed_base) + groups + jobs.div(prompts, rounding_mode="floor")*10000
        # Concurrent collector jobs may be admitted in a different order.
        # Test informative rows in small chunks before validating the entire assignment.
        candidates = []
        gap = val[:, 1] - val[:, 2]
        for e in range(n):
            ix = ((episode == e) & observed).nonzero().flatten()
            viable = jobs
            for chunk in ix[gap[ix].argsort()].split(32):
                if len(viable) <= 1:
                    break
                viable = viable[~bad(chunk[:, None], seeds[viable][None, :]).any(0)]
            candidates.append(set(viable.tolist()))
        # A short final episode may have several possible seeds locally but
        # only one left after the other requests have been identified.
        mapping = [-1]*n
        used = set()
        while len(used) < n:
            before = len(used)
            for e, possible in enumerate(candidates):
                if mapping[e] >= 0:
                    continue
                possible.difference_update(used)
                if not possible:
                    raise ValueError(f"no distinct collector seed for episode {e}")
                if len(possible) == 1:
                    mapping[e] = possible.pop()
                    used.add(mapping[e])
            if len(used) == before:
                raise ValueError("ambiguous collector assignment, supply --episode-seeds")
        job = torch.tensor(mapping, device=device)
        seeds, groups = seeds[job], groups[job]
    else:
        seeds = signed_seed(args.seed_base) + jobs
    for chunk in observed.nonzero().flatten().split(8192):
        if bad(chunk, seeds[episode[chunk]]).any():
            raise ValueError("Philox winner mismatch. Check --seed-base, --collector-prompts or --episode-seeds")
    return seeds[episode], pos, groups[tr["ep_id"].to(device)]


def signed_seed(value):
    if not 0 <= value < 2**64:
        raise ValueError("expected an unsigned 64-bit seed")
    return value if value < 2**63 else value-2**64


def prepare(tr, args):
    seeds, pos, groups = recover_seeds(tr, args)
    data = b2.prepare(tr, args.device)
    s, d = tr["mask"].nonzero(as_tuple=True)
    depth = d.to(args.device)
    ids, v = data["ids"], data["v"]
    valid = v > -1e8
    if (valid.sum(1) < 3).any() or not torch.isfinite(data["x"]).all():
        raise ValueError("need finite hidden states and at least three visible candidates")
    lse = tr["draft_lse"][s, d].to(args.device)
    prev = tr["prev"][s, d, None].to(args.device)
    conf = tr["conf"][s, d].to(args.device)
    conf = torch.where((conf >= 0) & (conf <= 1), conf, -1.)
    lp = (v-lse[:, None]).clamp(-25, 0)
    p = lp.double().exp().float()*valid
    tail = (1-p.double().sum(1)).clamp(1e-7, 1).float()
    ent = (-(p*lp).sum(1)-tail*tail.log())*.2
    onehot = (depth[:, None] == torch.arange(K, device=depth.device)).float()
    rank = torch.arange(N, device=depth.device).expand_as(v)
    gap = (v[:, 0]-v[:, 1]).clamp(0, 16)*.25
    feat = torch.stack(torch.broadcast_tensors(
        v.clamp(-64, 64)/32, (v-v[:, :1]).clamp(-20, 0)*.25, p, ent[:, None], rank/15,
        (ids == prev).float(), conf[:, None], (lse+tail.log())[:, None]/32, tail[:, None],
        gap[:, None], (rank == 0).float(), *onehot.split(1, 1)), -1)
    data.update(features=feat, conf=conf, ent=ent, onehot=onehot, tail=tail, lse=lse,
                noise=gumbel(seeds[:, None], pos[:, None], ids), group=groups,
                y=tr["target_toks"][s, d].to(args.device))
    return data


class Ranker(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.proj = nn.Linear(H, C, bias=False)
        self.emb = nn.Embedding(V, E)
        self.context = nn.Linear(C, E, bias=False)
        self.hidden = nn.Linear(C+D, M)
        self.out = nn.Linear(M, 1, bias=False)
        nn.init.zeros_(self.emb.weight)
        nn.init.zeros_(self.out.weight)
        self.register_buffer("scale", torch.tensor(scale).half().float())

    def forward(self, x, ids, feat):
        ctx = self.proj(F.dropout(x.float(), .25, self.training)).tanh()
        interaction = (self.context(ctx).unsqueeze(-2)*self.emb(ids)).sum(-1)
        inp = torch.cat((ctx.unsqueeze(-2).expand(*ids.shape, C), feat), -1)
        raw = interaction + self.out(self.hidden(inp).relu()).squeeze(-1)
        return self.scale*raw.tanh()


def export(path, ranker, planner):
    parts = [ranker.scale, *ranker.parameters(), *planner.parameters()]
    payload = b"".join(t.detach().cpu().numpy().astype("<f2").tobytes() for t in parts)
    weights = np.frombuffer(payload, dtype="<f2")
    if not np.isfinite(weights).all() or np.abs(weights).max() > 64 or not 0 < weights[0] <= 3:
        raise ValueError("invalid FP16 weights")
    header = struct.pack("<8s10IQ", b"DS41C16C", 1, V, H, N, C, E, D, M, P, W,
                         fnv1a64_fast(payload))
    Path(path).write_bytes(header + payload)
    print(f"DS41C16C bytes={len(header)+len(payload)} path={path}")


def fit_ranker(data, idx, args):
    model = Ranker(args.scale).to(idx.device)
    # The 5,120-dimensional input can memorize small captures in a few updates.
    opt = torch.optim.AdamW([dict(params=model.proj.parameters(), lr=args.lr*.1),
                             dict(params=model.emb.parameters(), lr=args.lr*.25),
                             dict(params=[*model.context.parameters(), *model.hidden.parameters(),
                                          *model.out.parameters()], lr=args.lr*2)],
                            weight_decay=.01, fused=idx.is_cuda)
    train = dict(data, feat=data["features"])
    for _ in range(args.epochs):
        for batch in idx[torch.randperm(len(idx), device=idx.device)].split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            # Weight every labelled row equally for KL. Fully labelled packets
            # are too rare to give a handful of them half the gradient.
            stats = b2.stats(train, batch, model)
            acc = (stats[4] + stats[6]) / (stats[5] + stats[7])
            loss = stats[0]/stats[1].clamp_min(1) - args.acc_weight*acc
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    return model.half().float().eval()


def plan_features(data, r, z, order, noisy):
    # Three ordered blocks encode perturbed rank. Include clean rank and rank displacement.
    i = order[:, :3]
    best = noisy.gather(1, order[:, :4])
    lse = data["lse"][r]
    tail = data["tail"][r]
    clean = z.gather(1, i)
    feats = torch.stack(((clean-lse[:, None]).clamp(-20, 4)*.25,
                         data["noise"][r].gather(1, i)*.25,
                         (best[:, :1]-best[:, :3]).clamp_max(20)*.25, i/15,
                         (i-torch.arange(3, device=r.device))/15,
                         (clean-lse[:, None]).clamp(-25, 3).exp()), -1)
    gaps = (best[:, :-1]-best[:, 1:]).clamp_max(20)*.25
    other = (noisy.gather(1, order[:, 3:])-best[:, :1]).exp().sum(1)
    aux = torch.stack((tail, tail.log()*.2, data["ent"][r], data["conf"][r],
                       (best[:, 0]-lse-tail.log()).clamp(-20, 20)*.2, other), -1)
    return torch.cat((feats.flatten(1), gaps, aux, data["onehot"][r]), -1)


@torch.no_grad()
def replay(data, idx, model, planner=None, calibration=False):
    """Stop at a rejection OR a change to the recorded prefix, inclusive."""
    lookup, mask = data["lookup"][idx], data["mask"][idx]
    r = lookup[mask]
    z = data["v"][r]
    if model is not None:
        key = "features" if isinstance(model, Ranker) else "feat"
        z = z + model(data["x"][r], data["ids"][r], data[key][r])
    noisy = z + data["noise"][r]
    order = noisy.argsort(dim=1, descending=True, stable=True)
    hit = data["ids"][r].gather(1, order[:, :3]) == data["y"][r, None]
    stay = hit[:, 0] & data["logged"][r].gather(1, order[:, :1]).squeeze(1)
    cont = torch.zeros_like(mask)
    cont[mask] = stay
    reached = mask & F.pad(cont[:, :-1].long().cumprod(1).bool(), (1, 0), value=True)
    take = reached[mask]
    target = torch.where(hit.any(1), hit.long().argmax(1), 3)[take]
    if isinstance(model, Ranker):
        feat = plan_features(data, r[take], z[take], order[take], noisy[take])
        if calibration:
            return feat, target
        prob = planner(feat).softmax(1)
    else:
        # Raw perturbed softmax heuristic, including tail, before Pass 36C calibration.
        tail_lse = data["lse"][r] + data["tail"][r].log()
        raw = torch.cat((noisy, tail_lse[:, None]), 1).softmax(1)
        top = raw.gather(1, order[:, :3])[take]
        prob = torch.cat((top, (1-top.sum(1, keepdim=True)).clamp_min(0)), 1)
    actual = (target[:, None] == torch.arange(4, device=idx.device)).float()
    brier = (prob-actual).square().sum()
    nll = -prob.gather(1, target[:, None]).clamp_min(1e-30).log().sum()
    successes = torch.zeros_like(mask)
    successes[reached] = target == 0
    full = mask.all(1)
    joint = b2.agreement(data["p"][r], z.softmax(1))
    stay_prob = torch.zeros_like(mask, dtype=z.dtype)
    stay_prob[mask] = (joint*data["logged"][r]).sum(1)
    exposure = F.pad(stay_prob[:, :-1].cumprod(1), (1, 0), value=1.)
    expected = torch.zeros_like(stay_prob)
    expected[mask] = joint.sum(1)
    acc = (expected*exposure).sum(1)
    return torch.stack([acc[full].sum(), full.sum(), acc.sum(), mask[:, 0].sum(),
                        successes[full].sum(), full.sum(), brier, reached.sum(), nll, reached.sum(),
                        (prob[:, 0]-actual[:, 0]).sum(), reached.sum(),
                        *[v for j in range(3) for v in (successes[:, j].sum(), reached[:, j].sum())]]).double()


def fit_pair(data, train_groups, args):
    # Cross-fit the planner's inputs, so its supervision sees unseen-episode
    # ranker errors even for the final export. No outer labels enter either head.
    def indices(groups):
        return torch.isin(data["group"], groups).nonzero().flatten()

    samples = []
    left, right = train_groups.tensor_split(2)
    for fit, held in ((left, right), (right, left)):
        ranker = fit_ranker(data, indices(fit), args)
        for batch in indices(held).split(args.batch_size):
            samples.append(replay(data, batch, ranker, calibration=True))
    x, y = (torch.cat(v) for v in zip(*samples))
    planner = nn.Sequential(nn.Linear(P, W), nn.ReLU(), nn.Linear(W, 4)).to(x.device)
    opt = torch.optim.AdamW(planner.parameters(), lr=.008, fused=x.is_cuda)
    truth = (y[:, None] == torch.arange(4, device=y.device)).float()
    for _ in range(args.planner_epochs):
        for batch in torch.randperm(len(x), device=x.device).split(512):
            opt.zero_grad(set_to_none=True)
            logits = planner(x[batch])
            loss = F.cross_entropy(logits, y[batch]) + (logits.softmax(1)-truth[batch]).square().sum(1).mean()
            loss.backward()
            opt.step()
    return fit_ranker(data, indices(train_groups), args), planner.half().float().eval()


def report(name, totals):
    result = {}
    for label, stats in zip(("raw", "B2", "B3"), totals):
        keys = ("E[acc]@K=5", "E[acc]@K<=5", "replay@K=5", "Brier", "logloss",
                "primary_bias", "hit0", "hit1", "hit2")
        values = stats.tolist()
        scores = {k: a/b if b else None for k, a, b in zip(keys, values[::2], values[1::2])}
        scores["reached"] = int(values[7])
        scores["full_steps"] = int(values[1])
        result[label] = scores
        print(name, label, *(f"{k}={v:.6f}" if v is not None else f"{k}=n/a" for k, v in scores.items()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-trc2", required=True)
    parser.add_argument("--out-bin", required=True)
    parser.add_argument("--out-json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed-base", "--collector-seed-base", type=int, default=20261216)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collector-prompts", type=int, help="infer shuffled collect_trc2_diverse.py jobs")
    group.add_argument("--episode-seeds", help="JSON list of [seed, group] pairs in episode-start order")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--seed", type=int, default=38)
    parser.add_argument("--scale", type=float, default=3.)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--planner-epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--acc-weight", type=float, default=50.)
    args = parser.parse_args()
    args.wd = 1e-5  # B2 reference trainer
    if args.epochs is None:
        args.epochs = 2 if args.fast else 8
    if args.planner_epochs is None:
        args.planner_epochs = 8 if args.fast else 20
    if (not 0 < args.scale <= 3 or min(args.epochs, args.planner_epochs, args.batch_size,
                                        args.lr, args.acc_weight) <= 0):
        parser.error("require positive hyperparameters and scale <= 3")
    if args.collector_prompts is not None and not 5 <= args.collector_prompts <= 10000:
        parser.error("expected 5..10000 distinct collector prompts")
    start = time.monotonic()
    torch.manual_seed(args.seed)
    data = prepare(load_trace(args.live_trc2), args)
    groups = data["group"].unique()
    if len(groups) < 5:
        parser.error("need at least five independent episode groups")
    groups = groups[torch.randperm(len(groups), device=groups.device)]
    folds, totals = [], []
    for fold, held in enumerate(groups.tensor_split(5), 1):
        train = groups[~torch.isin(groups, held)]
        test = torch.isin(data["group"], held)
        idx = test.nonzero().flatten()
        base, _ = b2.fit(data, (~test).nonzero().flatten(), args, args.epochs)
        ranker, planner = fit_pair(data, train, args)
        stats = torch.stack([sum(replay(data, batch, m, p) for batch in idx.split(args.batch_size))
                             for m, p in ((None, None), (base.bfloat16().float(), None), (ranker, planner))])
        totals.append(stats)
        folds.append(dict(groups=held.tolist(), episodes=data["ep"][idx].unique().tolist(),
                          metrics=report(f"fold={fold}", stats)))
    oof = report("OOF", sum(totals))
    export(args.out_bin, *fit_pair(data, groups, args))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(dict(config=vars(args), folds=folds, oof=oof),
                                                  allow_nan=False, indent=2)+"\n")
    print(f"elapsed={time.monotonic()-start:.2f}s")


if __name__ == "__main__":
    main()
