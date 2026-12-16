#!/usr/bin/env python3
"""Train DS41C16B on recorded T=1 TRC2 logits and hidden states, without a model pack.

The baseline is the identical shortlist with zero correction and shared Gumbel.
TRC2 lacks some shard candidates and some target logits. We report coverage,
conditional KL, and conservative prefix acceptance on the recorded paths.
Use the fit-tree subcommand to calibrate the planner separately.
"""
import argparse
import copy
import json
import math
import statistics
import struct
import sys
from pathlib import Path

K = 5


def fit_tree(paths):
    """Refit planner coefficients from reached-rank ledgers of the host replay.

    Pool adapter variants for the same capture. Split on episode before
    pooling validation predictions so no other variant leaks across folds.
    No PyTorch dependency, no edits to DS41C16B, no fit on unobserved paths.
    """
    def logit(x):
        x = min(1-1e-4, max(1e-4, x))
        return math.log(x / (1-x))

    def predict(w, x):
        return 1 / (1 + math.exp(-sum(a*b for a, b in zip(w, x))))

    def solve(rows):
        # Newton steps for ridge logistic regression, including the intercept.
        # The positive ridge makes the tiny (<=5) Hessian positive definite.
        n = len(rows[0][1])
        w = [0.] * n
        for _ in range(20):
            h = [[0.] * (n+1) for _ in w]
            for i, wi in enumerate(w):
                h[i][i], h[i][-1] = 3., -3.*wi
            for _, x, y, _ in rows:
                p = predict(w, x)
                for i, u in enumerate(x):
                    scale = p*(1-p)*u
                    for j, v in enumerate(x):
                        h[i][j] += scale*v
                    h[i][-1] += (y-p)*u
            for i in range(n):
                h[i] = [v/h[i][i] for v in h[i]]
                for j in range(n):
                    if i != j:
                        h[j] = [a-h[j][i]*b for a, b in zip(h[j], h[i])]
            w = [wi+row[-1] for wi, row in zip(w, h)]
            if max(abs(row[-1]) for row in h) < 1e-7:
                return w
        raise ValueError("tree calibration did not converge")

    fits = {key: [] for key in ("primary", "sibling", "primary_no_conf",
                                 "sibling_no_conf", "primary_only")}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            ep, depth, conf, p, q, r, hit = map(float, line.split())
            if not (ep.is_integer() and ep >= 0 and depth in range(K) and hit in range(4)
                    and all(0 <= v <= 1 for v in (p, q, r)) and p+q+r <= 1.00001
                    and math.isfinite(conf)):
                raise ValueError(f"invalid tree ledger row in {path}")
            b = min(1., q/max(1e-7, 1-p))
            c = min(1., r/max(1e-7, 1-p-q))
            fold = int(ep) % 5
            z = logit(p)
            if 0 <= conf <= 1:
                fits["primary"].append((fold, [1, z, conf, depth, b], hit == 1, p))
            fits["primary_no_conf"].append((fold, [1, z, depth, b], hit == 1, p))
            fits["primary_only"].append((fold, [1, z, depth], hit == 1, p))
            for rank, prob in ((2, b), (3, c)):
                if 0 < hit < rank:
                    break
                x = [1, logit(prob)]
                if 0 <= conf <= 1:
                    fits["sibling"].append((fold, x+[conf], hit == rank, prob))
                fits["sibling_no_conf"].append((fold, x, hit == rank, prob))

    if not fits["primary_only"]:
        raise ValueError("empty calibration ledger")
    for name, rows in fits.items():
        if not rows:
            continue
        if len({v[0] for v in rows}) != 5:
            raise ValueError(f"{name} requires examples in every episode fold")
        raw = sum((p-y)**2 for _, _, y, p in rows)
        oof = 0.
        for f in range(5):
            w = solve([v for v in rows if v[0] != f])
            oof += sum((predict(w, x)-y)**2 for fold, x, y, _ in rows if fold == f)
        print(f"{name} n={len(rows)} raw_brier={raw/len(rows):.6f} "
              f"oof_brier={oof/len(rows):.6f} refit={[round(v, 5) for v in solve(rows)]}")


# Keep the offline calibration path usable on the CPU-only host test machine.
if __name__ == "__main__" and sys.argv[1:2] == ["fit-tree"]:
    parser = argparse.ArgumentParser(description=fit_tree.__doc__)
    parser.add_argument("ledgers", nargs="+")
    fit_tree(parser.parse_args(sys.argv[2:]).ledgers)
    raise SystemExit(0)

import torch
from torch import nn
import torch.nn.functional as F

import train_p19e_res16_adapter as trace

V, H, N, C, E, FEATURES, M = 129280, 5120, 16, 16, 6, 8, 16


class B2(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(H, C, bias=False)
        self.emb = nn.Embedding(V, E)
        self.context = nn.Linear(C, E, bias=False)
        self.hidden = nn.Linear(C + FEATURES, M)
        self.out = nn.Linear(M, 1, bias=False)
        nn.init.zeros_(self.emb.weight)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, ids, feat):
        ctx = self.proj(x.float()).tanh()
        bilinear = (self.context(ctx).unsqueeze(-2) * self.emb(ids)).sum(-1)
        inp = torch.cat((ctx.unsqueeze(-2).expand(*ids.shape, C), feat), -1)
        return (bilinear + self.out(self.hidden(inp).relu()).squeeze(-1)).tanh()

    def export(self, path):
        parts = (self.proj.weight, self.emb.weight, self.context.weight,
                 self.hidden.weight, self.hidden.bias, self.out.weight)
        if any(not torch.isfinite(p).all() or p.abs().max() > 64 for p in parts):
            raise ValueError("invalid B2 weights")
        payload = b"".join(trace.tensor_to_bf16_bytes(p) for p in parts)
        header = struct.pack("<8s8IQ", b"DS41C16B", 1, V, H, N, C, E, FEATURES, M,
                             trace.fnv1a64_fast(payload))
        Path(path).write_bytes(header + payload)
        print(f"DS41C16B bytes={len(header)+len(payload)} path={path}")


def features(v, lse, depth, valid):
    lp = (v - lse[..., None]).clamp(-25, 0)
    p = lp.exp() * valid
    tail = (1-p.sum(-1)).clamp(1e-7, 1)
    entropy = (-(p*lp).sum(-1) - tail*tail.log()) * 0.2
    rank = torch.arange(N, device=v.device).expand_as(v)
    first, second = v[..., :1], v[..., 1:2]
    return torch.stack(((v-first).clamp_min(-20)*0.25, p, rank/15,
                        (v-torch.where(rank == 0, second, first)).clamp(-15, 15)*0.25,
                        entropy[..., None].expand_as(v), (depth[..., None]*0.25).expand_as(v),
                        (rank == 0).float(), (first-second).clamp_max(15).expand_as(v)*0.25), -1)


def collector_groups(tr, seed_base, prompts, device):
    """Optionally link repeated jobs from collect_trc2_diverse.py by Philox exclusion.

    Require each episode to have one possible seed, and a bijection to the
    collector jobs. Never guess a prompt ID from concurrent completion order.
    """
    count = tr["n_episodes"]
    if prompts < 5 or count % prompts:
        raise ValueError("expected a whole number of repetitions of at least five prompts")
    jobs = torch.arange(count, device=device)
    seeds = seed_base + jobs % prompts + (jobs // prompts)*10000
    ep = tr["ep_id"].to(device)
    position = tr["seq_pos"][:, None].long() + torch.arange(tr["k_max"])
    seen = tr["mask"] & (tr["target_toks"] >= 0) & (tr["target_y_logit"] > -1e20)
    steps, depth = seen.nonzero(as_tuple=True)
    row_ep = ep[steps.to(device)]
    pos = position[steps, depth].to(device)
    ids = torch.cat((tr["target_toks"][seen][:, None], tr["target_top_ids"][seen]), 1).to(device)
    vals = torch.cat((tr["target_y_logit"][seen][:, None], tr["target_top_logits"][seen]), 1).to(device)

    def inconsistent(row, seed):
        noise = trace.philox_gumbel_f32_torch(seed[..., None], pos[row][..., None], ids[row])
        score = vals[row] + noise
        return score.amax(-1) > score[..., 0] + 1e-5

    # Start with informative (low margin) rows, then verify every recorded winner.
    possible = torch.ones((count, count), dtype=torch.bool, device=device)
    margin = vals[:, 1] - vals[:, 2]
    for e in range(count):
        ix = (row_ep == e).nonzero().flatten()
        ix = ix[margin[ix].argsort()]
        for chunk in ix.split(64):
            candidates = possible[e].nonzero().flatten()
            if len(candidates) <= 1:
                break
            bad = inconsistent(chunk[:, None], seeds[candidates][None, :]).any(0)
            possible[e, candidates[bad]] = False
    if not ((possible.sum(0) == 1).all() and (possible.sum(1) == 1).all()):
        raise ValueError("collector seeds are inconsistent or ambiguous, cannot certify prompt groups")
    job = possible.long().argmax(1)
    for chunk in torch.arange(len(pos), device=device).split(8192):
        if inconsistent(chunk, seeds[job[row_ep[chunk]]]).any():
            raise ValueError("collector seed failed winner validation")
    return job[ep] % prompts


def prepare(tr, device):
    if (tr["vocab_size"], tr["hidden_size"], tr["world_size"]) != (V, H, 4):
        raise ValueError("expected TP4 DS41TRC2 with V=129280 H=5120")
    mask = tr["mask"][:, :K]
    steps, depth = mask.nonzero(as_tuple=True)

    def rows(name):
        return tr[name][steps, depth].to(device)

    if not (rows("temperature") == 1).all():
        raise ValueError("B2 requires T=1 traces")
    ids, v = rows("draft_top_ids").long(), rows("draft_top_logits")
    target, t = rows("target_top_ids"), rows("target_top_logits")
    dlse, tlse = rows("draft_lse"), rows("target_lse")
    if not ((ids >= 0) & (ids < V) & (target >= 0) & (target < V)).all():
        raise ValueError("invalid TRC2 candidate IDs")
    if not all(torch.isfinite(a).all() for a in (v, t, dlse, tlse)):
        raise ValueError("nonfinite TRC2 logits")
    # Keep only the recorded part of the production 12+2+1+1 packet.
    # Global Top-32 cannot tell us the identity of a lower ranked shard winner.
    shard = ids // (V//4)
    keep = torch.zeros_like(ids, dtype=torch.bool)
    for r, quota in enumerate((12, 2, 1, 1)):
        here = shard == r
        keep |= here & (here.cumsum(-1) <= quota)
    index = torch.where(keep, torch.arange(32, device=device), 32).topk(N, largest=False).values
    valid = index < 32
    ids = ids.gather(-1, index.clamp_max(31)).masked_fill(~valid, 0)
    v = v.gather(-1, index.clamp_max(31)).masked_fill(~valid, -1e9)
    feat = features(v, dlse, depth.to(device), valid)

    match = (ids[..., None] == target[:, None, :]) & valid[..., None]
    known = match.any(-1)
    label = t[:, None, :].masked_fill(~match, -1e9).amax(-1)
    # The separately recorded winner can supply one more target label.
    y_logit = rows("target_y_logit")[:, None]
    extra = (ids == rows("target_toks")[:, None]) & valid & ~known & (y_logit > -1e20)
    label = torch.where(extra, y_logit, label)
    known |= extra
    # Exact target probabilities on the observed IDs. All unknown mass competes
    # as target-only tail, never credited as an agreement.
    p = (label-tlse[:, None]).clamp_max(0).exp() * known
    logged = (ids == rows("draft_toks")[:, None]) & valid
    complete = known.all(-1)
    print(f"steps={len(mask)} episodes={tr['n_episodes']} rows={len(ids)} "
          f"full_shortlists={int(valid.all(-1).sum())} full_target16={int(complete.sum())} "
          f"mean_candidates={valid.float().sum(-1).mean().item():.3f} "
          f"K>=5={int((mask.sum(-1) == K).sum())}")
    # Padded positions point into the same step, never a different fold.
    lookup = torch.zeros_like(mask, dtype=torch.long)
    lookup[steps, depth] = torch.arange(len(steps))
    lookup = torch.where(mask, lookup, lookup[:, :1])
    return dict(x=rows("x_norm"), v=v, ids=ids, feat=feat, p=p, known=known,
                label=label, logged=logged, top1=target[:, 0], mask=mask.to(device),
                lookup=lookup.to(device), ep=tr["ep_id"].to(device))


def agreement(p, q):
    """Per-token joint probability of winning both shared exponential races."""
    denom = torch.maximum(p[..., None, :] * q[..., :, None],
                          q[..., None, :] * p[..., :, None]).sum(-1)
    denom = denom + (1-p.sum(-1, keepdim=True)).clamp_min(0)*q
    return p*q / denom.clamp_min(1e-30)


def stats(data, idx, model):
    # Batch by whole speculative steps to preserve ragged prefix dependence.
    r, mask = data["lookup"][idx], data["mask"][idx]
    ids, z, p = data["ids"][r], data["v"][r], data["p"][r]
    if model is not None:
        z = z + model(data["x"][r], ids, data["feat"][r])
    known = data["known"][r]
    # Conditional KL is exact on the intersection with observed labels. Report
    # complete Top-16 separately. Never invent logits for censored tokens.
    log_p = data["label"][r].log_softmax(-1)
    log_q = z.masked_fill(~known, -1e9).log_softmax(-1)
    kl = (log_p.exp() * (log_p-log_q)).sum(-1)
    usable = mask & known.any(-1)
    complete = mask & known.all(-1)
    wins = ids.gather(-1, z.argmax(-1, keepdim=True)).squeeze(-1) == data["top1"][r]
    joint = agreement(p, z.softmax(-1))
    # Count a matched token even on a changed draft. Only the logged token
    # has a recorded continuation. Stop there on every other matched token.
    stay = (joint*data["logged"][r]).sum(-1)*mask
    reach = F.pad(stay[:, :-1].cumprod(-1), (1, 0), value=1.)
    accepted = (reach*joint.sum(-1)*mask).sum(-1)
    full = mask.sum(-1) == K
    return torch.stack(((kl*usable).sum(), usable.sum(), (wins & mask).sum(), mask.sum(),
                        accepted.sum(), mask[:, 0].sum(), (accepted*full).sum(), full.sum(),
                        (kl*complete).sum(), complete.sum()))


def objective(s, weight):
    # Give fully observed shortlists and K=5 trajectories explicit weight
    # while retaining the more numerous partial rows and ragged steps.
    kl = s[0]/s[1].clamp_min(1)
    acc = s[4]/s[5]
    kl = torch.where(s[9] > 0, (kl + s[8]/s[9].clamp_min(1))*0.5, kl)
    acc = torch.where(s[7] > 0, (acc + s[6]/s[7].clamp_min(1))*0.5, acc)
    return kl - weight*acc


@torch.no_grad()
def evaluate(data, idx, model, batch):
    # Checkpoints are selected/evaluated at the exported precision.
    if model is not None:
        model = copy.deepcopy(model).bfloat16().float()
    return torch.stack([stats(data, chunk, model) for chunk in idx.split(batch)]).double().sum(0)


def fit(data, train, args, epochs, inner=None):
    model = B2().to(train.device)
    # Coupled L2 on weights (Adam adds wd * parameter to each gradient).
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd,
                           fused=train.device.type == "cuda")
    best, selected = float("inf"), 0
    for epoch in range(1, epochs+1):
        order = train[torch.randperm(len(train), device=train.device)]
        for idx in order.split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = objective(stats(data, idx, model), args.acc_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        if inner is None:
            continue
        score = objective(evaluate(data, inner, model, args.batch_size), args.acc_weight).item()
        if score < best:
            best, selected = score, epoch
        elif epoch-selected >= args.patience:
            break
    if inner is not None and not selected:
        raise ValueError("nonfinite inner validation objective")
    return model, selected


def metrics(s):
    v = s.tolist()
    keys = ("val_kl", "top1_acc", "E[acc]@K<=5", "E[acc]@K=5", "val_kl_full16")
    return {k: a/b if b else None for k, a, b in zip(keys, v[::2], v[1::2])}


def report(name, baseline, adapted):
    base, b2 = metrics(baseline), metrics(adapted)
    delta = {k: b2[k]-v if v is not None else None for k, v in base.items()}
    for label, values in (("baseline", base), ("B2", b2), ("delta", delta)):
        print(name, label, *(f"{k}={v:+.6f}" if v is not None else f"{k}=n/a" for k, v in values.items()))
    return dict(baseline=base, b2=b2, delta=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-trc2", required=True)
    parser.add_argument("--out-bin", required=True)
    parser.add_argument("--out-json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--wd", type=float, default=1e-5)
    parser.add_argument("--acc-weight", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--cv-folds", type=int, choices=[5], default=5)
    parser.add_argument("--collector-seed-base", type=int,
                        help="also group prompt repetitions by verified collect_trc2_diverse.py seeds")
    parser.add_argument("--collector-prompts", type=int, default=100)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.lr, args.wd, args.acc_weight) <= 0:
        parser.error("training hyperparameters must be positive")
    torch.manual_seed(args.seed)
    tr = trace.load_live_trc2_traces(args.live_trc2)
    data = prepare(tr, args.device)
    group = data["ep"]
    if args.collector_seed_base is not None:
        group = collector_groups(tr, args.collector_seed_base, args.collector_prompts, args.device)
    del tr
    groups = group.unique()
    if len(groups) < 5:
        parser.error("five-fold CV requires at least five independent episodes")
    groups = groups[torch.randperm(len(groups), device=groups.device)]
    print("T=1 shared Gumbel, zero-residual baseline, conditional KL, "
          "prefix-censored E[acc] on recorded steps.",
          "Grouping verified prompt repetitions." if args.collector_seed_base is not None
          else "Grouping episodes only. Repeated prompts may span folds.")
    base_all, b2_all, epochs, folds = [], [], [], []
    def index(mask):
        return mask.nonzero().flatten()

    for fold, outer in enumerate(groups.tensor_split(5)):
        held = torch.isin(group, outer)
        remaining = groups[~torch.isin(groups, outer)]
        inner = torch.isin(group, remaining[:max(1, len(remaining)//5)])
        _, selected = fit(data, index(~(held | inner)), args, args.epochs, index(inner))
        # Refit on all outer-training episodes. Outer labels have not been used.
        model, _ = fit(data, index(~held), args, selected)
        base_all.append(evaluate(data, index(held), None, args.batch_size))
        b2_all.append(evaluate(data, index(held), model, args.batch_size))
        epochs.append(selected)
        result = report(f"fold={fold+1} epochs={selected}", base_all[-1], b2_all[-1])
        folds.append(dict(result, episodes=data["ep"][held].unique().tolist(),
                          groups=outer.tolist(), epochs=selected))
    oof = report("OOF", sum(base_all), sum(b2_all))
    count = statistics.median(epochs)
    final, _ = fit(data, torch.arange(len(data["ep"]), device=args.device), args, count)
    final.export(args.out_bin)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(dict(folds=folds, oof=oof, epochs=count), indent=2,
                                                  allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
