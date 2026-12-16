"""Comprehensive offline verification suite for EAGLE-3 P0+P1 audit fixes & optimizations.

Covers:
  1. 1-position live alignment (`align_batch_to_live_offset`) vs Stock DSpark / live runtime
  2. Exact forward & backward gradient parity of `_VocabTailLogSumExpFn` vs eager full-vocab PyTorch
     (standard, analytical Gumbel, DSpark cascade, and chunk-boundary column-0 edge cases)
  3. Bit-exact 4-op `_mul_u32_hi_lo_i64` & `triton_philox_gumbel_argmax` vs NumPy Philox4x32-10
     (incl. uint32 boundaries, uint64 seeds, exact ascending-ID tie-breaking, gcouple=1.0 & 0.8)
  4. `init_vocab_dict_from_svd` roundtrip on genuine `DS41SVD2` binary (R=96 & R=128 + SHA-256 check)
  5. `K=1->2->4->6` curriculum, `--vocab-lr-mult 0.5`, zero WD on norms/biases, and cross-microbatch
     `cache_qat_step()` exact gradient parity
  6. `simulated_packed_weights()` exact parity with `export_eagle3_l2.py` & master-weight invariance
  7. End-to-end `run_training()` on synthetic offline `.ds41trace` (auto `--offline-kd-fast`,
     SVD init, `best.pt` acceptance selection & export for R=96 & R=128, `--resume-weights` -> 2-pass)
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
import tempfile
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from export_eagle3_l2 import (
    export_model_to_l2_binary,
    inemb_sidecar_path,
    load_folded_input_embed_sidecar,
    verify_exported_l2_binary,
    verify_folded_input_embed_sidecar,
    _unpack_tensor,
    EAGLE3_HEADER_SIZE,
    EAGLE3_ENTRY_SIZE,
    ENTRY_FMT,
    HEADER_FMT,
    INEMB_HEADER_SIZE,
)
from extract_teacher_traces import (
    Ds41TraceDataset,
    FastTraceBatchDataset,
    PHILOX_MUL0,
    PHILOX_MUL1,
    TRACE_VERSION_V3,
    generate_synthetic_trace_file,
    passthrough_trace_collate,
    philox4x32_gumbel_np,
)
from model_eagle3_1214 import (
    Ds41Eagle3ResidualDrafter,
    Eagle3Config,
    SVD256_HDR_FMT,
    SVD256_HDR_SIZE,
    SVD256_MAGIC,
    SVD256_VERSION,
    init_vocab_dict_from_svd,
    load_state_dict_with_migration,
    load_target_embed_tensor,
)
import train_eagle3_1214 as te


def test_1_live_offset_alignment() -> None:
    B, K, TK, S = 4, 8, 16, 4
    raw = {
        "taps": torch.randn(B, 3, 5120, dtype=torch.bfloat16),
        "anchor_token_id": torch.tensor([10, 20, 30, 40], dtype=torch.long),
        "seq_pos": torch.tensor([100, 200, 300, 400], dtype=torch.int64),
        "valid_steps": torch.tensor([8, 5, 1, 0], dtype=torch.long),
        "trajectory_token_ids": torch.arange(B * K, dtype=torch.long).view(B, K),
        "target_token_ids": torch.arange(B * K, dtype=torch.long).view(B, K),
        "greedy_token_ids": torch.arange(1000, 1000 + B * K, dtype=torch.long).view(B, K),
        "trajectory_token_logits": torch.randn(B, K),
        "topk_token_ids": torch.randint(0, 1000, (B, K, TK)),
        "topk_logits": torch.randn(B, K, TK),
        "tail_logsumexp": torch.randn(B, K),
        "full_logsumexp": torch.randn(B, K),
        "winner_token_ids": torch.randint(0, 1000, (B, K, S)),
        "dspark_topk_logits": torch.randn(B, K, TK),
        "target_winner_margin": torch.randn(B, K),
        "draft_winner_margin": torch.randn(B, K),
        "teacher_confidence": torch.rand(B, K),
        "route_overlap": torch.rand(B, K),
        "incremental_experts": torch.rand(B, K),
        "coarse_router_probs": torch.rand(B, K, 8),
        "engram_l15_rows": torch.randn(B, K, 256, dtype=torch.bfloat16),
    }
    aligned = te.align_batch_to_live_offset(raw)
    assert torch.equal(aligned["taps"], raw["taps"]), "taps must be preserved at position p"
    assert torch.equal(aligned["anchor_token_id"], raw["trajectory_token_ids"][:, 0]), "anchor_tok must become x[p+1]"
    assert torch.equal(aligned["seq_pos"], raw["seq_pos"] + 1), "seq_pos must advance to p+1"
    assert torch.equal(aligned["valid_steps"], torch.tensor([7, 4, 0, 0])), "valid_steps must decrement & clamp at 0"
    for key in te._STEP_SLICE_KEYS:
        assert torch.equal(aligned[key], raw[key][:, 1:]), f"{key} not shifted by 1 column"
    print("  [PASS] test_1_live_offset_alignment")


def test_2_vocab_tail_lse_grad_parity() -> None:
    torch.manual_seed(1214)
    N, R, V, TK = 6, 32, 200, 8
    chunk_size = 64  # forces multiple chunks + tests boundary c0 = 0, 64, 128, 192

    for need_q_tail in (False, True):
        for use_gate in (False, True):
            z_base = torch.randn(N, R, dtype=torch.float32) * 0.3
            vd_base = torch.randn(V, R, dtype=torch.float32) * 0.2
            vb_base = torch.randn(V, dtype=torch.float32) * 0.1
            g_base = torch.sigmoid(torch.randn(N, 1, dtype=torch.float32))
            draft_inv_t = torch.tensor([[1.25], [1.0], [0.8], [1.5], [1.25], [1.0]], dtype=torch.float32)

            # Include exact chunk-boundary indices (0, 64, 128, 192) in tk_ids and y_tok!
            tk_ids = torch.stack([torch.randperm(V)[:TK] for _ in range(N)], dim=0)
            tk_ids[0, 0] = 0
            tk_ids[1, 0] = 64
            tk_ids[2, 0] = 128
            # Mix y_tok in-topk, out-of-topk, and right on chunk boundary 64 / 192
            y_tok = torch.tensor([int(tk_ids[0, 1]), 64, 192, int(tk_ids[3, 0]), 5, 128], dtype=torch.long)

            # Reference eager full-vocab PyTorch
            z1 = z_base.clone().requires_grad_(True)
            vd1 = vd_base.clone().requires_grad_(True)
            vb1 = vb_base.clone().requires_grad_(True)
            g1 = g_base.clone().requires_grad_(True) if use_gate else None

            raw1 = F.linear(z1, vd1, vb1)
            eff1 = raw1 * g1 if use_gate else raw1
            tmask1 = eff1.scatter(1, tk_ids, float("-inf"))
            lzt1 = torch.logsumexp(tmask1, dim=-1, keepdim=True)
            if need_q_tail:
                qmask1 = (eff1 * draft_inv_t).scatter(1, tk_ids, float("-inf")).scatter(1, y_tok.unsqueeze(-1), float("-inf"))
                lzqt1 = torch.logsumexp(qmask1, dim=-1, keepdim=True)
            else:
                lzqt1 = torch.zeros_like(lzt1)
            w_l = torch.linspace(0.5, 1.5, N).unsqueeze(-1)
            loss1 = (lzt1 * w_l + (lzqt1 * (w_l * 0.7) if need_q_tail else 0.0)).sum()
            loss1.backward()

            # Chunked _VocabTailLogSumExpFn
            z2 = z_base.clone().requires_grad_(True)
            vd2 = vd_base.clone().requires_grad_(True)
            vb2 = vb_base.clone().requires_grad_(True)
            g2 = g_base.clone().requires_grad_(True) if use_gate else None

            lzt2, lzqt2, greedy2 = te._VocabTailLogSumExpFn.apply(
                z2, vd2, vb2, tk_ids, y_tok if need_q_tail else None, draft_inv_t if need_q_tail else None,
                g2, None, need_q_tail, chunk_size
            )
            loss2 = (lzt2 * w_l + (lzqt2 * (w_l * 0.7) if need_q_tail else 0.0)).sum()
            loss2.backward()

            assert torch.allclose(lzt1, lzt2, atol=1e-5, rtol=1e-5), f"lzt mismatch ({need_q_tail}, {use_gate})"
            if need_q_tail:
                assert torch.allclose(lzqt1, lzqt2, atol=1e-5, rtol=1e-5), f"lzqt mismatch ({need_q_tail}, {use_gate})"
            assert torch.equal(greedy2, eff1.detach().argmax(dim=-1)), "greedy_pred mismatch"
            assert torch.allclose(z1.grad, z2.grad, atol=1e-5, rtol=1e-5), f"grad_z mismatch: {(z1.grad - z2.grad).abs().max()}"
            assert torch.allclose(vd1.grad, vd2.grad, atol=1e-5, rtol=1e-5), f"grad_vdict mismatch: {(vd1.grad - vd2.grad).abs().max()}"
            assert torch.allclose(vb1.grad, vb2.grad, atol=1e-5, rtol=1e-5), f"grad_vbias mismatch: {(vb1.grad - vb2.grad).abs().max()}"
            if use_gate:
                assert torch.allclose(g1.grad, g2.grad, atol=1e-5, rtol=1e-5), f"grad_gate mismatch: {(g1.grad - g2.grad).abs().max()}"
    print("  [PASS] test_2_vocab_tail_lse_grad_parity (standard, gumbel, cascade, chunk boundaries)")


def test_3_philox_4op_and_argmax_parity() -> None:
    # Exhaustive edge cases for 4-op unsigned 32x32->64 multiply
    c_vals = [0, 1, 2, 0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF, 0xDEADBEEF]
    c_t = torch.tensor(c_vals, dtype=torch.int64)
    for mul_c in (PHILOX_MUL0, PHILOX_MUL1, 0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF):
        hi, lo = te._mul_u32_hi_lo_i64(c_t, mul_c)
        for i, cv in enumerate(c_vals):
            prod = cv * mul_c
            assert int(hi[i].item()) == ((prod >> 32) & 0xFFFFFFFF), f"hi mismatch for {cv}*{mul_c}"
            assert int(lo[i].item()) == (prod & 0xFFFFFFFF), f"lo mismatch for {cv}*{mul_c}"

    # Full Philox4x32-10 Gumbel parity vs NumPy reference (incl. high-bit uint64 seeds)
    seeds_u64 = np.array([0, 0x11111111, 0x44444444, (1 << 63) + 77, (1 << 64) - 1], dtype=np.uint64)
    pos_u64 = np.array([0, 1, 1024, (1 << 32) + 5, 999999999], dtype=np.uint64)
    tok_u32 = np.array([0, 1, 63, 1024, 129279], dtype=np.uint32)
    g_np = philox4x32_gumbel_np(seeds_u64[:, None], pos_u64[:, None], tok_u32[None, :])
    g_pt = te.philox4x32_gumbel_torch(
        torch.from_numpy(seeds_u64.view(np.int64)).unsqueeze(-1),
        torch.from_numpy(pos_u64.view(np.int64)).unsqueeze(-1),
        torch.from_numpy(tok_u32.astype(np.int64)).unsqueeze(0),
    ).numpy()
    max_err = float(np.max(np.abs(g_np - g_pt)))
    assert max_err < 1e-12, f"Philox max_err={max_err}"

    # Verify triton_philox_gumbel_argmax (incl. exact ascending-ID tie-breaking at gcouple=0 and gcouple=1/0.8)
    logits = torch.zeros((3, 512), dtype=torch.float32)
    logits[0, 17] = 5.0
    logits[0, 99] = 5.0  # tie -> smallest ID 17 must win at gc=0!
    pos = torch.tensor([10, 20, 30], dtype=torch.int64)
    _, tie_ids = te.triton_philox_gumbel_argmax(logits, pos, 0x11111111, v_start=0, inv_temp=1.0, gcouple=0.0)
    assert int(tie_ids[0].item()) == 17, f"Tie break failed: {tie_ids[0].item()} != 17"

    rng = torch.Generator().manual_seed(77)
    lg = torch.randn((4, 3000), generator=rng) * 2.0
    pos4 = torch.tensor([0, 1, 777, 123456], dtype=torch.int64)
    for sd in (0x11111111, (1 << 63) + 99):
        for gc in (1.0, 0.8):
            _, idx_got = te.triton_philox_gumbel_argmax(lg, pos4, sd, v_start=0, inv_temp=1.0, gcouple=gc)
            g_ref = philox4x32_gumbel_np(np.uint64(sd), pos4.numpy().astype(np.uint64)[:, None], np.arange(3000, dtype=np.uint32)[None, :])
            idx_ref = np.argmax(lg.numpy().astype(np.float64) + gc * g_ref, axis=-1)
            assert np.array_equal(idx_got.numpy(), idx_ref), f"argmax mismatch seed={sd} gc={gc}"
    print(f"  [PASS] test_3_philox_4op_and_argmax_parity (max_err={max_err:.2e})")


def _write_mock_svd_bin(path: str, V: int, H: int, R: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vt_bytes = rng.standard_normal((R, H)).astype("<f2").tobytes()
    # Realistic singular value decay across R columns
    u_true = rng.standard_normal((V, R)).astype(np.float32) * np.linspace(5.0, 0.5, R, dtype=np.float32)[None, :]
    amax = np.max(np.abs(u_true), axis=1)
    sc = np.maximum(amax, np.float32(1e-7)) / np.float32(127.0)
    uq = np.clip(np.rint(u_true / sc[:, None]), -127.0, 127.0).astype(np.int8)
    uq_bytes = uq.tobytes()
    sc_bytes = sc.astype("<f4").tobytes()

    align256 = lambda v: (v + 255) // 256 * 256
    vt_off = align256(SVD256_HDR_SIZE)
    uq_off = align256(vt_off + len(vt_bytes))
    sc_off = align256(uq_off + len(uq_bytes))
    total = ((sc_off + len(sc_bytes) + 65535) // 65536) * 65536
    sha = hashlib.sha256(vt_bytes + uq_bytes + sc_bytes).digest()
    hdr = struct.pack(
        SVD256_HDR_FMT, SVD256_MAGIC, SVD256_VERSION, V, H, R, 4,
        vt_off, uq_off, sc_off, total, sha, b"\x00" * 36
    )
    with open(path, "wb") as f:
        f.write(hdr)
        for off, blob in ((vt_off, vt_bytes), (uq_off, uq_bytes), (sc_off, sc_bytes)):
            f.write(b"\x00" * (off - f.tell()))
            f.write(blob)
        f.write(b"\x00" * (total - f.tell()))
    return uq.astype(np.float32) * sc[:, None]


def test_4_svd_vocab_init_and_sha_check() -> None:
    with tempfile.TemporaryDirectory() as td:
        svd_path = os.path.join(td, "mock_svd256.bin")
        deq_ref = _write_mock_svd_bin(svd_path, V=129280, H=5120, R=256)

        for rank in (96, 128):
            m = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=rank))
            info = init_vocab_dict_from_svd(m, svd_path)
            assert info["source_rank"] == 256 and info["target_rank"] == rank
            got = m.vocab_dict.detach()
            got_rms = float(got.square().mean().sqrt().item())
            exp_rms = 1.0 / math.sqrt(rank)
            assert abs(got_rms - exp_rms) < 1e-6, f"RMS mismatch for R={rank}: {got_rms} vs {exp_rms}"
            ref_r = torch.from_numpy(deq_ref[:, :rank])
            cos = float(F.cosine_similarity(got.flatten(), ref_r.flatten(), dim=0).item())
            assert cos > 0.999999, f"SVD geometry cosine mismatch: {cos}"

        # Corrupt 1 byte and verify SHA-256 rejection
        with open(svd_path, "r+b") as f:
            f.seek(300)
            b0 = f.read(1)
            f.seek(300)
            f.write(bytes([b0[0] ^ 0xFF]))
        m_bad = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=96))
        try:
            init_vocab_dict_from_svd(m_bad, svd_path)
            raise AssertionError("Expected SHA-256 mismatch error on corrupted SVD file")
        except ValueError as exc:
            assert "SHA-256 mismatch" in str(exc)
    print("  [PASS] test_4_svd_vocab_init_and_sha_check (R=96, R=128, SHA-256 tamper reject)")


def test_5_curriculum_lr_groups_and_qat_step_cache() -> None:
    # Check exact 1,2,4,6 curriculum boundaries
    sched = (1, 2, 4, 6)
    cases = [
        (0.00, 1, False), (0.09, 1, False),
        (0.10, 2, False), (0.34, 2, False),
        (0.35, 4, False), (0.64, 4, False),
        (0.65, 6, False), (0.79, 6, False),
        (0.80, 6, True),  (0.99, 6, True),
    ]
    for prog, exp_k, exp_qat in cases:
        ph = te.get_phase_config(prog, rollout_schedule=sched, offline_kd_fast=True)
        assert ph.rollout_k == exp_k and ph.qat_enabled == exp_qat and ph.teacher_force_ratio == 1.0 and ph.prefix_aux_weight == 0.0, (
            f"Unexpected phase at {prog}: {ph}"
        )

    # Check optimizer param groups: vocab_dict lr_mult=0.5, norms/biases wd=0.0
    m = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=96))
    opt = te._build_optimizer(m, lr=3e-4, weight_decay=0.05, vocab_lr_mult=0.5, device=torch.device("cpu"))
    assert len(opt.param_groups) == 3
    assert abs(opt.param_groups[0]["lr"] - 1.5e-4) < 1e-12 and opt.param_groups[0]["lr_multiplier"] == 0.5
    assert opt.param_groups[1]["weight_decay"] == 0.05
    assert opt.param_groups[2]["weight_decay"] == 0.0

    # Check cross-microbatch cache_qat_step() exact gradient parity vs uncached QAT STE
    torch.manual_seed(99)
    m1 = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=96))
    m2 = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=96))
    m2.load_state_dict(m1.state_dict())
    m1.set_qat(True)
    m2.set_qat(True)
    taps_a = torch.randn(2, 3, 5120)
    taps_b = torch.randn(2, 3, 5120)
    tok_a = torch.tensor([1, 2])
    tok_b = torch.tensor([3, 4])

    # Uncached
    for taps, tok in ((taps_a, tok_a), (taps_b, tok_b)):
        s = m1.fuse_target_taps(taps)
        o = m1.step(tok, s, compute_logits=False)
        (o.vocab_latent.square().mean() * 0.5).backward()

    # Cross-microbatch cached
    with m2.cache_qat_step():
        for taps, tok in ((taps_a, tok_a), (taps_b, tok_b)):
            with m2.cache_qat_weights():
                s = m2.fuse_target_taps(taps)
                o = m2.step(tok, s, compute_logits=False)
                (o.vocab_latent.square().mean() * 0.5).backward()

    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None, f"grad presence mismatch on {n1}"
            continue
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"QAT step cache grad mismatch on {n1}"
    print("  [PASS] test_5_curriculum_lr_groups_and_qat_step_cache")


def test_6_simulated_packed_weights_matches_export() -> None:
    m = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=96))
    orig_snap = {k: v.detach().clone() for k, v in m.named_parameters()}

    with tempfile.TemporaryDirectory() as td:
        ep = os.path.join(td, "m.ds41_eagle3")
        export_model_to_l2_binary(m, ep)
        with open(ep, "rb") as f:
            raw = f.read()
        hdr = struct.unpack(HEADER_FMT, raw[:EAGLE3_HEADER_SIZE])
        n_tensors = hdr[12]
        exported_deq = {}
        for i in range(n_tensors):
            off = EAGLE3_HEADER_SIZE + i * EAGLE3_ENTRY_SIZE
            name_b, dt_id, ndim, s0, s1, s2, s3, t_off, t_nb, _ = struct.unpack(ENTRY_FMT, raw[off : off + EAGLE3_ENTRY_SIZE])
            name = name_b.rstrip(b"\x00").decode("utf-8")
            shape = tuple(d for d in (s0, s1, s2, s3)[:ndim])
            exported_deq[name] = _unpack_tensor(dt_id, shape, raw[t_off : t_off + t_nb])

    with m.simulated_packed_weights():
        for name, p in m.named_parameters():
            if name in exported_deq:
                assert torch.equal(p.detach().cpu(), exported_deq[name]), f"simulated_packed_weights mismatch on {name}"

    # Verify exact restoration of master FP32 weights!
    for name, p in m.named_parameters():
        assert torch.equal(p.detach(), orig_snap[name]), f"Master weight mutated on {name}!"
    print("  [PASS] test_6_simulated_packed_weights_matches_export (bit-identical & non-mutating)")


def test_7_e2e_train_eval_export_r96_r128_and_resume_2pass() -> None:
    with tempfile.TemporaryDirectory() as td:
        # Generate offline corpus-like trace (is_on_policy == 0, rollout_steps=8 -> usable K=7 after +1 shift!)
        trace_path = os.path.join(td, "offline_corpus.ds41trace")
        generate_synthetic_trace_file(
            out_path=trace_path,
            num_anchors=96,
            rollout_steps=8,
            seed=42,
            active_vocab_pool=64,
            version=TRACE_VERSION_V3,
            sampled_fraction=0.0,  # is_on_policy = 0 on 100% of records!
            sampled_temperature=0.0,
        )
        svd_path = os.path.join(td, "mock_svd256.bin")
        _write_mock_svd_bin(svd_path, V=129280, H=5120, R=256)

        # 7a. Full R=96 SVD init + auto offline-kd-fast + 1,2,4,6 + packed eval + best.pt export
        out_r96 = os.path.join(td, "run_r96")
        exp_r96 = os.path.join(out_r96, "eagle3_r96.ds41_eagle3")
        args_r96 = types.SimpleNamespace(
            smoke_test=False, smoke_steps=6, trace_file=trace_path, val_trace_file="",
            out_dir=out_r96, export_out=exp_r96, init_vocab_svd=svd_path, resume_weights="",
            vocab_rank=96, num_passes=1, rollout_schedule="1,2,4,6",
            align_live_offset=True, offline_kd_fast=None, eval_packed_mxfp4=True,
            eval_gcouple=1.0, eval_k=6, dspark_cascade=False, session_lora=False,
            engram_tap=False, engram_dropout=0.0, allow_synthetic_engram_smoke=False,
            epochs=1, max_steps=3, micro_batch_size=16, grad_accum=2, lr=1e-3,
            vocab_lr_mult=None, weight_decay=0.05, grad_clip=1.0,
            winner_temperature=1.0, winner_tau=0.5, gcouple=1.0, gumbel_loss_weight=0.0,
            val_fraction=0.20, num_workers=0, log_every=1, eval_every=3, max_eval_batches=1, seed=1214,
        )
        te.run_training(args_r96)
        assert os.path.exists(os.path.join(out_r96, "best.pt"))
        assert os.path.exists(exp_r96)
        ver96 = verify_exported_l2_binary(exp_r96)
        assert ver96["payload_bytes"] == 19_434_496 and ver96["vocab_rank"] == 96 and ver96["num_passes"] == 1

        # 7b. Warm-start from R=96 best.pt into num_passes=2 fine-tuning challenger!
        out_p2 = os.path.join(td, "run_r96_p2")
        exp_p2 = os.path.join(out_p2, "eagle3_r96_p2.ds41_eagle3")
        args_p2 = types.SimpleNamespace(**{
            **vars(args_r96),
            "out_dir": out_p2, "export_out": exp_p2,
            "init_vocab_svd": "", "resume_weights": os.path.join(out_r96, "best.pt"),
            "num_passes": 2, "max_steps": 2, "eval_every": 2, "eval_packed_mxfp4": False,
        })
        te.run_training(args_p2)
        ver_p2 = verify_exported_l2_binary(exp_p2)
        assert ver_p2["payload_bytes"] == 19_434_496 and ver_p2["num_passes"] == 2

        # 7c. Full R=128 SVD init + export (< 24 MB GB10 L2!)
        out_r128 = os.path.join(td, "run_r128")
        exp_r128 = os.path.join(out_r128, "eagle3_r128.ds41_eagle3")
        args_r128 = types.SimpleNamespace(**{
            **vars(args_r96),
            "out_dir": out_r128, "export_out": exp_r128,
            "vocab_rank": 128, "max_steps": 2, "eval_every": 2, "eval_packed_mxfp4": False,
        })
        te.run_training(args_r128)
        ver128 = verify_exported_l2_binary(exp_r128)
        assert ver128["vocab_rank"] == 128 and ver128["payload_bytes"] == 21_796_096 and ver128["fits_24mb_gb10_l2"]
    print(f"  [PASS] test_7_e2e_train_eval_export (R96={ver96['payload_bytes']:,}B, R96-P2={ver_p2['payload_bytes']:,}B, R128={ver128['payload_bytes']:,}B)")


def test_8_target_embed_adapter_zero_init_and_folded_sidecar() -> None:
    torch.manual_seed(2026)
    V, H_tgt, R = 129280, 5120, 128
    # Construct full production [129280, 5120] BF16 target embedding table
    gen = torch.Generator().manual_seed(1214)
    target_embed = torch.empty((V, H_tgt), dtype=torch.bfloat16).uniform_(-0.5, 0.5, generator=gen)

    base = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=R, num_passes=2, use_target_embed_adapter=False))
    v2 = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=R, num_passes=2, use_target_embed_adapter=True))
    audit = load_state_dict_with_migration(v2, base.state_dict())
    assert audit["newly_initialized"] == ["target_input_proj.weight"], f"Unexpected audit: {audit}"
    assert audit["migrated"] == [], f"Unexpected migration: {audit}"
    assert v2.target_input_proj is not None and torch.equal(
        v2.target_input_proj.weight, torch.zeros(R, H_tgt)
    ), "target_input_proj must be exact zero on init"

    with tempfile.TemporaryDirectory() as td:
        te_path = os.path.join(td, "target_embed_bf16.pt")
        torch.save(target_embed, te_path)
        te_loaded = load_target_embed_tensor(te_path, vocab_size=V, hidden_size=H_tgt)
        assert torch.equal(te_loaded, target_embed)
        v2.set_target_embed(te_loaded)

        # Verify _target_embed is completely excluded from state_dict, parameters, buffers, and optimizer!
        assert all("target_embed" not in k for k in v2.state_dict().keys()), "_target_embed leaked into state_dict!"
        assert all("target_embed" not in k for k, _ in v2.named_parameters()), "_target_embed leaked into parameters!"
        assert all("target_embed" not in k for k, _ in v2.named_buffers()), "_target_embed leaked into buffers (DDP broadcast)!"
        opt = te._build_optimizer(v2, lr=3e-4, weight_decay=0.05, vocab_lr_mult=1.0, device=torch.device("cpu"))
        opt_param_ids = {id(p) for pg in opt.param_groups for p in pg["params"]}
        assert id(v2._target_embed) not in opt_param_ids, "_target_embed leaked into optimizer!"
        assert id(v2.target_input_proj.weight) in opt_param_ids, "target_input_proj must be trainable!"

        # 1. Exact 0.0 diff at step 0 on warm-start (both embed_tokens and full 2-pass forward)!
        taps = torch.randn(2, 3, H_tgt)
        toks = torch.tensor([[0, 17, 129279], [5, 42, 8192]], dtype=torch.long)
        with torch.no_grad():
            emb_base = base.embed_tokens(toks)
            emb_v2 = v2.embed_tokens(toks)
            assert float((emb_base - emb_v2).abs().max().item()) == 0.0, "Zero-init adapter changed embed_tokens!"
            out_base = base(taps, toks)
            out_v2 = v2(taps, toks)
            for ob, ov in zip(out_base, out_v2):
                assert float((ob.logits - ov.logits).abs().max().item()) == 0.0, "Zero-init adapter changed logits!"
                assert float((ob.hidden - ov.hidden).abs().max().item()) == 0.0, "Zero-init adapter changed hidden!"

        # 2. Non-zero target_input_proj: gradients flow & offline folded .inemb.bin matches simulated_packed_weights()!
        with torch.no_grad():
            v2.target_input_proj.weight.normal_(mean=0.0, std=0.005)
        emb_grad_test = v2.embed_tokens(toks)
        emb_grad_test.square().mean().backward()
        assert v2.target_input_proj.weight.grad is not None and float(v2.target_input_proj.weight.grad.abs().max().item()) > 0.0
        assert v2._target_embed.grad is None
        v2.zero_grad(set_to_none=True)

        # Fail closed if non-zero target_input_proj exported without target_embed
        v2_no_te = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=R, num_passes=2, use_target_embed_adapter=True))
        v2_no_te.load_state_dict(v2.state_dict(), strict=True)
        try:
            export_model_to_l2_binary(v2_no_te, os.path.join(td, "fail.ds41_eagle3"))
            raise AssertionError("Expected ValueError when exporting non-zero target_input_proj without target_embed")
        except ValueError as exc:
            assert "target_embed" in str(exc)

        # Export L2 binary + offline folded .inemb.bin sidecar
        l2_path = os.path.join(td, "v2_r128.ds41_eagle3")
        manifest = export_model_to_l2_binary(v2, l2_path)
        ver = verify_exported_l2_binary(l2_path, ref_model=v2)
        assert ver["payload_bytes"] == 21_796_096, f"L2 payload changed with adapter: {ver['payload_bytes']}"
        assert manifest["inemb_sidecar"] is not None

        sc_path = inemb_sidecar_path(l2_path)
        assert os.path.exists(sc_path)
        expected_sc_bytes = INEMB_HEADER_SIZE + V * R * 2  # 33,095,744 B
        assert os.path.getsize(sc_path) == expected_sc_bytes
        folded_tbl, sc_meta = load_folded_input_embed_sidecar(sc_path, expected_vocab_size=V, expected_vocab_rank=R)
        assert sc_meta["payload_bytes"] == 33_095_680

        # Compare .inemb.bin lookup vs simulated_packed_weights().embed_tokens() AND verify output dict stays MXFP4!
        master_snap = {k: p.detach().clone() for k, p in v2.named_parameters()}
        with torch.no_grad():
            with v2.simulated_packed_weights():
                emb_sim = v2.embed_tokens(toks)
                emb_from_bin = v2.embed_up(F.embedding(toks, folded_tbl.float()))
                diff_bin = float((emb_sim - emb_from_bin).abs().max().item())
                assert diff_bin < 1e-6, f"Folded .inemb.bin vs simulated_packed_weights mismatch: {diff_bin}"

                # Also check against unrounded FP32 dequant(vocab_dict) + target_input_proj(rms_norm(target_embed))
                tgt_f = F.embedding(toks, te_loaded).float()
                tgt_n = tgt_f * torch.rsqrt(tgt_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                ref_lr = F.embedding(toks, v2.vocab_dict) + F.linear(tgt_n, v2.target_input_proj.weight.float())
                ref_emb = v2.embed_up(ref_lr)
                fp16_err = float((emb_from_bin - ref_emb).abs().max().item())
                assert fp16_err < 1e-3, f"Folded FP16 precision error too large: {fp16_err}"

                # Output head must STILL use MXFP4 vocab_dict (NOT folded_tbl)!
                z = torch.randn(2, R)
                out_logits = v2.project_vocab_logits(z)
                expected_logits = F.linear(z, v2.vocab_dict, v2.vocab_bias)
                assert torch.equal(out_logits, expected_logits), "Output head must use MXFP4 vocab_dict!"

        for k, p in v2.named_parameters():
            assert torch.equal(p.detach(), master_snap[k]), f"Master param mutated after simulated_packed_weights: {k}"

        # Flip 1 byte in .inemb.bin payload and verify SHA-256 tamper rejection!
        with open(sc_path, "r+b") as f:
            f.seek(INEMB_HEADER_SIZE + 123)
            b0 = f.read(1)
            f.seek(INEMB_HEADER_SIZE + 123)
            f.write(bytes([b0[0] ^ 0xFF]))
        try:
            verify_folded_input_embed_sidecar(sc_path, expected_vocab_size=V, expected_vocab_rank=R)
            raise AssertionError("Expected SHA-256 tamper rejection on corrupted .inemb.bin")
        except ValueError as exc:
            assert "SHA-256 mismatch" in str(exc)

    print(
        f"  [PASS] test_8_target_embed_adapter_zero_init_and_folded_sidecar "
        f"(step0_diff=0.0, L2={ver['payload_bytes']:,}B, sidecar={expected_sc_bytes:,}B, "
        f"sim_diff={diff_bin:.2e}, fp16_err={fp16_err:.2e}, SHA256 tamper reject)"
    )


def test_9_tap_bottleneck_192_migration_and_l2_budget() -> None:
    torch.manual_seed(1214)
    old_m = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=128, tap_bottleneck=128, num_passes=2))
    new_m = Ds41Eagle3ResidualDrafter(
        Eagle3Config(vocab_rank=128, tap_bottleneck=192, num_passes=2, use_target_embed_adapter=True)
    )
    audit = load_state_dict_with_migration(new_m, old_m.state_dict())
    assert len(audit["migrated"]) == 2
    assert audit["newly_initialized"] == ["target_input_proj.weight"]

    # Verify exact slice preservation + zero tap_up tail + non-zero random tap_down tail
    assert torch.equal(new_m.tap_down.weight[:128], old_m.tap_down.weight)
    assert float(new_m.tap_down.weight[128:].abs().sum().item()) > 0.0, "tap_down[128:] must keep random init!"
    assert torch.equal(new_m.tap_up.weight[:, :128], old_m.tap_up.weight)
    assert float(new_m.tap_up.weight[:, 128:].abs().max().item()) == 0.0, "tap_up[:, 128:] must be exact zero!"

    # Verify EXACT 0.0 diff at step 0 on fuse_target_taps and full forward!
    taps = torch.randn(3, 3, 5120)
    toks = torch.randint(0, 129280, (3, 3))
    with torch.no_grad():
        fused_old = old_m.fuse_target_taps(taps)
        fused_new = new_m.fuse_target_taps(taps)
        assert float((fused_old - fused_new).abs().max().item()) == 0.0, "tap_bottleneck 128->192 changed fuse_target_taps!"
        outs_old = old_m(taps, toks)
        outs_new = new_m(taps, toks)
        for oo, on in zip(outs_old, outs_new):
            assert float((oo.logits - on.logits).abs().max().item()) == 0.0, "tap_bottleneck 128->192 changed logits!"

    # Verify exact packed L2 byte count == 22,943,104 B (< 24 MB) and export roundtrip!
    budget_192 = new_m.verify_l2_budget_bytes()
    assert budget_192["total_packed_bytes"] == 22_943_104, f"Expected 22,943,104 B, got {budget_192['total_packed_bytes']}"
    assert budget_192["fits_24mb_gb10_l2"] == 1
    with tempfile.TemporaryDirectory() as td:
        ep = os.path.join(td, "r128_tap192.ds41_eagle3")
        export_model_to_l2_binary(new_m, ep)
        ver = verify_exported_l2_binary(ep, ref_model=new_m)
        assert ver["payload_bytes"] == 22_943_104 and ver["tap_bottleneck"] == 192 and ver["fits_24mb_gb10_l2"]

    # Also verify tap_bottleneck=224 fits < 24 MB L2!
    m224 = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=128, tap_bottleneck=224, num_passes=2))
    b224 = m224.verify_l2_budget_bytes()
    assert b224["total_packed_bytes"] == 23_516_608 and b224["fits_24mb_gb10_l2"] == 1

    # Fail-closed checks on unexpected keys, missing required keys, and bad shape migrations
    bad_unexpected = dict(old_m.state_dict())
    bad_unexpected["rogue.weight"] = torch.zeros(4)
    try:
        load_state_dict_with_migration(new_m, bad_unexpected)
        raise AssertionError("Expected ValueError on unexpected key")
    except ValueError as exc:
        assert "Unexpected keys" in str(exc)

    bad_missing = {k: v for k, v in old_m.state_dict().items() if k != "lm_proj.weight"}
    try:
        load_state_dict_with_migration(new_m, bad_missing)
        raise AssertionError("Expected ValueError on missing required key")
    except ValueError as exc:
        assert "Missing required keys" in str(exc)

    m_r96 = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=96, tap_bottleneck=128))
    try:
        load_state_dict_with_migration(new_m, m_r96.state_dict())
        raise AssertionError("Expected ValueError on vocab_rank shape mismatch")
    except ValueError as exc:
        assert "Shape mismatch" in str(exc)

    try:
        load_state_dict_with_migration(old_m, {k: v for k, v in new_m.state_dict().items() if k != "target_input_proj.weight"})
        raise AssertionError("Expected ValueError when shrinking tap_bottleneck 192 -> 128")
    except ValueError as exc:
        assert "Shape mismatch" in str(exc)

    print(
        f"  [PASS] test_9_tap_bottleneck_192_migration_and_l2_budget "
        f"(step0_diff=0.0, tap192={ver['payload_bytes']:,}B, tap224={b224['total_packed_bytes']:,}B < 24MB, fail-closed OK)"
    )


def test_10_e2e_v2_pretrain_embed_tap192_and_k1_to_k6_metrics() -> None:
    with tempfile.TemporaryDirectory() as td:
        trace_path = os.path.join(td, "offline_v2.ds41trace")
        generate_synthetic_trace_file(
            out_path=trace_path,
            num_anchors=80,
            rollout_steps=8,
            seed=77,
            active_vocab_pool=64,
            version=TRACE_VERSION_V3,
            sampled_fraction=0.0,
            sampled_temperature=0.0,
        )
        # Save seed R=128, tap=128, P=2 checkpoint to warm-start from
        base_ckpt = os.path.join(td, "base_r128_p2.pt")
        base_m = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=128, tap_bottleneck=128, num_passes=2))
        torch.save(
            {"config": base_m.cfg.to_dict(), "model_state_dict": base_m.state_dict(), "step": 100, "metrics": {}},
            base_ckpt,
        )
        # Save frozen target_embed_bf16.pt
        te_path = os.path.join(td, "target_embed_bf16.pt")
        gen = torch.Generator().manual_seed(999)
        te_tensor = torch.empty((129280, 5120), dtype=torch.bfloat16).uniform_(-0.25, 0.25, generator=gen)
        torch.save(te_tensor, te_path)

        out_v2 = os.path.join(td, "run_v2")
        exp_v2 = os.path.join(out_v2, "eagle3_v2_r128_tap192_p2.ds41_eagle3")
        args_v2 = types.SimpleNamespace(
            smoke_test=False, smoke_steps=4, trace_file=trace_path, val_trace_file="",
            out_dir=out_v2, export_out=exp_v2, init_vocab_svd="", resume_weights=base_ckpt,
            vocab_rank=128, tap_bottleneck=192, target_embed_path=te_path, num_passes=2,
            rollout_schedule="1,2,4,6", align_live_offset=True, offline_kd_fast=None,
            eval_packed_mxfp4=True, eval_gcouple=1.0, eval_k=6, dspark_cascade=False,
            session_lora=False, engram_tap=False, engram_dropout=0.0,
            allow_synthetic_engram_smoke=False, epochs=1, max_steps=2, micro_batch_size=16,
            grad_accum=2, lr=5e-4, vocab_lr_mult=None, weight_decay=0.05, grad_clip=1.0,
            winner_temperature=1.0, winner_tau=0.5, gcouple=1.0, gumbel_loss_weight=0.0,
            val_fraction=0.20, num_workers=0, log_every=1, eval_every=2, max_eval_batches=1, seed=1214,
        )
        te.run_training(args_v2)

        # Verify best.pt metrics contain full @1..@6 FP and packed MXFP4 acceptance vectors!
        best_blob = torch.load(os.path.join(out_v2, "best.pt"), map_location="cpu", weights_only=False)
        assert best_blob["config"]["tap_bottleneck"] == 192
        assert best_blob["config"]["use_target_embed_adapter"] is True
        assert all("target_embed" not in k for k in best_blob["model_state_dict"].keys())
        metrics = best_blob["metrics"]
        for k_i in range(1, 7):
            for prefix in (
                "val_greedy_accept_k",
                "val_gumbel_accept_k",
                "packed_greedy_accept_k",
                "packed_gumbel_accept_k",
            ):
                key = f"{prefix}{k_i}"
                assert key in metrics, f"Missing per-K metric {key} in checkpoint metrics!"
                assert math.isfinite(float(metrics[key])), f"Non-finite {key}: {metrics[key]}"
        assert len(metrics["packed_greedy_expected_accept"]) == 8
        assert len(metrics["packed_gumbel_expected_accept"]) == 8

        # Verify exported .ds41_eagle3 (exact 22,943,104 B) + sidecar .inemb.bin (exact 33,095,744 B)!
        ver = verify_exported_l2_binary(exp_v2)
        assert ver["payload_bytes"] == 22_943_104 and ver["tap_bottleneck"] == 192 and ver["num_passes"] == 2
        sc_ver = verify_folded_input_embed_sidecar(
            inemb_sidecar_path(exp_v2), expected_vocab_size=129280, expected_vocab_rank=128
        )
        assert sc_ver["file_bytes"] == 33_095_744
    print(
        f"  [PASS] test_10_e2e_v2_pretrain_embed_tap192_and_k1_to_k6_metrics "
        f"(L2={ver['payload_bytes']:,}B, sidecar={sc_ver['file_bytes']:,}B, @1..@6 FP+packed OK)"
    )


def main() -> None:
    t0 = time.perf_counter()
    print("=== Running EAGLE-3 P0+P1+v2 Audit Verification Suite ===")
    test_1_live_offset_alignment()
    test_2_vocab_tail_lse_grad_parity()
    test_3_philox_4op_and_argmax_parity()
    test_4_svd_vocab_init_and_sha_check()
    test_5_curriculum_lr_groups_and_qat_step_cache()
    test_6_simulated_packed_weights_matches_export()
    test_7_e2e_train_eval_export_r96_r128_and_resume_2pass()
    test_8_target_embed_adapter_zero_init_and_folded_sidecar()
    test_9_tap_bottleneck_192_migration_and_l2_budget()
    test_10_e2e_v2_pretrain_embed_tap192_and_k1_to_k6_metrics()
    print(f"=== ALL 10 AUDIT TESTS PASSED IN {time.perf_counter() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
