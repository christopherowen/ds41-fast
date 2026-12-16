import unittest
from sim.ds41sim.calibrate import evaluate_pico_baseline
from sim.ds41sim.hardware import GB10ClusterSpec, ram_vote_plan
from sim.ds41sim.studies import run_all_studies, simulate_confidence_row_alloc


class TestDS41Sim(unittest.TestCase):
    def test_pico_v28_credibility_gate_passes_within_5pct(self):
        ok, rows = evaluate_pico_baseline()
        self.assertTrue(ok, f"Calibration gate failed: {rows}")
        self.assertEqual(len(rows), 12)
        for r in rows:
            self.assertLessEqual(r["err_pct"], 5.0, f"Anchor {r['anchor']} exceeded 5%: {r}")

    def test_fail_closed_on_miscalibrated_hardware(self):
        bad_hw = GB10ClusterSpec(sustained_bw_gbs=400.0)
        ok, _ = evaluate_pico_baseline(hw=bad_hw)
        self.assertFalse(ok)

    def test_ram_voter_enforces_worst_rank_hard_floor(self):
        res = ram_vote_plan([117.7, 117.7, 117.7, 98.0], hard_floor_gib=8.0)
        self.assertFalse(res["can_boot"])
        self.assertFalse(res["admit_prefill_shared_replica"])

        ok_res = ram_vote_plan([117.7, 117.8, 117.7, 117.8], hard_floor_gib=8.0)
        self.assertTrue(ok_res["can_boot"])
        self.assertTrue(ok_res["admit_prefill_shared_replica"])

    def test_studies_and_kill_criteria(self):
        out = run_all_studies()
        self.assertTrue(out["calibration_passed"])
        verdicts = {s["feature"]: s["verdict"] for s in out["studies"]}
        self.assertEqual(verdicts["chained_dspark_skeleton_sam_superblock"], "KEEP")
        self.assertEqual(verdicts["certified_csa2_subpage_pruning_512k"], "KEEP")
        self.assertEqual(verdicts["confidence_row_auction_c16"], "KEEP")
        self.assertEqual(verdicts["interleaved_short_prefill_c16"], "KEEP")
        self.assertEqual(verdicts["engram_draft_time_prefetch"], "KEEP")
        self.assertEqual(verdicts["sam_prose_2nd_branch_zero_dspark_cost"], "KEEP")
        # All physics/data-gated traps honestly KILLED!
        self.assertEqual(verdicts["spectree_2branch_prose_bidirectional"], "KILL")
        self.assertEqual(verdicts["z2b_mxfp8_dense_gb10_2200mhz"], "KILL")
        self.assertEqual(verdicts["certified_target_lm_head_t0"], "KILL")
        self.assertEqual(verdicts["certified_fp8_target_lm_head_t0"], "KEEP")
        self.assertEqual(verdicts["blackwell_sm121a_mxfp8_fp4_moe"], "KEEP")
        self.assertEqual(verdicts["l2_evict_first_last_pinning"], "KEEP")
        self.assertGreater(out["live_gb10_grounded_projection"]["c1_prose_dinkelbach_l20_tps"], 95.0)
        self.assertGreater(out["live_gb10_grounded_projection"]["cold_prefill_20l_m4096_tps"], 9000.0)

    def test_confidence_row_alloc_positive_gain(self):
        res = simulate_confidence_row_alloc(n_streams=16, total_row_budget=64, n_steps=400, seed=7)
        self.assertGreater(res["gain_pct"], 4.0)


if __name__ == "__main__":
    unittest.main()
