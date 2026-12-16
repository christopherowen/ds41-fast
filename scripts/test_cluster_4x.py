"""Offline v0.6 launcher checks. No SSH, listeners or model files required."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
START = HERE / "cluster_4x_start.sh"
STOP = HERE / "cluster_4x_stop.sh"
EXAMPLE = HERE / "cluster.conf.example"


class LauncherTests(unittest.TestCase):
    def invoke(self, *args, script=START, config="", reject="", **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "cluster.conf"
            path.write_text(config)
            result = subprocess.run(
                ["bash", script, "--dry-run", "--config", path, *args],
                env={**env, **settings}, capture_output=True, text=True, timeout=15,
            )
        if reject:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reject, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_defaults_and_roles(self):
        for config in ("", EXAMPLE.read_text()):
            out = self.invoke("--port", "8200", config=config)
            self.assertIn("v0.6 TP4", out)
            self.assertNotIn("--glp", out)
            self.assertEqual(out.count("--bind"), 1)
            self.assertIn("--bind 127.0.0.1:8200", out)
            self.assertEqual(out.count("--worker"), 3)
            self.assertEqual(out.count("--max-slots 64 "), 4)
            for key in ("MAX_SLOTS=64", "KV_TOKENS=20971520", "MAX_MODEL_LEN=1048576",
                        "BATCH_INVARIANT_EXACT=1", "KV_PACKED_ONLY=1", "CDFP16_RS=0",
                        "W2_DIRECT_MR_CDFP16=0", "ENGRAM_CACHE_MIB=8192", "SPEC_MEM=0",
                        "ENGRAM_SAFETY_FLOOR_MIB=4096"):
                self.assertEqual(out.count("DS41_" + key + " "), 4, key)
        for flag in ("DS41_C64_K0_MIN_SLOTS=48", "DS41_C1_TREE_MAX_FORKS=4",
                     "DS41_SPEC_K=5", "DS41_SPEC_VERIFY_MODE=gumbel", "DS41_PROFILE_SKEW=0"):
            self.assertEqual(out.count(flag + " "), 4, flag)
        self.assertEqual(self.invoke(script=STOP, config=EXAMPLE.read_text()).count("acquire "), 4)

    def test_engram_metadata_preflight(self):
        # Run the remote preflight locally. A missing manifest stops valid cases before startup.
        with tempfile.TemporaryDirectory() as work:
            pack = Path(work)
            (pack / "fake-ssh").write_text('exec bash -c "$2"\n')
            for rank in range(4):
                (pack / f"rank{rank}.ds41").touch()
                for layer in (1, 14):
                    (pack / f"engram_L{layer}_rank{rank}.bin").write_bytes(b"x")
            env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
            env.update(
                DS41_SSH="bash fake-ssh",
                DS41_PEERS="10.0.0.1:29610,10.0.0.2:29610,10.0.0.3:29610,10.0.0.4:29610",
                DS41_PACK_DIR=".",
                DS41_PREBOOT_COMPACT="0",
                DS41_SERVE_BIN="/bin/bash",
                DS41_LIB="/bin/bash",
            )
            meta = pack / "engram_hash_meta_1214.bin"
            for contents in (None, b"", b"x"):
                if contents is not None:
                    meta.write_bytes(contents)
                result = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True,
                                        text=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
                error = "missing pack manifest" if contents else meta.name
                self.assertEqual(result.stderr.count(error), 4, result.stderr)

    def test_limits(self):
        self.invoke(DS41_PEERS="0.0.0.0:1,192.0.2.2:1,192.0.2.3:1,192.0.2.4:1", reject="DS41_PEERS")
        self.invoke(DS41_ENGRAM_SAFETY_FLOOR_MIB="3071", reject="SAFETY_FLOOR_MIB")
        self.invoke(DS41_KV_TOKENS="1024", DS41_MAX_MODEL_LEN="1024")
        for key, upper in (("DS41_KV_TOKENS", 33554432), ("DS41_MAX_MODEL_LEN", 1048576)):
            for value in ("", "1023", "-1", "1M", "01024", str(upper + 1), "4294967296"):
                with self.subTest(key=key, value=value):
                    self.invoke(reject=key, **{key: value})
            self.invoke(config=f"DS41_ENV=({key}=1)", reject=key)
        self.invoke(DS41_KV_TOKENS="2048", DS41_MAX_MODEL_LEN="2049", reject="cannot exceed")

    def test_unsupported_and_reserved_flags(self):
        for flag, value in (("--glp", "vector"), ("--glp-alpha", "1"), ("--bind", "0.0.0.0:8199")):
            reason = "127.0.0.1" if flag == "--bind" else "GLP"
            for args in ([flag, value], [f"{flag}={value}"]):
                self.invoke(*args, reject=reason)
                self.invoke(config=f"DS41_EXTRA_ARGS=({' '.join(args)})", reject=reason)
        for key in ("DS41_GLP_FILE", "DS41_GLP_ALPHA"):
            self.invoke(reject="GLP", **{key: "1"})
            self.invoke(config=f"{key}=1", reject="GLP")
            self.invoke(config=f"DS41_ENV=({key}=1)", reject="GLP")
        for flag in ("--worker", "--rank=1", "--world-size=1", "--max-slots=0",
                     "--lib=/tmp/a.so", "--pack=/tmp/r.ds41", "--peers=10.0.0.1:1",
                     "--verbs=roce", "--tokenizer=/tmp/tok.json"):
            self.invoke(config=f"DS41_EXTRA_ARGS=({flag})", reject="cannot override")

    def test_cache_size(self):
        for value in ("auto", "0", "16384"):
            self.invoke(config=f"DS41_ENV=(DS41_ENGRAM_CACHE_MIB={value})")
        for value in ("-1", "16385", "8GB"):
            self.invoke(config=f"DS41_ENV=(DS41_ENGRAM_CACHE_MIB={value})", reject="CACHE_MIB")

    def test_partial_overrides(self):
        out = self.invoke(DS41_ENGRAM_SAFETY_FLOOR_MIB="5120")
        self.assertEqual(out.count("DS41_ENGRAM_SAFETY_FLOOR_MIB=5120"), 4)
        out = self.invoke(config="DS41_ENV=(DS41_SPEC_K=0 DS41_ENGRAM_CACHE_MIB=4096)")
        self.assertEqual(out.count("DS41_ENGRAM_CACHE_MIB=4096"), 4)
        self.assertNotIn("DS41_ENGRAM_CACHE_MIB=8192", out)
        self.assertEqual(out.count("DS41_SPEC_MEM=0"), 4)
        out = self.invoke(config="DS41_ENV=(DS41_KV_PACKED_ONLY=1)", DS41_KV_PACKED_ONLY="0")
        self.assertEqual(out.count("DS41_KV_PACKED_ONLY="), 4)
        self.assertNotIn("DS41_KV_PACKED_ONLY=0", out)

    def test_lock_file_lives_in_private_run_dir(self):
        custom_dir = "/var/tmp/ds41-private-run"
        start_out = self.invoke(DS41_RUN_DIR=custom_dir)
        self.assertIn(f"{custom_dir}/rank<r>.lock", start_out)
        self.assertNotIn("/tmp/ds41_cluster_rank", start_out)

        stop_out = self.invoke(script=STOP, DS41_RUN_DIR=custom_dir)
        for rank in range(4):
            self.assertIn(f"acquire {custom_dir}/rank{rank}.lock", stop_out)
        self.assertNotIn("/tmp/ds41_cluster_rank", stop_out)

        start_src = START.read_text()
        self.assertIn('LOCK_FILE="$RUN_DIR/rank${RANK}.lock"', start_src)
        self.assertNotIn("/tmp/ds41_cluster_rank", start_src)
        self.assertEqual(start_src.count("make_run_dir\nacquire_rank_lock"), 2)

        stop_src = STOP.read_text()
        self.assertIn('LOCK_FILE="$RUN_DIR/rank${RANK}.lock"', stop_src)
        self.assertNotIn("/tmp/ds41_cluster_rank", stop_src)
        self.assertLess(
            stop_src.index("mode=\"$(stat -c %a \"$RUN_DIR\")\""),
            stop_src.index('exec 9>>"$LOCK_FILE"'),
        )

    def test_rfc5737_peers_rejected_on_live_launch_but_allowed_in_dry_run(self):
        cases = [
            "192.0.2.11:29610,10.0.0.2:29610,10.0.0.3:29610,10.0.0.4:29610",
            "10.0.0.1:29610,198.51.100.12:29610,10.0.0.3:29610,10.0.0.4:29610",
            "10.0.0.1:29610,10.0.0.2:29610,203.0.113.13:29610,10.0.0.4:29610",
        ]
        # Dry-run must keep passing for cluster.conf.example and all RFC 5737 doc ranges.
        self.invoke(config=EXAMPLE.read_text())
        for peers in cases:
            self.invoke(DS41_PEERS=peers)

        # Live launch (without --dry-run) must fail closed before any SSH call.
        base_env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        base_env["DS41_SSH"] = "false"
        example_res = subprocess.run(
            ["bash", START, "--config", EXAMPLE],
            env=base_env, capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(example_res.returncode, 0)
        self.assertIn("RFC 5737", example_res.stderr)
        self.assertIn("RoCE IPv4", example_res.stderr)

        for peers in cases:
            with self.subTest(peers=peers):
                res = subprocess.run(
                    ["bash", START],
                    env={**base_env, "DS41_PEERS": peers},
                    capture_output=True, text=True, timeout=15,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("RFC 5737", res.stderr)
                self.assertIn("RoCE IPv4", res.stderr)

    def test_log_rotation_and_watchdog_streak(self):
        start_src = START.read_text()
        self.assertIn('[ -s "$LOG" ] && mv -f "$LOG" "${LOG}.prev"', start_src)
        self.assertIn('LOW_STREAK=0', start_src)
        self.assertIn('if [ "$LOW_STREAK" -ge 3 ]; then', start_src)


if __name__ == "__main__":
    unittest.main()
