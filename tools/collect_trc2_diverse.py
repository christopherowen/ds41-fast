#!/usr/bin/env python3
"""Pass 28C: 100-Prompt General-Domain Diverse <think> T=1.0 Driver for Unbiased DS41TRC2 Capture.

Covers 10 completely distinct general-purpose domains (10 prompts each = 100 prompts)
with ZERO prompt or topic overlap against `bench_c1_fixed_seed.py` or `bench_full_suite.py`:
  1. Creative prose & literary craft
  2. Analytical & critical essays
  3. Pure & applied mathematics proofs
  4. Physics, chemistry & materials science
  5. Biology, neuroscience & ecology
  6. History, law, economics & institutions
  7. Logic puzzles, game theory & operations research
  8. Software engineering & algorithms (Python/C++/Rust/SQL/Go)
  9. Structured JSON/YAML, tool-calling & system diagnostics
 10. Multilingual reasoning (Polish, German, French, English)

Usage (fast 4-slot concurrent capture on 4x Spark TP4):
  python3 tools/collect_trc2_diverse.py --url http://127.0.0.1:8199 \\
      --max-tokens 1024 --concurrency 4 --repeats 2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from typing import List, Tuple

PROMPTS: List[Tuple[str, str]] = [
    # ------------------------------------------------------------------
    # 1. Creative prose & literary craft (10)
    # ------------------------------------------------------------------
    ("creative", "Write a vivid short story set inside a lighthouse during a winter geomagnetic storm, focusing on the keeper's quiet ritual of maintaining the Fresnel lens as radio signals distort."),
    ("creative", "Compose a reflective first-person monologue from the perspective of an elderly violin luthier choosing a piece of spruce seasoned for forty years for their final instrument."),
    ("creative", "Draft an atmospheric opening chapter of a historical mystery set in 19th-century Vienna, centered on a missing astronomical almanac at the imperial observatory."),
    ("creative", "Write a lyrical travel essay describing a dawn train journey crossing a mountain pass in autumn, weaving together sensory impressions of light, sound, and changing architecture."),
    ("creative", "Create a tense two-character dialogue between a veteran deep-sea salvage diver and a maritime historian debating whether to leave a newly discovered shipwreck undisturbed."),
    ("creative", "Write a fable about a cartographer who attempts to draw a map so faithful to the kingdom that the map itself begins to reshape the roads people walk."),
    ("creative", "Describe an abandoned botanical conservatory being reclaimed by wild flora across four seasons, shifting tone and sentence rhythm to mirror each season."),
    ("creative", "Write an epistolary exchange of three letters between two amateur astronomers in different hemispheres collaborating to track an unexpected comet before telegraphy existed."),
    ("creative", "Craft a concise speculative fiction scene about a city built on tidal stilts where municipal calendars are measured in spring tides rather than months."),
    ("creative", "Write a character portrait of a retired chess arbiter observing a bustling public park tournament and noticing unspoken rivalries in the players' posture."),

    # ------------------------------------------------------------------
    # 2. Analytical & critical essays (10)
    # ------------------------------------------------------------------
    ("essay", "Write a thorough critical essay on why complex engineering organizations accumulate invisible architectural debt even when individual teams follow disciplined local practices."),
    ("essay", "Analyze what separates concise, genuinely useful technical documentation for experienced practitioners from exhaustive manuals that obscure core invariants."),
    ("essay", "Examine the philosophical and operational distinction between robustness, adaptability, and resilience in long-lived civic infrastructure."),
    ("essay", "Analyze how typographic hierarchy, whitespace, and visual encoding choices shape human comprehension and error rates in high-density control-room displays."),
    ("essay", "Discuss the tension between standardization and local experimentation in open scientific publishing, including peer-review incentives and replication bottlenecks."),
    ("essay", "Write an analytical essay on how maritime containerization reshaped inland geography, port labor, and global supply-chain fragility since 1956."),
    ("essay", "Evaluate why long-term archival preservation of digital cultural artifacts is structurally harder than preserving vellum manuscripts or stone inscriptions."),
    ("essay", "Analyze the role of counterfactual reasoning in historical scholarship: when does asking 'what if' clarify causal mechanisms versus degenerate into speculation?"),
    ("essay", "Discuss how acoustic design in concert halls balances early lateral reflections, reverberation time, and clarity across orchestral and chamber repertoires."),
    ("essay", "Critically evaluate the strengths and blind spots of quantitative key performance indicators when managing creative research teams."),

    # ------------------------------------------------------------------
    # 3. Pure & applied mathematics proofs (10)
    # ------------------------------------------------------------------
    ("math", "Prove that every finite integral domain is a field, explain precisely where finiteness is invoked, and construct an infinite counterexample with a non-invertible nonzero element."),
    ("math", "Derive the exact expected value and variance of the coupon collector problem for N distinct coupons, and prove a sharp upper tail bound using the union bound."),
    ("math", "Prove that a simple graph with N vertices is a tree if and only if it is connected and has N-1 edges, then explain how Prufer codes yield Cayley's formula."),
    ("math", "Compare steepest gradient descent, heavy-ball momentum, and Nesterov acceleration on a strongly convex quadratic objective, deriving exact convergence rates in terms of condition number."),
    ("math", "Prove the Cantor-Bernstein-Schroder theorem cleanly without invoking the axiom of choice, and illustrate its use by establishing a bijection between [0,1] and (0,1)."),
    ("math", "Derive the Euler-Lagrange equation from the first variation of an action functional, and apply it to prove that a cycloid solves the brachistochrone problem."),
    ("math", "Prove Sylow's First Theorem for finite groups using group actions on subsets of size p^k, and use it to classify all groups of order 15."),
    ("math", "Derive the Cramér-Rao lower bound for unbiased estimators in a regular one-parameter exponential family and show when the bound is attained with equality."),
    ("math", "Prove Perron-Frobenius positivity for strictly positive square matrices using Brouwer's fixed-point theorem or Birkhoff's projective metric, and explain its Markov chain interpretation."),
    ("math", "Derive the fast Fourier transform butterfly decomposition for radix-2 Cooley-Tukey, analyze its O(N log N) operation count, and explain bit-reversal permutation."),

    # ------------------------------------------------------------------
    # 4. Physics, chemistry & materials science (10)
    # ------------------------------------------------------------------
    ("phys_chem", "Explain why atmospheric Rayleigh scattering produces blue daytime skies and red sunsets while Mie scattering renders clouds white, including the exact wavelength scaling laws."),
    ("phys_chem", "Compare lithium-iron-phosphate (LFP) and nickel-manganese-cobalt (NMC) battery cathodes in crystal lattice geometry, voltage plateau, cycle stability, and thermal decomposition pathways."),
    ("phys_chem", "Describe the quantum-mechanical origin of energy bandgaps in III-V compound semiconductors and how double heterostructures confine both electrons and photons in diode lasers."),
    ("phys_chem", "Explain the thermodynamics and kinetics of steel martensitic transformation during rapid quenching, contrasting austenite, pearlite, bainite, and tempered martensite microstructures."),
    ("phys_chem", "Derive the Clausius-Clapeyron relation from equality of chemical potentials across a phase boundary and apply it to explain why ice skates glide and high-altitude boiling points drop."),
    ("phys_chem", "Explain how nuclear magnetic resonance spectroscopy distinguishes chemically inequivalent protons via diamagnetic shielding, spin-spin J-coupling, and the Karplus relationship."),
    ("phys_chem", "Describe the Meissner-Ochsenfeld effect in Type-I versus Type-II superconductors, explaining flux pinning, Abrikosov vortices, and why persistent currents differ from a perfect conductor."),
    ("phys_chem", "Explain the catalytic mechanism of homogeneous Wilkinson's catalyst versus heterogeneous palladium-on-carbon for alkene hydrogenation, comparing selectivity and regeneration."),
    ("phys_chem", "Trace how stellar nucleosynthesis builds elements from hydrogen fusion through the triple-alpha process to the iron peak, and why heavier elements require r-process or s-process neutron capture."),
    ("phys_chem", "Explain the physical basis of optical tweezers, contrasting the gradient force and scattering force in both the Rayleigh and ray-optics regimes."),

    # ------------------------------------------------------------------
    # 5. Biology, neuroscience & ecology (10)
    # ------------------------------------------------------------------
    ("bio", "Explain the thermodynamics of globular protein folding: why the hydrophobic effect drives compact collapse despite conformational entropy loss, and how GroEL/GroES chaperonins assist kinetically trapped intermediates."),
    ("bio", "Describe how myelination and saltatory conduction across nodes of Ranvier increase axonal action-potential velocity while reducing metabolic ATP demand for sodium-potassium pumps."),
    ("bio", "Trace how the adaptive immune system generates extreme antibody diversity via V(D)J recombination, junctional diversification, and somatic hypermutation inside germinal centers."),
    ("bio", "Compare C3, C4, and CAM photosynthetic pathways in terms of RuBisCO photorespiration, spatial versus temporal carbon separation, water-use efficiency, and ecological niches."),
    ("bio", "Explain the molecular mechanism of CRISPR-Cas9 target recognition, PAM sequence requirement, R-loop formation, and the trade-offs between NHEJ and homology-directed repair."),
    ("bio", "Describe how circadian rhythms are sustained at the cellular level in mammals via the CLOCK/BMAL1 and PER/CRY transcriptional-translational feedback loops and entrained by melanopsin."),
    ("bio", "Analyze predator-prey population cycles in the Lotka-Volterra model versus models incorporating carrying capacity and Holling Type II functional response."),
    ("bio", "Explain how coral reef bleaching unfolds physiologically when thermal stress disrupts Symbiodiniaceae photosystem II, and discuss factors influencing reef recovery."),
    ("bio", "Describe the countercurrent multiplier mechanism in the mammalian loop of Henle and how antidiuretic hormone regulates aquaporin-2 insertion in the collecting duct."),
    ("bio", "Explain epigenetic inheritance mechanisms including DNA CpG methylation, histone acetylation versus methylation, and chromatin remodeling complexes during cell differentiation."),

    # ------------------------------------------------------------------
    # 6. History, law, economics & institutions (10)
    # ------------------------------------------------------------------
    ("hist_econ", "Analyze the institutional, maritime, and financial innovations that enabled the 17th-century Dutch Republic to pioneer liquid sovereign bond and secondary equity markets."),
    ("hist_econ", "Explain how John Harrison's marine chronometer solved the 18th-century longitude problem and transformed oceanic navigation, cartography, and maritime insurance."),
    ("hist_econ", "Discuss the auction-theoretic design of multi-round radio spectrum auctions: why simultaneous ascending auctions outperformed sealed bids, and how combinatorial formats address the exposure problem."),
    ("hist_econ", "Compare the legal philosophies of common-law precedent evolution and civil-law codification in commercial contract interpretation and judicial predictability."),
    ("hist_econ", "Analyze the economic mechanics of the Bretton Woods fixed-exchange-rate system, explaining the Triffin dilemma and the pressures that led to its collapse in 1971."),
    ("hist_econ", "Examine how the Hanseatic League coordinated merchant credit, maritime law, and trade enforcement across Northern Europe without a centralized sovereign state."),
    ("hist_econ", "Explain adverse selection and moral hazard in insurance markets using the Rothschild-Stiglitz screening model and practical underwriting remedies."),
    ("hist_econ", "Analyze the transition from open-field medieval agriculture to enclosed estates in early modern Britain and its effects on crop yields, rural labor, and urbanization."),
    ("hist_econ", "Compare Pigouvian taxation and cap-and-trade permit markets under uncertainty about marginal abatement costs, referencing Weitzman's prices-versus-quantities framework."),
    ("hist_econ", "Trace how the introduction of double-entry bookkeeping in Renaissance Italy transformed partnership governance, capital accounting, and long-distance merchant banking."),

    # ------------------------------------------------------------------
    # 7. Logic puzzles, game theory & operations research (10)
    # ------------------------------------------------------------------
    ("logic_or", "A regional distributor operates 4 depots and 36 retail outlets facing stochastic daily demand and a 2-day replenishment lead time. Formulate a mixed-integer inventory and safety-stock policy."),
    ("logic_or", "Generalize the Monty Hall puzzle to N doors where the host knowingly opens K goat doors after your initial choice, deriving the exact win probability of switching versus staying."),
    ("logic_or", "Solve the classic blue-eyed islanders common-knowledge puzzle for K blue-eyed inhabitants by mathematical induction, clarifying what new information the outsider's public announcement creates."),
    ("logic_or", "Formulate the job-shop scheduling problem with sequence-dependent setup times as a mixed-integer linear program and explain how disjunctive constraints prevent machine overlaps."),
    ("logic_or", "Analyze the repeated Prisoner's Dilemma with discount factor delta: derive the exact threshold for grim-trigger cooperation and compare tit-for-tat against generous tit-for-tat under noisy actions."),
    ("logic_or", "You have 12 identical-looking coins, one of which is counterfeit and either heavier or lighter. Design a complete 3-weighing decision tree on a balance scale that identifies the coin and its polarity."),
    ("logic_or", "Explain the Vickrey-Clarke-Groves (VCG) mechanism for multi-item combinatorial allocation, prove dominant-strategy incentive compatibility, and exhibit a revenue-monotonicity failure."),
    ("logic_or", "Model an emergency department triage queue as a multi-class M/M/c priority queueing system, deriving mean waiting time per priority class and discussing starvation bounds."),
    ("logic_or", "Prove that the Gale-Shapley deferred acceptance algorithm always terminates in a stable matching and is strictly optimal for the proposing side among all stable matchings."),
    ("logic_or", "Analyze the secretary problem (optimal stopping with N candidates): derive the 1/e threshold rule and show how the optimal cutoff shifts if you are allowed two selections."),

    # ------------------------------------------------------------------
    # 8. Software engineering & algorithms (Python/C++/Rust/SQL/Go) (10)
    # ------------------------------------------------------------------
    ("code", "Implement a clean C++17 augmented red-black interval tree supporting O(log n + k) overlap queries, explain how max-endpoint augmentation is maintained on rotations, and handle deletion edge cases."),
    ("code", "Write a concise Rust implementation of a generational arena allocator solving dangling-index and ABA bugs without unsafe code, including handle validation and free-list reuse."),
    ("code", "Explain how Python's free-threaded runtime replaces global reference counting with biased reference counting and deferred reclamation, and write a small C-API checklist for extension maintainers."),
    ("code", "Compare A*, bidirectional Dijkstra, and Contraction Hierarchies for continental road-network shortest paths, detailing shortcut insertion, query stall-on-demand, and live traffic updates."),
    ("code", "Write a PostgreSQL query using recursive CTEs and window functions to compute rolling 7-day customer cohort retention and bill-of-materials cost rollup while preventing cyclic graph infinite loops."),
    ("code", "Implement a Go streaming external merge-sort for datasets exceeding RAM, using bounded worker pools, k-way min-heap merging, and deterministic temporary file cleanup."),
    ("code", "Implement a Python 3.12 persistent immutable segment tree supporting point updates and range-kth-smallest queries in O(log n) time and space per version, with clean unit tests."),
    ("code", "Write a C++20 coroutine-based generator and finite-state incremental UTF-8 decoder that rejects overlong encodings and surrogate halves without heap allocations."),
    ("code", "Implement a Rust Bloom filter and Counting Quotient Filter comparison module, deriving optimal hash counts and false-positive probabilities as a function of bits per key."),
    ("code", "Design a deterministic simulation test harness in Python for a Raft-like consensus state machine that injects message drops, reorderings, and clock skew while shrinking failing seeds."),

    # ------------------------------------------------------------------
    # 9. Structured JSON/YAML, tool-calling & system diagnostics (10)
    # ------------------------------------------------------------------
    ("structured", "Walk through a methodical root-cause investigation playbook for a production microservice experiencing p99 latency spikes every 15 minutes while p50 latency and average CPU stay flat."),
    ("structured", "Compare three zero-downtime migration strategies for sharding a 40 TB monolithic PostgreSQL database, detailing logical replication lag, dual-write reconciliation, and automated rollback triggers."),
    ("structured", "Produce a strict JSON Schema (Draft 2020-12) for a multi-step scientific workflow pipeline supporting DAG dependencies, retry backoff policies, and resource limits, plus one valid and one invalid example."),
    ("structured", "Design a clean OpenAPI 3.1 YAML specification and idempotency-key state machine for a ledger transfer API that guarantees exactly-once settlement under client retries and partial network timeouts."),
    ("structured", "You have three tools: `query_metrics(service, window)`, `fetch_traces(trace_id)`, and `diff_deploys(service, since)`. Write a structured JSON tool-call plan to diagnose an elevated HTTP 502 rate after a canary rollout."),
    ("structured", "Compare Raft and Multi-Paxos under an asymmetric partition where one follower receives heartbeats but drops all outbound packets, detailing PreVote, leader lease safety, and log divergence repair."),
    ("structured", "Design a structured incident postmortem template in YAML and fill it out for a realistic DNS TTL misconfiguration that caused cascading connection-pool exhaustion across three availability zones."),
    ("structured", "Write a Kubernetes PodDisruptionBudget, HorizontalPodAutoscaler, and NetworkPolicy YAML bundle for a stateful search indexer, explaining every securityContext and topologySpreadConstraint choice."),
    ("structured", "Create a comprehensive SQLite schema and migration script with strict foreign keys, check constraints, and covering indexes for a double-entry personal accounting application."),
    ("structured", "Design an observability telemetry contract (JSON log envelope + Prometheus metric naming + OpenTelemetry span attributes) for a multi-tenant batch ETL scheduler, avoiding high-cardinality label explosions."),

    # ------------------------------------------------------------------
    # 10. Multilingual reasoning (Polish, German, French, English) (10)
    # ------------------------------------------------------------------
    ("multilingual", "Wyjaśnij szczegółowo, dlaczego w nowoczesnych procesorach wielordzeniowych fałszywe współdzielenie linii pamięci podręcznej (false sharing) potrafi wielokrotnie zdegradować wydajność i jak temu zapobiegać w C++."),
    ("multilingual", "Porównaj architekturę baz danych kolumnowych i wierszowych w kontekście zapytań analitycznych OLAP oraz transakcyjnych OLTP, uwzględniając kompresję słownikową i wektoryzację SIMD."),
    ("multilingual", "Przeanalizuj przyczyny i skutki kryzysu energetycznego w Europie w latach 2021-2023 oraz jego długoterminowy wpływ na strukturę źródeł wytwarzania i magazynowania energii."),
    ("multilingual", "Opisz krok po kroku działanie szyfrowania uwierzytelnionego AES-GCM oraz wyjaśnij matematycznie, dlaczego ponowne użycie tego samego nonce z tym samym kluczem całkowicie łamie poufność i integralność."),
    ("multilingual", "Wyjaśnij różnice między prawem autorskim majątkowym a osobistym oraz jak licencje open source typu MIT, Apache 2.0 i GPLv3 regulują tworzenie utworów zależnych."),
    ("multilingual", "Erkläre präzise den Unterschied zwischen deterministischen endlichen Automaten (DEA) und nichtdeterministischen endlichen Automaten (NEA), inklusive der Potenzmengenkonstruktion und deren Worst-Case-Komplexität."),
    ("multilingual", "Analysiere die Funktionsweise von Wärmepumpen im Vergleich zu konventionellen Gasheizungen anhand der Leistungszahl (COP), der Vorlauftemperatur und der saisonalen Effizienz."),
    ("multilingual", "Explique de manière rigoureuse comment fonctionne l'algorithme de consensus PBFT (Practical Byzantine Fault Tolerance), pourquoi il nécessite 3f+1 nœuds et quelles sont ses limites de passage à l'échelle."),
    ("multilingual", "Compare les mécanismes de la politique agricole commune européenne depuis les années 1960 jusqu'aux réformes récentes axées sur la durabilité environnementale et la sécurité alimentaire."),
    ("multilingual", "Przeprowadź analizę porównawczą metod numerycznego rozwiązywania równań różniczkowych zwyczajnych: jawnej metody Eulera, metody Rungego-Kutty 4. rzędu oraz niejawnych metod dla układów sztywnych."),
]


def run_prompt(url: str, model: str, prompt: str, max_tokens: int, temp: float, seed: int) -> Tuple[int, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 1.0,
        "seed": seed,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    usage = body.get("usage", {})
    comp_toks = int(usage.get("completion_tokens", 0))
    return comp_toks, dt


def main():
    ap = argparse.ArgumentParser(description="Pass 28C 100-Prompt General-Domain DS41TRC2 Collector")
    ap.add_argument("--url", default="http://127.0.0.1:8199")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all prompts")
    ap.add_argument("--repeats", type=int, default=1, help="Number of passes over prompts with distinct seeds")
    ap.add_argument("--concurrency", type=int, default=1, help="Concurrent request workers (use 4 for fast 300k+ capture)")
    ap.add_argument("--domain", type=str, default="", help="Optional single domain filter")
    ap.add_argument("--seed-base", type=int, default=20261216)
    ap.add_argument("--list-domains", action="store_true", help="Print domain counts and exit")
    args = ap.parse_args()

    if args.list_domains:
        counts = {}
        for dom, _ in PROMPTS:
            counts[dom] = counts.get(dom, 0) + 1
        print(json.dumps({"total_prompts": len(PROMPTS), "domains": counts}, indent=2))
        return

    selected = [(d, p) for d, p in PROMPTS if not args.domain or d == args.domain]
    if args.limit > 0:
        selected = selected[: args.limit]

    jobs = []
    for rep in range(args.repeats):
        for idx, (dom, prompt) in enumerate(selected):
            seed = args.seed_base + rep * 10000 + idx
            jobs.append((rep, idx, dom, prompt, seed))

    tot_tok = 0
    done = 0
    t_start = time.monotonic()

    if args.concurrency <= 1:
        for rep, idx, dom, prompt, seed in jobs:
            try:
                ntok, dt = run_prompt(args.url, args.model, prompt, args.max_tokens, args.temperature, seed)
                tot_tok += ntok
                done += 1
                print(
                    f"[{done:03d}/{len(jobs):03d}] rep={rep} dom={dom:12s} tok={ntok:4d} "
                    f"wall={dt:5.2f}s ({ntok/max(dt,1e-6):6.1f} tok/s) | total_tok={tot_tok}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[{done+1:03d}/{len(jobs):03d}] ERROR ({dom}): {exc}", file=sys.stderr, flush=True)
                sys.exit(1)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {
                ex.submit(run_prompt, args.url, args.model, prompt, args.max_tokens, args.temperature, seed): (rep, idx, dom)
                for rep, idx, dom, prompt, seed in jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                rep, idx, dom = futs[fut]
                try:
                    ntok, dt = fut.result()
                except Exception as exc:
                    print(f"ERROR (rep={rep} idx={idx} dom={dom}): {exc}", file=sys.stderr, flush=True)
                    sys.exit(1)
                tot_tok += ntok
                done += 1
                if done % 5 == 0 or done == len(jobs):
                    el = time.monotonic() - t_start
                    print(
                        f"[{done:03d}/{len(jobs):03d}] rep={rep} dom={dom:12s} tok={ntok:4d} "
                        f"| total_tok={tot_tok} agg={tot_tok/max(el,1e-6):.1f} tok/s",
                        flush=True,
                    )

    wall = time.monotonic() - t_start
    print(
        f"DONE: {len(jobs)} episodes ({len(selected)} unique prompts x {args.repeats} reps, conc={args.concurrency}), "
        f"{tot_tok} completion tokens in {wall:.1f}s ({tot_tok/max(wall,1e-6):.1f} tok/s)"
    )


if __name__ == "__main__":
    main()
