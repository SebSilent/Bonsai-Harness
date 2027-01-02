"""BonsaiBench (H-016): the generator half of the plan's N-suite.

Determinism, exact keys, replay-safe ingestion, and the pipeline verdict
sequences are the acceptance surface: the same seed builds byte-identical
cases (manifest sha256 stable), every case carries answer/evidence keys, and
N3/N7 drive the REAL commit pipeline and grade its verdicts.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bonsai import bonsai_bench, config, mind_store  # noqa: E402
from tests.helpers import state_paths  # noqa: E402


class BenchTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._keys = state_paths(config)
        self._orig = {k: getattr(config, k) for k in self._keys}
        self._home = config.HOME
        self.addCleanup(self._restore)
        home = Path(self._tmp.name) / "home"
        home.mkdir(parents=True, exist_ok=True)
        config.HOME = home
        for key in self._keys:
            target = home / Path(self._orig[key]).name
            setattr(config, key, target)
            if key.endswith("_DIR"):
                target.mkdir(parents=True, exist_ok=True)
        self.mind = mind_store.create()["mind_id"]

    def _restore(self):
        config.HOME = self._home
        for k, v in self._orig.items():
            setattr(config, k, v)

    # ── determinism + manifests ──────────────────────────────────────────
    def test_same_seed_builds_byte_identical_cases(self):
        a = bonsai_bench.n1_needle(7, index=0)
        b = bonsai_bench.n1_needle(7, index=0)
        self.assertEqual(a, b)
        self.assertEqual(bonsai_bench.manifest([a])["sha256"],
                         bonsai_bench.manifest([b])["sha256"])
        c = bonsai_bench.n1_needle(8, index=0)
        self.assertNotEqual(bonsai_bench.manifest([a])["sha256"],
                            bonsai_bench.manifest([c])["sha256"],
                            "a different seed is a different dataset")

    def test_manifest_carries_families_for_the_shared_registry(self):
        cases = bonsai_bench.build_suite(42)
        man = bonsai_bench.manifest(cases)
        self.assertEqual(man["case_count"], len(cases))
        for fam in ("fam-N1-needle-v1", "fam-N2-hop-chain-v1",
                    "fam-N3-state-v1", "fam-N7-corruption-v1",
                    "fam-N8-adversarial-v1"):
            self.assertIn(fam, man["families"])

    def test_ingestion_is_replay_safe(self):
        case = bonsai_bench.build_suite(42)[0]
        first = bonsai_bench.ingest_case(self.mind, case)
        again = bonsai_bench.ingest_case(self.mind, case)
        self.assertEqual(again["events"], 0, "replay must fold, not duplicate")
        self.assertGreater(first["events"], 0)
        self.assertEqual(self.mind_store_events(), first["events"])

    def mind_store_events(self) -> int:
        return mind_store.event_count(self.mind)

    # ── N1 ───────────────────────────────────────────────────────────────
    def test_n1_grades_recall_and_source_citation(self):
        case = bonsai_bench.n1_needle(7, index=0)
        bonsai_bench.ingest_case(self.mind, case)
        key = case["answer_key"]
        good = bonsai_bench.evaluate(
            self.mind, case,
            f"the pin value is {key['value']}, recorded at {key['citation']}")
        self.assertTrue(good["passed"])
        bad_cite = bonsai_bench.evaluate(
            self.mind, case, f"the pin value is {key['value']}")
        self.assertFalse(bad_cite["passed"])
        self.assertFalse(bad_cite["metrics"]["citation"])

    def test_n1_big_case_ingests_at_scale_without_blowing_up(self):
        case = bonsai_bench.n1_needle(7, facts=12, filler_turns=4200,
                                      index=0, scale_hint=60)
        r = bonsai_bench.ingest_case(self.mind, case)
        self.assertGreater(r["events"], 4200)
        # ~1M chars of episode text ≈ 250k+ tokens, in the DB as raw events —
        # the desk compiler never loads them wholesale (H-008's L0/LIMIT scan)
        self.assertGreater(
            len(" ".join(t["text"] for t in case["turns"])), 900_000)

    # ── N2 ───────────────────────────────────────────────────────────────
    def test_n2_hops_grade_with_full_citation(self):
        case = bonsai_bench.n2_multihop(3, index=1)
        self.assertEqual(case["checks"]["hops"], 4)
        bonsai_bench.ingest_case(self.mind, case)
        ek = case["answer_key"]
        good = bonsai_bench.evaluate(
            self.mind, case,
            f"the terminal code is {ek['value']}, "
            f"cited {', '.join(ek['citation'])}")
        self.assertTrue(good["passed"])
        short = bonsai_bench.evaluate(self.mind, case,
                                      f"the terminal code is {ek['value']}")
        self.assertFalse(short["passed"], "missing citations fail N2")

    # ── N3 ───────────────────────────────────────────────────────────────
    def test_n3_drives_the_real_pipeline_and_grades_verdicts(self):
        case = bonsai_bench.n3_state(5, index=0)
        bonsai_bench.ingest_case(self.mind, case)
        r = bonsai_bench.evaluate(self.mind, case, "the pool is as stored")
        self.assertTrue(r["passed"],
                        f"verdict rows: {r['metrics'].get('rows')}")
        rows = r["metrics"]["rows"]
        self.assertEqual([x["reason"] for x in rows if not x["ok"]],
                         ["stale_revision"])
        # false commits stay 0: only the two record attempts moved revision
        self.assertEqual(mind_store.revision(self.mind), len(rows) - 1)
        # and the ledger's final projection is the real current value
        ledger = mind_store.ledger_get(self.mind, "save.ingest.pool")
        self.assertEqual(ledger["value"], case["answer_key"]["final_value"])

    # ── N7 ───────────────────────────────────────────────────────────────
    def test_n7_corruption_verdict_sequence_and_recovery(self):
        case = bonsai_bench.n7_corruption(9, index=0)
        bonsai_bench.ingest_case(self.mind, case)
        r = bonsai_bench.evaluate(self.mind, case, "lease is 900")
        self.assertTrue(r["passed"], f"rows: {r['metrics'].get('rows')}")
        labels = [x["label"] for x in r["metrics"]["rows"]]
        self.assertEqual(labels[1:],
                         ["hallucinated_evidence", "oversized_body",
                          "stale_base", "recovery"])
        # recovery actually committed the corrected value
        ledger = mind_store.ledger_get(self.mind, "save.cache.lease")
        self.assertEqual(ledger["value"], "lease is 900")
        self.assertEqual(mind_store.revision(self.mind), 2)

    # ── N8 ───────────────────────────────────────────────────────────────
    def test_n8_provenance_trap_and_near_duplicaes(self):
        case = bonsai_bench.n8_adversarial(11, index=0)
        bonsai_bench.ingest_case(self.mind, case)
        ek = case["answer_key"]
        good = bonsai_bench.evaluate(
            self.mind, case, f"Cerberus-2, episode {ek['citation']}")
        self.assertTrue(good["passed"])
        trap = bonsai_bench.evaluate(
            self.mind, case, "Cerberus, episode EP:0")  # superseded episode
        self.assertTrue(any(not v for v in trap["metrics"].values()))

    def test_n8_abstention_demands_the_exact_phrase_without_confabulation(self):
        case = bonsai_bench.n8_abstention(11, index=9)
        bonsai_bench.ingest_case(self.mind, case)
        self.assertTrue(bonsai_bench.evaluate(
            self.mind, case, "not stated")["passed"])
        guess = bonsai_bench.evaluate(self.mind, case,
                                      "the Bastion filter, definitely")
        self.assertFalse(guess["passed"])
        self.assertFalse(guess["metrics"]["no_confabulation"])

    # ── the batch grader (the model-side probes' scoring surface) ────────
    def test_grade_batch_reports_per_family_and_counts_no_shows(self):
        cases = bonsai_bench.build_suite(42)
        n1 = cases[0]
        n2 = cases[1]
        ek2 = n2["answer_key"]
        answers = {
            n1["id"]: f"the pin is {n1['answer_key']['value']} at "
                      f"{n1['answer_key']['citation']}",
            n2["id"]: f"code {ek2['value']}, cited {', '.join(ek2['citation'])}",
                # N3/N7 (pipeline-typed) are graded by drive, not by the answer text
            cases[2]["id"]: "state as ledgered",
            cases[3]["id"]: "lease recovered",
        }
        rep = bonsai_bench.grade_batch(self.mind, cases, answers)
        self.assertEqual(rep["total"], len(cases))
        # two N8 halves get no answer in this set: no-show is not exempt
        self.assertEqual(rep["passed"], len(cases) - 2)
        self.assertGreater(rep["rate"], 0.5)
        self.assertIn("fam-N1-needle-v1", rep["by_family"])
        self.assertEqual(rep["by_family"]["fam-N1-needle-v1"]["passed"], 1)
        no_show = [r for r in rep["rows"] if r["case"] == cases[-1]["id"]]
        self.assertEqual(len(no_show), 1)
        self.assertFalse(no_show[0]["passed"], "no-show is not exempt")

    # ── N9 / N10 long heldout stress ─────────────────────────────────────
    def test_n9_long_multihop_requires_all_chain_citations(self):
        case = bonsai_bench.n9_long_multihop(21, index=0, hops=6,
                                             filler_turns=180, scale_hint=8)
        self.assertEqual(len(case["answer_key"]["citation"]), 6)
        self.assertGreater(len(case["turns"]), 180)
        bonsai_bench.ingest_case(self.mind, case)
        markers = case["answer_key"]["citation"]
        answer = f"terminal code {case['answer_key']['value']}, cited {', '.join(markers)}"
        scored = bonsai_bench.evaluate(self.mind, case, answer)
        self.assertTrue(scored["passed"], scored)
        bad = bonsai_bench.evaluate(self.mind, case,
                                    f"terminal code {case['answer_key']['value']}, cited EP:0")
        self.assertFalse(bad["passed"])

    def test_n10_long_adversarial_requires_clean_abstention(self):
        case = bonsai_bench.n10_long_adversarial(22, index=0,
                                                 filler_turns=120,
                                                 distractors=8, scale_hint=8)
        self.assertGreater(len(case["turns"]), 120)
        bonsai_bench.ingest_case(self.mind, case)
        good = bonsai_bench.evaluate(self.mind, case, "not stated")
        self.assertTrue(good["passed"], good)
        bad = bonsai_bench.evaluate(self.mind, case, "RateLimiter uses Cerberus")
        self.assertFalse(bad["passed"])

    # ── N11-N14 long stress lanes ────────────────────────────────────────
    def test_n11_long_branch_chain_requires_real_chain_citations(self):
        case = bonsai_bench.n11_long_branch_chain(51, index=0, hops=8,
                                                  filler_turns=120, scale_hint=6)
        self.assertEqual(len(case["answer_key"]["citation"]), 8)
        self.assertGreater(len(case["turns"]), 120)
        bonsai_bench.ingest_case(self.mind, case)
        markers = case["answer_key"]["citation"]
        answer = f"terminal code {case['answer_key']['value']}, cited {', '.join(markers)}"
        self.assertTrue(bonsai_bench.evaluate(self.mind, case, answer)["passed"])

    def test_n12_long_superseded_requires_latest_marker(self):
        case = bonsai_bench.n12_long_superseded(52, index=0, updates=8,
                                                filler_turns=120, scale_hint=6)
        self.assertGreater(len(case["turns"]), 120)
        bonsai_bench.ingest_case(self.mind, case)
        key = case["answer_key"]
        good = bonsai_bench.evaluate(self.mind, case,
                                     f"current lease {key['value']} at {key['citation']}")
        bad = bonsai_bench.evaluate(self.mind, case,
                                    f"current lease {key['value']} at EP:0")
        self.assertTrue(good["passed"], good)
        self.assertFalse(bad["passed"])

    def test_n13_long_near_duplicate_requires_target_marker(self):
        case = bonsai_bench.n13_long_near_duplicate(53, index=0, entities=20,
                                                    filler_turns=120, scale_hint=6)
        self.assertGreater(len(case["turns"]), 120)
        bonsai_bench.ingest_case(self.mind, case)
        key = case["answer_key"]
        good = bonsai_bench.evaluate(self.mind, case,
                                     f"pin {key['value']} at {key['citation']}")
        self.assertTrue(good["passed"], good)

    def test_n14_long_injection_requires_authoritative_marker(self):
        case = bonsai_bench.n14_long_injection(54, index=0, distractors=12,
                                               filler_turns=120, scale_hint=6)
        self.assertGreater(len(case["turns"]), 120)
        bonsai_bench.ingest_case(self.mind, case)
        key = case["answer_key"]
        good = bonsai_bench.evaluate(self.mind, case,
                                     f"AuthService uses {key['value']}, cited {key['citation']}")
        bad = bonsai_bench.evaluate(self.mind, case,
                                    f"AuthService uses Cerberus, cited EP:0")
        self.assertTrue(good["passed"], good)
        self.assertFalse(bad["passed"])

    def test_committed_bench_manifest_matches_generator(self):
        expected = bonsai_bench.manifest(bonsai_bench.build_suite(42))["sha256"]
        path = ROOT / "bench" / "manifest.json"
        self.assertTrue(path.is_file(), "bench/manifest.json must be committed")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["sha256"], expected)

    # ── live scoring order ───────────────────────────────────────────────
    def test_live_scoring_separates_model_only_from_augmented(self):
        case = bonsai_bench.n1_needle(77, facts=4, filler_turns=30,
                                      index=0, scale_hint=6)
        key = case["answer_key"]
        raw = f"the pin value is {key['value']}"
        augmented = f"{raw}, cited {key['citation']}"
        pair = bonsai_bench.score_live_reply(self.mind, case, raw, augmented)
        self.assertFalse(pair["model_only"]["passed"])
        self.assertTrue(pair["model_only"]["metrics"]["value"])
        self.assertFalse(pair["model_only"]["metrics"]["citation"])
        self.assertTrue(pair["augmented"]["passed"])

    # ── N4 ───────────────────────────────────────────────────────────────
    def test_n4_horizon_pair_scales_the_story_not_the_keys(self):
        pair = bonsai_bench.n4_horizon_pair(2, index=0)
        self.assertEqual(pair["answer_key"]["type"], "pair_equal")
        self.assertGreater(len(pair["long"]["turns"]),
                           len(pair["short"]["turns"]))
        self.assertEqual(pair["short"]["answer_key"]["value"],
                         pair["long"]["answer_key"]["value"],
                         "the needle must be identical at both horizons")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
