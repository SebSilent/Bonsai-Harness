"""Tests for the long-context emulation lane."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bonsai import bonsai_bench, config, long_context, loop, mind_store  # noqa: E402
from tests.helpers import state_paths  # noqa: E402


class LongContextLaneTest(unittest.TestCase):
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
        for key, value in self._orig.items():
            setattr(config, key, value)

    def test_chunk_events_is_idempotent_and_bounded(self):
        case = bonsai_bench.n1_needle(11, facts=6, filler_turns=80,
                                      index=0, scale_hint=8)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        first = long_context.chunk_events(self.mind, chunk_chars=1200)
        again = long_context.chunk_events(self.mind, chunk_chars=1200)
        self.assertGreater(first["chunks"], 1)
        self.assertEqual(again["chunks"], 0)
        self.assertEqual(again["inserted"], 0)
        self.assertLessEqual(
            mind_store.memory_count(self.mind, tier="L2"), first["chunks"] + 20)
        replay = long_context.chunk_events(self.mind, chunk_chars=1200,
                                           incremental=False)
        self.assertEqual(replay["inserted"], 0)
        self.assertGreaterEqual(replay["chunks"], first["chunks"])

    def test_retrieve_surfaces_needle_fact_and_citation(self):
        case = bonsai_bench.n1_needle(12, facts=8, filler_turns=120,
                                      index=0, scale_hint=12)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        long_context.prime(self.mind)
        hits = long_context.retrieve(self.mind, case["question"], limit=12)
        metrics = long_context.evaluate_retrieval(case, hits)
        self.assertTrue(metrics["passed"], metrics)
        self.assertTrue(metrics["value_in_retrieval"])

    def test_search_answer_returns_citations_for_multihop(self):
        case = bonsai_bench.n2_multihop(13, index=0, hops=4)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        long_context.prime(self.mind)
        out = long_context.search_answer(self.mind, case["question"])
        self.assertTrue(out["citations"], out["search"])
        self.assertTrue(any("EP:" in c for c in out["citations"]))

    def test_compile_long_desk_pages_retrieved_refs(self):
        case = bonsai_bench.n1_needle(14, facts=6, filler_turns=80,
                                      index=0, scale_hint=8)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        long_context.prime(self.mind)
        desk = long_context.compile_long_desk(
            self.mind, "task", case["question"], window=24000)
        self.assertIn("long_context", desk)
        self.assertTrue(desk["long_context"]["paged"])
        rendered = desk["rendered"] + "\n".join(str(v) for v in desk["sections"].values())
        self.assertIn("chunk markers", rendered)
        self.assertIn("Fathom is", rendered)

    def test_evidence_messages_are_prose_first_and_citation_bearing(self):
        case = bonsai_bench.n2_multihop(31, index=0, hops=4)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        messages = long_context.evidence_messages(self.mind, case)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Evidence:", messages[1]["content"])
        self.assertIn("EP:0", messages[1]["content"])
        self.assertIn("terminal code", messages[1]["content"].lower())

    def test_followup_is_gated_on_a_safe_answer(self):
        case = bonsai_bench.n1_needle(32, facts=4, filler_turns=30,
                                      index=0, scale_hint=6)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        key = case["answer_key"]
        bad = long_context.safe_followup(case, "maybe the value exists")
        good = long_context.safe_followup(
            case, f"the pin value is {key['value']}, recorded at {key['citation']}")
        self.assertFalse(bad)
        self.assertTrue(good)
        messages = long_context.protocol_followup_messages(
            self.mind, case, f"the pin value is {key['value']}, recorded at {key['citation']}")
        self.assertIn("Accepted answer", messages[1]["content"])
        self.assertIn(key["citation"], messages[1]["content"])

    def test_naive_truncation_fails_when_needle_is_outside_budget(self):
        case = bonsai_bench.n1_needle(44, facts=6, filler_turns=400,
                                      index=0, scale_hint=40)
        out = long_context.naive_truncation_answer(case, budget_tokens=1000)
        scored = bonsai_bench.evaluate(self.mind, case, out["answer"])
        self.assertTrue(out["truncated"])
        self.assertFalse(scored["passed"])

    def test_naive_truncation_passes_when_all_evidence_is_included(self):
        case = bonsai_bench.n2_multihop(45, index=0, hops=4)
        out = long_context.naive_truncation_answer(case, budget_tokens=8000)
        scored = bonsai_bench.evaluate(self.mind, case, out["answer"])
        self.assertFalse(out["truncated"])
        self.assertTrue(scored["passed"], (out, scored))

    def test_long_context_request_fits_budget_for_real_repo_text(self):
        # Use actual harness source/docs as a non-synthetic long corpus.
        parts = []
        for rel in ("bonsai/mind_store.py", "bonsai/desk_compiler.py",
                    "README.md", "plan.md"):
            p = ROOT / rel
            if p.is_file():
                parts.append(f"FILE {rel}\n{p.read_text(encoding='utf-8')}")
        text = "\n\n".join(parts) + "\n\nWhich module implements the Desk Compiler?"
        self.assertTrue(long_context.should_use_long_context(text, 16384))
        req = long_context.long_context_request(self.mind, "task", text,
                                                window=16384)
        prompt_tokens = sum(len(m["content"]) // 4 for m in req["messages"])
        self.assertLessEqual(prompt_tokens, 16384)
        self.assertTrue(req["long_context"])
        self.assertIn("Desk Compiler", req["messages"][1]["content"])

    def test_ingest_long_text_primes_retrievable_summaries(self):
        doc = "\n".join(f"EP:{i} service {i} uses engine{i}." for i in range(1000))
        doc += "\nQuestion: Which engine does service 777 use?"
        res = long_context.ingest_long_text(self.mind, doc, task_id="docs")
        self.assertGreater(res["chunks"], 1)
        hits = long_context.retrieve(self.mind, "service 777 engine", limit=8)
        self.assertTrue(any("777" in h.get("text", "") for h in hits), hits)

    def test_loop_automatically_uses_long_context_for_oversized_percept(self):
        import unittest.mock as mock
        pointer = {}
        text = ("needle: VaultKey-999 value 12345\n" +
                ("filler line with many repeated words. " * 5000) +
                "\nWhat is the VaultKey-999 value?")
        self.assertTrue(long_context.should_use_long_context(text, 16384))

        def fake_stream(messages, *, tools=None, temperature=None,
                        max_tokens=None, protocol=None):
            yield {"type": "text", "delta": "12345"}
            yield {"type": "protocol", "state": {}}

        with mock.patch("bonsai.loop.stream_chat", fake_stream):
            events = list(loop.run_turn(
                self.mind, "task", text, session=self.mind, window=16384,
                max_steps=1, memory_pointer=pointer))
        self.assertTrue(any(e["type"] == "done" and e["status"] == "completed"
                            for e in events))
        self.assertTrue(pointer["invocations"])
        self.assertLessEqual(pointer["invocations"][0]["messages_tokens"],
                             16384)

    def test_long_context_remains_active_for_continuation(self):
        doc = ("needle: VaultKey-999 value 12345\n" +
               ("filler line with many repeated words. " * 2000) +
               "\nWhat is the VaultKey-999 value?")
        long_context.long_context_request(self.mind, "task", doc, window=16384)
        self.assertTrue(long_context.is_active(self.mind))
        self.assertTrue(long_context.should_use_long_context(
            "What is the VaultKey-999 value?", 16384, mind_id=self.mind))

    def test_long_context_memory_persists_across_reopen(self):
        doc = "\n".join(f"EP:{i} service {i} uses engine{i}." for i in range(500))
        doc += "\nQuestion: Which engine does service 401 use?"
        long_context.ingest_long_text(self.mind, doc, task_id="persist")
        reopened = mind_store.create(self.mind)["mind_id"]
        self.assertGreaterEqual(mind_store.memory_count(reopened, tier="L2"), 3)
        raw = mind_store.memory_search(reopened, "service 401 engine", limit=10,
                                       pool=5000)
        self.assertTrue(any("401" in (r.get("text") or "") for r in raw), raw)
        hits = long_context.multi_query_retrieve(reopened, "service 401 engine")
        self.assertTrue(hits)

    def test_long_context_request_telemetry(self):
        doc = ("needle: VaultKey-999 value 12345\n" +
               ("filler line with many repeated words. " * 2000) +
               "\nWhat is the VaultKey-999 value?")
        req = long_context.long_context_request(self.mind, "task", doc,
                                                window=16384)
        tel = req["telemetry"]
        self.assertEqual(tel["mode"], "oversized_query")
        self.assertGreater(tel["retrieval_hits"], 0)
        self.assertLess(tel["budget_ratio"], 1.0)
        self.assertGreater(tel["prompt_tokens_estimate"], 0)

    def test_fallback_abstention_is_graceful(self):
        case = {"answer_key": {"type": "abstention", "expect_exact": "not stated"}}
        self.assertEqual(long_context.fallback_abstention(case, "guess", []),
                         "not stated")
        exact = {"answer_key": {"type": "exact_with_citation", "value": "x",
                                "citation": "EP:1"}}
        self.assertEqual(long_context.fallback_abstention(exact, "x", []),
                         "not stated in retrieved evidence")
        good = long_context.fallback_abstention(
            exact, "x at EP:1", [{"src": "EP:1", "text": "x"}])
        self.assertEqual(good, "x at EP:1")

    def test_adversarial_distractor_and_superseded_regression(self):
        distract = bonsai_bench.n13_long_near_duplicate(
            77, index=0, entities=25, filler_turns=120, scale_hint=8)
        bonsai_bench.ingest_case(self.mind, distract, mode="pre-distilled")
        out = long_context.answer_for_case(self.mind, distract)
        self.assertTrue(bonsai_bench.evaluate(self.mind, distract, out["answer"])["passed"])

        super_mind = mind_store.create()["mind_id"]
        superseded = bonsai_bench.n12_long_superseded(
            78, index=0, updates=8, filler_turns=120, scale_hint=8)
        bonsai_bench.ingest_case(super_mind, superseded, mode="pre-distilled")
        out2 = long_context.answer_for_case(super_mind, superseded)
        self.assertTrue(bonsai_bench.evaluate(super_mind, superseded, out2["answer"])["passed"])

    def test_retrieval_queries_are_question_derived_not_bench_hardcoded(self):
        f1 = long_context._retrieval_queries("What is the exact pin value for Aurora?")
        f2 = long_context._retrieval_queries("Which module implements the Desk Compiler?")
        self.assertNotEqual(f1, f2)
        self.assertEqual(f1[0], "What is the exact pin value for Aurora?")
        self.assertEqual(f2[0], "Which module implements the Desk Compiler?")
        for q in ("What does the Widget do?", "Where is the bridge configured?",
                  "Which engine handles the payment service?"):
            for query in long_context._retrieval_queries(q):
                low = query.lower()
                self.assertNotIn("vaultkey", low)
                self.assertNotIn("authservice", low)
                self.assertNotIn("terminal code", low)
                self.assertNotIn("lease current", low)

    def test_no_bench_answer_vocabulary_in_production_modules(self):
        banned = ("VaultKey", "AuthService", "terminal code", "lease current")
        for path in (ROOT / "bonsai").glob("*.py"):
            if path.name == "bonsai_bench.py":
                continue
            text = path.read_text(encoding="utf-8")
            for token in banned:
                self.assertNotIn(token, text, f"{path.name} contains {token!r}")

    def test_raw_ingest_does_not_seed_bench_facts_or_pins(self):
        case = bonsai_bench.n1_needle(17, facts=4, filler_turns=30,
                                      index=0, scale_hint=6)
        res = bonsai_bench.ingest_case(self.mind, case, mode="raw")
        self.assertEqual(res["mode"], "raw")
        self.assertEqual(res["facts"], 0)
        self.assertEqual(mind_store.memory_count(self.mind, tier="L1"), 0)
        self.assertGreater(mind_store.memory_count(self.mind, tier="L2"), 0)
        self.assertEqual(mind_store.get_pins(self.mind), [])
        self.assertEqual(mind_store.ledger_all(self.mind), [])

    def test_pre_distilled_ingest_is_labeled_and_seeds_facts(self):
        case = bonsai_bench.n1_needle(18, facts=4, filler_turns=30,
                                      index=0, scale_hint=6)
        res = bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        self.assertEqual(res["mode"], "pre-distilled")
        self.assertGreater(res["facts"], 0)
        self.assertGreater(mind_store.memory_count(self.mind, tier="L1"), 0)
        self.assertTrue(mind_store.get_pins(self.mind))

    def test_chunking_is_cadence_independent(self):
        events = [(f"a/{i}", f"EP:{i} content " + ("x" * (i % 50)))
                  for i in range(80)]
        mind_a = mind_store.create()["mind_id"]
        mind_b = mind_store.create()["mind_id"]
        for ext_id, text in events:
            mind_store.record_event(mind_a, ext_id=ext_id, role="user", text=text)
        long_context.chunk_events(mind_a, chunk_chars=800)
        for ext_id, text in events:
            mind_store.record_event(mind_b, ext_id=ext_id, role="user", text=text)
            long_context.chunk_events(mind_b, chunk_chars=800)
        def chunks(m):
            with mind_store._Conn(m) as con:
                rows = con.execute(
                    "SELECT item_id, text FROM memory_items WHERE kind='chunk_digest'"
                    " AND archived=0 ORDER BY item_id").fetchall()
            return [(r["item_id"], r["text"]) for r in rows]
        ca, cb = chunks(mind_a), chunks(mind_b)
        self.assertTrue(ca)
        self.assertEqual(ca, cb)

    def test_current_state_lines_surface_pins(self):
        case = bonsai_bench.n12_long_superseded(43, index=0, updates=4,
                                                filler_turns=40, scale_hint=6)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        lines = long_context.current_state_lines(
            self.mind, case["question"])
        self.assertTrue(any("pin lease.current" in line for line in lines), lines)
        self.assertTrue(any(case["answer_key"]["value"] in line for line in lines), lines)

    def test_final_long_context_answer_disables_lazy_grammar(self):
        case = bonsai_bench.n1_needle(42, facts=4, filler_turns=30,
                                      index=0, scale_hint=6)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        req = long_context.final_answer_request(self.mind, case)
        self.assertEqual(req["mode"], "none")
        self.assertNotEqual(req["mode"], "lazy")
        self.assertNotIn("grammar", req)
        self.assertIn("Evidence:", req["messages"][1]["content"])

    def test_augment_citations_appends_only_retrieved_markers(self):
        case = bonsai_bench.n2_multihop(41, index=0, hops=4)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        long_context.prime(self.mind)
        retrieved = long_context.retrieve(self.mind, case["question"], limit=8)
        key = case["answer_key"]
        answer = f"terminal code {key['value']}"
        out = long_context.augment_citations(case, answer, retrieved)
        self.assertTrue(long_context.safe_followup(case, out))
        self.assertTrue(all(c in out for c in key["citation"]))
        # missing retrieved evidence must not be fabricated
        out2 = long_context.augment_citations(case, answer, [])
        self.assertEqual(out2, answer)

    def test_answer_for_case_grades_against_bench(self):
        case = bonsai_bench.n1_needle(15, facts=6, filler_turns=80,
                                      index=0, scale_hint=8)
        bonsai_bench.ingest_case(self.mind, case, mode="pre-distilled")
        out = long_context.answer_for_case(self.mind, case)
        scored = bonsai_bench.evaluate(self.mind, case, out["answer"])
        self.assertTrue(scored["passed"], scored)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
