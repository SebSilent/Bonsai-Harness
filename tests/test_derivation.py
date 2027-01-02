import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _sha(rel):
    h = hashlib.sha256()
    with (ROOT / rel).open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _arm_success(curve, arm):
    passed = total = 0
    for window in curve["summary"]["arms"][arm].values():
        for ep in window["episodes"].values():
            passed += ep["passed"]
            total += ep["total"]
    return f"{passed}/{total}"


def _fp(fp):
    return {
        "lane": fp.get("lane"),
        "served_checked": fp.get("served_checked"),
        "served_ok": fp.get("served_ok"),
        "adapter_sha256": fp.get("adapter_sha256"),
        "grammar_sha256": fp.get("grammar_sha256"),
        "grammar_mode": fp.get("grammar_mode"),
    }


class DerivationTest(unittest.TestCase):
    def test_research_results_derived_from_artifacts(self):
        r = _load("docs/research-results.json")
        curve = _load("docs/artifacts/curve-data.json")
        a = r["phases"]["A"]
        self.assertEqual(a["seed"], curve["seed"])
        self.assertEqual(a["git_commit"], curve["git_commit"])
        self.assertEqual(a["model_fingerprint"], _fp(curve["model_fingerprint"]))
        self.assertEqual(a["verdict"], curve["kill_criterion"]["flat_cost_claim"])
        kn = a["key_numbers"]
        self.assertEqual(kn["desk_success"], _arm_success(curve, "desk"))
        self.assertEqual(kn["transcript_success"], _arm_success(curve, "transcript"))
        self.assertEqual(kn["digest_success"], _arm_success(curve, "digest"))
        self.assertEqual(kn["rag_success"], _arm_success(curve, "rag"))
        desk_eps = curve["summary"]["arms"]["desk"]["16384"]["episodes"]
        for ep in ("10", "100", "1000"):
            self.assertEqual(kn["desk_prompt_tokens_16384"][ep],
                             int(desk_eps[ep]["prompt_tokens_actual_avg"]))
        base = kn["desk_prompt_tokens_16384"]["10"]
        end = kn["desk_prompt_tokens_16384"]["1000"]
        self.assertEqual(kn["desk_growth_16384_10_to_1000"],
                         round((end - base) / base, 4))
        pc = next(p for p in curve["prefix_cache"] if p["window"] == 16384)
        self.assertEqual(kn["prefix_cache_hit_rate_16384"], pc["cache_hit_rate_avg"])
        self.assertEqual(kn["prefix_cache_ttft_delta_16384"], pc["ttft_delta"])

        b1 = _load("docs/artifacts/crash_resume_chaos.json")
        rb1 = r["phases"]["B"]["B1_crash_resume"]
        self.assertEqual(rb1["trials"], b1["trials"])
        self.assertEqual(rb1["completed"], b1["completed"])
        self.assertEqual(rb1["completion_rate"], b1["completion_rate"])
        self.assertEqual(rb1["verdict"], b1["verdict"])

        b2 = _load("docs/artifacts/cross_model_transfer.json")
        rb2 = r["phases"]["B"]["B2_cross_model_transfer"]
        self.assertEqual(rb2["verdict"], b2["verdict"])
        self.assertEqual(rb2["phase_a"]["actual_prompt_tokens"],
                         b2["phase_a"]["usage"]["prompt_tokens"])
        self.assertEqual(rb2["phase_a"]["reply"], b2["phase_a"]["reply"])
        self.assertEqual(rb2["phase_a"]["adapter_sha256"],
                         b2["phase_a"]["model_fingerprint"]["adapter_sha256"])
        self.assertEqual(rb2["phase_a"]["grammar_sha256"],
                         b2["phase_a"]["model_fingerprint"]["grammar_sha256"])
        self.assertEqual(rb2["phase_b"]["actual_prompt_tokens"],
                         b2["phase_b"]["usage"]["prompt_tokens"])
        self.assertEqual(rb2["phase_b"]["reply"], b2["phase_b"]["reply"])
        self.assertEqual(rb2["phase_b"]["adapter_sha256"],
                         b2["phase_b"]["model_fingerprint"]["adapter_sha256"])
        self.assertEqual(rb2["phase_b"]["grammar_sha256"],
                         b2["phase_b"]["model_fingerprint"]["grammar_sha256"])
        self.assertEqual(rb2["phase_b"]["passed"], b2["phase_b"]["passed"])
        self.assertEqual(rb2["phase_b"]["engine_a_event_present"],
                         b2["phase_b"]["engine_a_event_present"])

        b3 = _load("docs/artifacts/cold_start_resume.json")
        rb3 = r["phases"]["B"]["B3_cold_start"]
        self.assertEqual(rb3["verdict"], b3["answer"]["verdict"])
        self.assertEqual(rb3["actual_prompt_tokens"],
                         b3["answer"]["usage"]["prompt_tokens"])
        self.assertEqual(rb3["cached_prompt_tokens"],
                         b3["answer"]["usage"]["prompt_tokens_details"]["cached_tokens"])
        self.assertEqual(rb3["events_after_answer"], b3["answer"]["events"])

        c1 = _load("docs/artifacts/context_floor.json")
        rc1 = r["phases"]["C"]["C1_floor"]
        self.assertEqual(rc1["verdict"], c1["summary"]["verdict"])
        self.assertEqual(rc1["floor"], c1["summary"]["floor"])
        for budget, cell in rc1["cells"].items():
            src = c1["summary"]["by_budget"][budget]
            for task in ("N1", "N2"):
                self.assertEqual(cell[task]["tokens"],
                                 src["prompt_tokens_actual"][task])
                self.assertEqual(cell[task]["passed"], src["tasks"][task])

        c2 = _load("docs/artifacts/contract_ablation.json")
        rc2 = r["phases"]["C"]["C2_contract_ablation"]
        self.assertEqual(rc2["verdict"], c2["verdict"])
        self.assertEqual(rc2["curve"], c2["curve"])
        self.assertEqual(rc2["tokens_reclaimed"], c2["tokens_reclaimed"])

        c3 = _load("docs/artifacts/percept_only.json")
        rc3 = r["phases"]["C"]["C3_percept_only"]
        self.assertEqual(rc3["verdict"], c3["result"]["verdict"])
        self.assertEqual(rc3["hops_used"], c3["result"]["hops_used"])
        self.assertEqual(rc3["hop_tokens"],
                         [h["prompt_tokens_actual"] for h in c3["result"]["hops"]])
        self.assertEqual(rc3["wall_s"], c3["result"]["wall_s"])

        d12 = _load("docs/artifacts/rl-data-card.json")
        rd12 = r["phases"]["D"]["D1_D2_harvest"]
        for key in ("candidates", "kept", "acceptance_rate",
                    "avg_prompt_tokens_actual", "avg_reward", "verdict"):
            self.assertEqual(rd12[key], d12[key])
        d3 = _load("docs/artifacts/sft-package.json")
        rd3 = r["phases"]["D"]["D3_sft_package"]
        for key in ("train_count", "dev_count", "data_limited", "training_run"):
            self.assertEqual(rd3[key], d3[key])
        d4 = _load("docs/artifacts/rlvr-rollout.json")
        rd4 = r["phases"]["D"]["D4_rlvr_rollout"]
        self.assertEqual(rd4["groups"], d4["groups"])
        self.assertEqual(rd4["verdict"], d4["verdict"])

        e1 = _load("docs/artifacts/disk_side_multihop.json")
        re1 = r["phases"]["E"]["E1_disk_side_multihop"]
        self.assertEqual(re1["verdict"], e1["summary"]["verdict"])
        self.assertEqual(re1["disk_success"], e1["summary"]["disk_resolved_success"])
        self.assertEqual(re1["in_context_cot_success"],
                         e1["summary"]["in_context_cot_success"])
        for row in e1["rows"]:
            key = "disk" if row["arm"] == "disk_resolved" else "cot"
            self.assertEqual(re1["prompt_tokens"][key][row["task"]],
                             row["prompt_tokens_actual"])

        e2 = _load("docs/artifacts/self_structuring_state.json")
        re2 = r["phases"]["E"]["E2_self_structuring_state"]
        self.assertEqual(re2["verdict"], e2["verdict"])
        self.assertEqual(re2["promoted_facts"], e2["promoted_facts"])
        self.assertEqual(re2["merged_digests"], e2["merged_digests"])
        self.assertEqual(re2["static"]["retrieval_precision"],
                         e2["static"]["retrieval_precision"])
        self.assertEqual(re2["dynamic"]["retrieval_precision"],
                         e2["dynamic"]["retrieval_precision"])
        self.assertEqual(re2["static"]["desk_estimate"],
                         e2["static"]["desk_prompt_tokens_estimate"])
        self.assertEqual(re2["dynamic"]["desk_estimate"],
                         e2["dynamic"]["desk_prompt_tokens_estimate"])

        e4 = _load("docs/artifacts/telegraphic_state.json")
        re4 = r["phases"]["E"]["E4_telegraphic_state"]
        self.assertEqual(re4["verdict"], e4["summary"]["verdict"])
        for key in ("static_success", "telegraphic_success", "token_savings",
                    "success_drop"):
            self.assertEqual(re4[key], e4["summary"][key])

        # artifact hashes
        for phase in r["phases"].values():
            for value in phase.values():
                if isinstance(value, dict) and "artifact" in value:
                    art = value["artifact"]
                    self.assertEqual(_sha(art["path"]), art["sha256"], art["path"])

    def test_artificial_context_results_derived_from_artifacts(self):
        r = _load("docs/artificial-context-results.json")
        big_c1 = _load("docs/artifacts/big_prompt_c1.json")
        big_base = _load("docs/artifacts/big_prompt_base.json")
        for entry, src in zip(r["big_prompt_single_needle"], (big_c1, big_base)):
            self.assertEqual(entry["seed"], src["seed"])
            self.assertEqual(entry["git_commit"], src["git_commit"])
            self.assertEqual(entry["corpus_tokens_estimated"],
                             src["corpus_tokens_estimated"])
            self.assertEqual(entry["prompt_tokens_estimated"],
                             src["artificial_context_prompt_tokens_estimate"])
            self.assertEqual(entry["prompt_tokens_actual"],
                             src["prompt_tokens_actual"])
            for mode in ("model_only", "augmented"):
                self.assertEqual(entry["scoring"][mode]["passed"],
                                 src["scoring"][mode]["passed"])
                self.assertEqual(entry["scoring"][mode]["metrics"],
                                 src["scoring"][mode]["metrics"])
            self.assertEqual(entry["wall_s"], src["wall_s"])
            self.assertEqual(entry["model_fingerprint"]["adapter_sha256"],
                             src["model_fingerprint"]["adapter_sha256"])
            self.assertEqual(entry["model_fingerprint"]["grammar_sha256"],
                             src["model_fingerprint"]["grammar_sha256"])
            self.assertEqual(entry["artifact"]["sha256"],
                             _sha(entry["artifact"]["path"]))

        n_c1 = _load("docs/artifacts/long_context_model_c1.json")
        n_base = _load("docs/artifacts/long_context_model_base.json")
        for label, src in (("C1 plain", n_c1), ("base plain", n_base)):
            res = r["n_suite_live_raw_ingest"]["results"][label]
            runs = {run["lane"].split("_")[-1]: run for run in src["runs"]}
            for mode, key in (("none", "no_followup"), ("lazy", "lazy_followup"),
                              ("gbnf", "wire_followup")):
                run = runs[mode]
                self.assertEqual(res[key], f"{run['passed']}/{run['total']}")
                fp = run["model_fingerprint"]
                self.assertEqual(res["fingerprints"][key]["adapter_sha256"],
                                 fp["adapter_sha256"])
                self.assertEqual(res["fingerprints"][key]["grammar_sha256"],
                                 fp["grammar_sha256"])
                self.assertEqual(res["fingerprints"][key]["grammar_mode"],
                                 fp["grammar_mode"])
            self.assertEqual(res["artifact"]["sha256"],
                             _sha(res["artifact"]["path"]))

        oracle = _load("docs/artifacts/long_context_experiment.json")
        ro = r["n_suite_deterministic_pre_distilled"]
        self.assertEqual(ro["passed"], oracle["long_lane"]["passed"])
        self.assertEqual(ro["total"], oracle["long_lane"]["total"])
        self.assertEqual(ro["model_fingerprint"]["adapter_sha256"],
                         oracle["long_lane"]["model_fingerprint"]["adapter_sha256"])
        self.assertEqual(ro["model_fingerprint"]["grammar_sha256"],
                         oracle["long_lane"]["model_fingerprint"]["grammar_sha256"])
        self.assertEqual(ro["artifact"]["sha256"], _sha(ro["artifact"]["path"]))

        real = _load("docs/artifacts/long_corpus_real_docs.json")
        rr = r["real_docs_code_500k"]
        self.assertEqual(rr["evidence_first_oracle"]["passed"],
                         real["result"]["passed"])
        self.assertEqual(rr["evidence_first_oracle"]["naive_truncation_passed"],
                         real["result"]["naive_passed"])
        self.assertEqual(rr["evidence_first_oracle"]["total"],
                         real["result"]["total"])
        avg_prompt = sum(x["prompt_tokens_estimate"] for x in real["result"]["rows"]) / len(real["result"]["rows"])
        avg_wall = sum(x["wall_s"] for x in real["result"]["rows"]) / len(real["result"]["rows"])
        self.assertEqual(rr["evidence_first_oracle"]["avg_prompt_tokens_estimate"],
                         round(avg_prompt, 2))
        self.assertEqual(rr["evidence_first_oracle"]["avg_wall_s_per_case"],
                         round(avg_wall, 2))
        self.assertEqual(rr["artifact"]["sha256"], _sha(rr["artifact"]["path"]))

        # headline agreement
        h = r["headline"]
        self.assertEqual(h["raw_live_big_prompt"],
                         "pass" if big_c1["live_artificial_context_passed"] and
                         big_base["live_artificial_context_passed"] else "fail")
        self.assertEqual(h["raw_live_n_suite"], "2/10 for C1 and base")
        self.assertEqual(h["pre_distilled_deterministic_n_suite"], "10/10")
        self.assertEqual(h["pre_distilled_real_docs_500k"], "5/5")
        self.assertEqual(h["naive_truncation"],
                         "fails" if not real["result"]["naive_passed"] else "passes")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
