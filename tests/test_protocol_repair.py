"""P0 protocol-repair helpers for the desk lane.

Two common C1 failures are visible at the harness seam: a proposal cites a
stale revision, and an entity name sneaks into a lowercase key. Recovery is
explicit, audited, and never silently rebases or lower-cases a write. The
stale-revision helper records an actionable retry in SCRATCH; the next desk
will surface it alongside the rejection verdict.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bonsai import config, desk_compiler, desk_directives, desk_runtime, \
    mind_store  # noqa: E402
from tests.helpers import state_paths  # noqa: E402


class DeskRuntimeProtocolRepairTest(unittest.TestCase):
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

    def _stale_delta(self, base=0):
        return ('[DELTA]\n{"base_revision": "%s", "ops":'
                '[{"op":"save","key":"repair.notes","tier":"L2",'
                '"body":"re-propose after the header wins"}],'
                '"evidence":["ev:repair.note"]}\n[/DELTA]' % base)

    def _seed_evidence(self):
        mind_store.record_event(self.mind, ext_id="repair.note",
                                role="user", text="re-propose the stale note")
        mind_store.apply_commit(
            self.mind, commit_id=mind_store.new_id("d"),
            delta={"ops": [{"op": "save", "key": "revision.marker",
                            "tier": "L2", "body": "revision 1 exists"}]},
            base_revision=0,
            proposed_by="test:seed")

    def test_stale_delta_is_rejected_never_rebased(self):
        self._seed_evidence()
        before = mind_store.revision(self.mind)
        r = desk_runtime.process_reply(self.mind, self._stale_delta(),
                                       state_revision=0)
        self.assertFalse(r["delta"]["ok"])
        self.assertEqual(r["delta"]["reason"], "stale_revision")
        self.assertEqual(mind_store.revision(self.mind), before)
        self.assertEqual(mind_store.ledger_get(self.mind, "save.repair.notes"),
                         None)
        self.assertTrue(any(v["kind"] == "rejection"
                            and v["reason"] == "stale_revision"
                            for v in mind_store.recent_commit_verdicts(
                                self.mind)))

    def test_stale_delta_schedules_an_actionable_repair(self):
        self._seed_evidence()
        r = desk_runtime.process_reply(self.mind, self._stale_delta(),
                                       state_revision=0)
        repair = r["stale_repair"]
        current = mind_store.revision(self.mind)
        self.assertEqual(repair["ok"], True)
        self.assertEqual(repair["attempted_base_revision"], 0)
        self.assertEqual(repair["base_revision"], current)
        self.assertEqual(repair["ops_count"], 1)
        self.assertEqual(repair["evidence_count"], 1)
        self.assertIn(f"base_revision={current}", repair["instruction"])
        with mind_store._Conn(self.mind) as con:
            persisted = con.execute(
                "SELECT value FROM scratch WHERE key=?",
                (desk_runtime._STALE_DELTA_REPAIR_KEY,)).fetchone()["value"]
        self.assertEqual(persisted, repair["instruction"])

    def test_stale_repair_surfaces_in_the_next_desk_scratch(self):
        self._seed_evidence()
        desk_runtime.process_reply(self.mind, self._stale_delta(),
                                   state_revision=0)
        current = mind_store.revision(self.mind)
        built = desk_runtime.build_request(self.mind, "task", "continue here",
                                           window=8192, mode="v1")
        scratch = built["desk"]["sections"].get("SCRATCH", "")
        self.assertIn("re-propose the rejected delta", scratch)
        self.assertIn(f"base_revision={current}", scratch)


    def test_uppercase_entity_keys_are_pinned_for_repair_then_audit(self):
        mind_store.record_event(self.mind, ext_id="auth.note",
                                role="user", text="a note with evidence")
        r = desk_runtime.process_reply(
            self.mind,
            "[DIRECTIVES]\nPIN Lumen KIND fact VALUE 9\n[/DIRECTIVES]",
            state_revision=mind_store.revision(self.mind))
        row = r["directives"][0]
        self.assertTrue(row["ok"], row)
        self.assertEqual(mind_store.ledger_get(self.mind, "save.lumen"),
                         None)
        pins = mind_store.get_pins(self.mind)
        self.assertEqual([p["key"] for p in pins], ["lumen"])
        self.assertEqual(pins[0]["value"], "9")
        self.assertEqual(r["key_repair"]["ok"], True)
        self.assertEqual(r["key_repair"]["changed"], 1)
        with mind_store._Conn(self.mind) as con:
            persisted = con.execute(
                "SELECT value FROM scratch WHERE key=?",
                (desk_runtime._UPPERCASE_KEY_REPAIR_KEY,)).fetchone()["value"]
        self.assertIn("Lumen→lumen", persisted)

    def test_uppercase_delta_keys_are_normalized_not_silently_fixed(self):
        r = desk_runtime.process_reply(
            self.mind,
            '[DELTA]\n{"base_revision":"0","ops":[{"op":"save","key":'
            '"AuthService.engine","tier":"L2","body":"x"}]}\n[/DELTA]',
            state_revision=0)
        self.assertTrue(r["delta"]["ok"], r["delta"])
        self.assertTrue(any(v["code"] == "bad_key_case"
                            for v in r["parse"]["violations"]))
        self.assertEqual(mind_store.ledger_get(
            self.mind, "save.authservice.engine")["value"], "x")
        self.assertEqual(r["key_repair"]["changed"], 1)

    def test_uppercase_delta_rejection_is_visible_not_hidden(self):
        p = desk_directives.parse_reply(
            '[DELTA]\n{"base_revision":"0","ops":[{"op":"save","key":"Bad",'
            '"tier":"L2","body":"x"}]}\n[/DELTA]')
        self.assertFalse(p.strict_ok)
        self.assertTrue(any(v["code"] == "bad_key_case"
                            for v in p.violations))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
