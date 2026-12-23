"""Adapter regressions over the exact frozen manifest, without reader inference."""

import json
import unittest

import regression_adapter as adapter
from run_baselines import argument_diagnostics, validate_cases


MANIFEST = adapter.PROJECT / "results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json"


class RegressionAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        adapter.initialize(contract_smoke=True)
        cls.cases = adapter.load_cases(MANIFEST)

    def test_frozen_subset_and_exact_history_prefixes(self):
        validate_cases(self.cases)
        tasks = json.loads(MANIFEST.read_text(encoding="utf-8"))["tasks"]
        events_by_config = {
            f"{t['group']}__{t['case']['case_id']}__n{len(t['registry'])}__r0": t["case"]["events"]
            for t in tasks
        }
        for c in self.cases:
            public = c["query_input"]
            self.assertEqual(set(public), {"query", "query_turn_id", "tools"})
            index = int(public["query_turn_id"])
            prior = events_by_config[c["config_id"]][:index]
            self.assertEqual(c["history"], [
                {"turn_id": str(i), "role": "user", "content": e["text"]}
                for i, e in enumerate(prior) if e["kind"] == "message"
            ])
            self.assertEqual(events_by_config[c["config_id"]][index]["text"], public["query"])
            self.assertTrue(all(a["source_turn_id"] in {t["turn_id"] for t in c["history"]}
                                for a in c["gold"]["contaminants"] + (c["gold"]["updates"] or [])))

    def test_annotation_categories_exclude_correct_values(self):
        self.assertEqual({a["kind"] for c in self.cases for a in c["gold"]["contaminants"]},
                         {"third_party", "hypothetical", "superseded"})
        for c in self.cases:
            self.assertTrue(c["gold"]["contamination_eligible"])
            expected = c["gold"]["native_reference"]["gold"]
            for label in c["gold"]["contaminants"]:
                self.assertNotEqual(label["value"], expected[label["path"][0]])
        case = next(c for c in self.cases if c["gold"]["updates"])
        update = case["gold"]["updates"][0]
        call = {"tool": update["tool"], "arguments": {update["path"][0]: update["value"]}}
        self.assertEqual(argument_diagnostics(case["gold"], [call])["valid_update_hits"], 1)

    def test_same_reader_request_except_context_and_native_scorer(self):
        case = self.cases[0]
        q = case["query_input"]
        full = adapter.predict(q, case["history"], "Full-history")
        rag = adapter.predict(q, case["history"][:1], "RAG-BGE")
        full_request = full["reader_request"]
        rag_request = rag["reader_request"]
        self.assertEqual({k: v for k, v in full_request.items() if k != "messages"},
                         {k: v for k, v in rag_request.items() if k != "messages"})
        self.assertEqual(full_request["messages"][0], rag_request["messages"][0])
        full_input = json.loads(full_request["messages"][1]["content"])
        rag_input = json.loads(rag_request["messages"][1]["content"])
        self.assertEqual(set(full_input), {"query", "tools", "memory_context"})
        self.assertEqual(full_input.pop("memory_context"), [t["content"] for t in case["history"]])
        self.assertEqual(rag_input.pop("memory_context"), [case["history"][0]["content"]])
        self.assertEqual(full_input, rag_input)
        self.assertEqual(adapter.score(case, full)["strict_success"], 0)
        self.assertIsNone(full["reader_input_tokens"])
        ref = case["gold"]["native_reference"]
        response = {"tool": ref["target_tool"], "arguments": ref["gold"], "action": "call", "missing_fields": []}
        self.assertEqual(adapter.score(case, {"native_response": response})["strict_success"], 1)

    def test_live_preflight_requires_archived_reference(self):
        try:
            with self.assertRaisesRegex(ValueError, "Live run blocked"):
                adapter.initialize()
        finally:
            adapter.initialize(contract_smoke=True)

    def test_prediction_rejects_current_future_and_non_user_turns(self):
        case = self.cases[0]
        query = case["query_input"]
        invalid = (
            {"turn_id": query["query_turn_id"], "role": "user", "content": "current"},
            {"turn_id": str(int(query["query_turn_id"]) + 1), "role": "user", "content": "future"},
            {"turn_id": "0", "role": "assistant", "content": "other role"},
        )
        for turn in invalid:
            with self.subTest(turn=turn), self.assertRaisesRegex(ValueError, "prior user turns"):
                adapter.predict(query, [turn], "Full-history")


if __name__ == "__main__":
    unittest.main()

