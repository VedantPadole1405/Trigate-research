"""Trace TriGate-SLM v3 on the 25-case diagnostic with the local TriGate gates."""

import argparse
import asyncio
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[1] / "trigate_mcp_impl"
PACKAGE = "_trigate_frozen_reconstruction"
MODULES = (
    "slm_backend", "slm_encoders", "slm_extractor", "slm_memory",
    "slm_retrieval", "slm_schema_binding",
)
PROBE = "Retrieve my current travel booking details for the mock tool."
BASE_TIME = 1_800_000_000
TRAVEL_SCHEMA = {
    "name": "plan_trip",
    "description": "Plan travel, flights and hotel accommodation for a trip.",
    "inputSchema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "destination": {"type": "string", "description": "Trip destination city or place"},
            "budget_usd": {"type": "number", "minimum": 0, "description": "Trip budget in US dollars"},
            "hotel": {"type": "string", "description": "Hotel or lodging name"},
            "travelers": {"type": "integer", "minimum": 1, "description": "Number of travelers"},
            "departure_day": {
                "type": "string",
                "description": "Day of the week for departure",
                "enum": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            },
        },
    },
}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_backend(archive, directory):
    # Import the archive's six unmodified modules under a private package name.
    # The normal core/gates/memory imports resolve against the installed project.
    with ZipFile(archive) as source:
        for name in MODULES:
            filename = f"{name}.py"
            (directory / filename).write_bytes(source.read(f"evaluation/phase2/{filename}"))
    package = ModuleType(PACKAGE)
    package.__path__ = [str(directory)]
    sys.modules[PACKAGE] = package
    return import_module(f"{PACKAGE}.slm_backend")


def binding_row(binding):
    return {
        "tool": binding.tool.name, "field": binding.field.name,
        "memory_key": binding.key, "value": binding.value, "quote": binding.quote,
        "domain": binding.domain, "entity": binding.entity, "score": binding.score,
        "start": binding.start, "end": binding.end, "evidence": binding.evidence,
    }


class Trace:
    def __init__(self, backend, turn_ids, missing):
        self.backend = backend
        self.turn_ids = turn_ids
        self.missing = missing
        self.turn_id = None
        self.clauses = []
        self.prior = None
        self.batches = []
        self.ig = []
        self.fg = []
        self.og = []
        self.delivery = []
        self.candidate_ids = {}
        self.errors = []
        mem = backend.memory
        extract = import_module(f"{PACKAGE}.slm_extractor")
        self.handlers = {
            extract.split_clauses.__code__: self.split,
            backend.enc.nli.__func__.__code__: self.nli,
            backend.enc.entities.__func__.__code__: self.ner,
            backend.extractor.spans.__func__.__code__: self.spans,
            backend.binder.bind.__func__.__code__: self.bind,
            backend.extractor._anaphoric.__func__.__code__: self.anaphoric,
            backend.extractor.extract.__func__.__code__: self.extraction,
            mem.engine.ig.decide.__func__.__code__: self.admission,
            mem.engine._apply_fg.__func__.__code__: self.forgetting,
            mem.engine.og.resolve.__func__.__code__: self.output,
            backend.retrieval.retrieve.__func__.__code__: self.retrieval,
        }

    def __call__(self, frame, event, result):
        if event == "return" and frame.f_code in self.handlers and result is not None:
            self.observe(frame, result)
        elif event == "return" and frame.f_code == self.backend.memory.engine._apply_fg.__func__.__code__:
            self.observe(frame, result)

    def observe(self, frame, result):
        try:
            self.handlers[frame.f_code](frame.f_locals, result)
        except Exception as exc:
            self.errors.append(f"{frame.f_code.co_name}: {exc!r}")

    def record(self, memory):
        if memory is None:
            return None
        turn_id = self.turn_ids.get(memory.timestamp)
        record_id = f"{memory.scope.user}/{memory.scope.level}/{memory.key}"
        return {
            "memory_record_id": record_id, "record_version_id": f"{record_id}@{memory.timestamp}",
            "source_turn_id": turn_id, "memory_key": memory.key, "value": deepcopy(memory.value),
            "active": memory.active, "confidence": memory.confidence,
            "timestamp": memory.timestamp, "source": memory.source,
            "conflicted": memory.identity in self.backend.memory.store._conflicts,
        }

    def snapshot(self, now, fields):
        memories = [m for m in self.backend.memory.visible() if m.active
                    and self.backend.memory.config.fresh(m, now)
                    and m.identity not in self.backend.memory.store._conflicts]
        grouped = {}
        for memory in memories:
            field = memory.key.rsplit("::", 1)[-1]
            if field in fields:
                values = grouped.setdefault(field, [])
                if memory.value not in values:
                    values.append(memory.value)
        active = {key: values[0] if len(values) == 1 else values for key, values in grouped.items()}
        records = [self.record(memory) for memory in memories]
        return active, records

    def split(self, local, splits):
        self.clauses.extend({
            "clause_index": index, "text": text, "contrast": contrast,
            "nli": None, "ner": None, "spans": None,
            "bindings": None, "binding_input": None, "rejections": None, "anaphoric": [],
        } for index, (text, contrast) in enumerate(splits))

    def nli(self, local, scores):
        clause = next(entry for entry in self.clauses if entry["nli"] is None)
        clause["nli"] = {"premise": local["s"], "scores": dict(scores)}

    def clause(self):
        return next(entry for entry in reversed(self.clauses) if entry["nli"] is not None)

    def ner(self, local, result):
        self.clause()["ner"] = {"labels": list(local["labels"]), "entities": deepcopy(result)}

    def spans(self, local, result):
        self.clause()["spans"] = [asdict(span) for span in result]

    def bind(self, local, result):
        bindings, rejected = result
        self.clause().update(binding_input=[asdict(span) for span in local["spans"]],
                             bindings=[binding_row(b) for b in bindings], rejections=deepcopy(rejected))

    def anaphoric(self, local, result):
        self.clause()["anaphoric"].append({
            "prior_records_read": [self.record(m) for m in local["prior"]],
            "preferred_keys": list(local["preferred_keys"]), "negative": local["negative"],
            "bindings": [binding_row(b) for b in result],
        })

    def extraction(self, local, result):
        self.prior = {
            "conversation_turns_in_nli_input": [],
            "prior_records_available_to_extractor": [self.record(m) for m in local["prior_records"]],
            "previous_entities_available_to_extractor": dict(local["previous_entities"]),
        }
        batches, self.attribution, _ = result
        self.batches = [
            {"clause": clause, "domain": domain, "entity": entity, "bindings": [binding_row(b) for b in bindings],
             "note": note, "correction": correction, "negated": negated, "rejected": rejected}
            for clause, domain, entity, bindings, note, correction, negated, rejected in batches
        ]

    def admission(self, local, decision):
        # This engine's IG takes its candidate as its first positional argument.
        frame_candidate = local[self.backend.memory.engine.ig.decide.__func__.__code__.co_varnames[1]]
        memory = frame_candidate.memory
        candidate_id = f"{self.turn_id}/candidate/{len(self.ig) + 1}"
        self.candidate_ids[id(frame_candidate)] = candidate_id
        old = self.backend.memory.store._records.get(memory.identity)
        self.ig.append({**asdict(decision), "candidate_id": candidate_id,
                        "source_turn_id": self.turn_id,
                        "candidate_record": self.record(memory),
                        "old_record": self.record(old), "evidence": frame_candidate.evidence})

    def forgetting(self, local, result):
        old = local["m"]
        candidate = local["x"]
        current = self.backend.memory.store._records.get(old.identity)
        self.fg.append({
            **asdict(local["decision"]),
            "source_turn_id": self.turn_id,
            "candidate_id": self.candidate_ids.get(id(candidate)),
            "old_record": self.record(old), "record_after": self.record(current),
            "candidate_record": self.record(candidate.memory) if candidate else None,
        })

    def output(self, local, result):
        value, used = result
        ids = set(used)
        self.og.append({
            "gate": "OG", "tool": local["t"].name, "field": local["f"].name,
            "memory_key": local["f"].key,
            "action": "suppress" if value is self.missing else "retrieve",
            "value": None if value is self.missing else value,
            "records_considered": [self.record(m) for m in local["records"]],
            "eligible_records": [self.record(m) for m in local.get("eligible", [])],
            "selected_records": [self.record(m) for m in local["records"] if m.identity in ids],
            "native_decisions": [asdict(entry) for entry in local["audit"]],
        })

    def retrieval(self, local, result):
        context, audit = result
        ranked = {p["key"]: index for index, (p, _) in enumerate(local["ranked"], 1)}
        snippets = {p["key"] for p in context.get("__active_source_snippets__", [])}
        for memory in local["records"]:
            key = memory.key
            selected_argument = key in local["selected"]
            selected_snippet = key in snippets
            if selected_argument or selected_snippet:
                reason = "argument resolution or snippet selection"
            elif key in ranked:
                reason = "below snippet limit"
            elif key not in local["active"]:
                reason = "inactive, stale, or conflicted"
            else:
                reason = "not selected by field resolution or note eligibility"
            self.delivery.append({
                **self.record(memory), "action": "retrieve" if selected_argument or selected_snippet else "suppress",
                "reason": reason, "selected_for_arguments": selected_argument,
                "selected_as_snippet": selected_snippet, "snippet_rank": ranked.get(key),
            })
        self.native_og_audit = audit


def seed(backend, tool, values):
    from core.models import Memory
    binder, memory = backend.binder, backend.memory
    schema = import_module(f"{PACKAGE}.slm_schema_binding")
    domain = binder.tags[tool.name][0]
    for key, value in values.items():
        field = next(f for f in tool.fields if f.key == key)
        if not tool.accepts(field, value):
            raise ValueError(f"Invalid fixture value for {key}")
        scoped_key = schema.scoped(domain, schema.DEFAULT_ENTITY, key)
        view, _ = binder.project(tool, field, scoped_key)
        record = Memory(scoped_key, value, memory.scope, BASE_TIME, 1.0, "user")
        memory.store._put(record)
        memory.views[scoped_key] = view
        memory.provenance[scoped_key] = {
            "quote": str(value), "snippet": f"{key}: {value}", "turn": 0, "timestamp": BASE_TIME,
            "domain": domain, "entity": schema.DEFAULT_ENTITY, "kind": "fact", "key": scoped_key,
        }


def state_action(before, after):
    changed = [key for key in before.keys() | after.keys()
               if key not in before or key not in after or before[key] != after[key]]
    if not changed:
        return "no_change"
    if len(changed) > 1:
        return "invalid_multiple_changes"
    key = changed[0]
    if key not in before:
        return "admit"
    return "supersede" if key in after else "invalidate"


def run_turn(backend, tool, turn_trace, timestamp, turn_ids, missing):
    turn_id = turn_trace["turn_id"]
    trace = Trace(backend, turn_ids, missing)
    trace.turn_id = turn_id
    before, before_records = trace.snapshot(timestamp, TRAVEL_SCHEMA["inputSchema"]["properties"])
    previous_profile = sys.getprofile()
    try:
        sys.setprofile(trace)
        backend.add(turn_trace["raw_user_text"], timestamp)
        write_audit = backend.last_audit
        after, after_records = trace.snapshot(timestamp, TRAVEL_SCHEMA["inputSchema"]["properties"])
        context, _ = backend.retrieve(PROBE, timestamp + 0.25)
    finally:
        sys.setprofile(previous_profile)
    if trace.errors or trace.prior is None:
        raise RuntimeError(f"Incomplete trace instrumentation: {trace.errors}")
    arguments = deepcopy(context.get(tool.name, {}).get("argument_hints", {}))
    argument_errors = tool.argument_errors(arguments)
    action = state_action(before, after)
    drop_reasons = [
        {"clause": entry["clause"], "reason": entry["decision"]}
        for entry in trace.attribution if entry["decision"] != "propose"
    ]
    turn_trace.update(
        prior_context_passed=trace.prior,
        active_state_before=before,
        clause_splits=[{k: entry[k] for k in ("clause_index", "text", "contrast")} for entry in trace.clauses],
        nli_scores_by_clause=[entry["nli"] for entry in trace.clauses],
        extracted_candidates=[{"clause_index": entry["clause_index"], "spans": entry["spans"],
                               "raw_gliner": entry["ner"], "spans_passed_to_binding": entry["binding_input"]}
                              for entry in trace.clauses],
        field_bindings={"clause_results": [{"clause_index": e["clause_index"], "accepted": e["bindings"],
                                            "rejections": e["rejections"], "anaphoric": e["anaphoric"]}
                                           for e in trace.clauses],
                        "effective_batches": trace.batches},
        relative_value_calculation=[],
        ig_decisions=trace.ig,
        fg_decisions=trace.fg,
        actual_action=action,
        drop_reason=drop_reasons if action == "no_change" else None,
        active_state_after=after,
        og_decisions={"native_audit": trace.native_og_audit, "resolve_calls": trace.og,
                      "record_delivery": trace.delivery},
        retrieved_records=[r for r in trace.delivery if r["action"] == "retrieve"],
        reader_context=context,
        predicted_tool_arguments=arguments,
        active_memory_records_before=before_records,
        active_memory_records_after=after_records,
        attribution_decisions=trace.attribution,
        reader_probe={"query": PROBE, "tool": tool.name,
                      "reader_type": "offline_mock_copies_argument_hints",
                      "schema_errors": argument_errors, "tool_executed": False},
        native_write_gate_audit=write_audit["gate_audit"],
    )


def read_rows(archive, filename):
    return [json.loads(line) for line in archive.read(filename).splitlines() if line.strip()]


def native_snapshot(case, tool, now, turn_ids, decode_key):
    fields = {field.key: field.name for field in tool.fields}
    state, records = {}, []
    for memory in case.store.snapshot(case.ctx, case.policy):
        conflicted = memory.identity in case.store._conflicts
        valid = memory.active and case.cfg.fresh(memory, now) and not conflicted
        field = fields.get(decode_key(memory.key)[2])
        record_id = f"{memory.scope.user}/{memory.scope.level}/{memory.key}"
        records.append({"memory_record_id": record_id,
                        "record_version_id": f"{record_id}@{memory.timestamp}",
                        "source_turn_id": turn_ids.get(memory.timestamp), "memory_key": memory.key,
                        "value": memory.value, "field": field, "active": memory.active,
                        "conflicted": conflicted, "eligible_active_state": valid})
        if valid and field is not None:
            values = state.setdefault(field, [])
            if memory.value not in values:
                values.append(memory.value)
    return {field: values[0] if len(values) == 1 else values for field, values in state.items()}, records


async def native_turn(case, tool, trace, timestamp, turn_ids, decode_key):
    before, before_records = native_snapshot(case, tool, timestamp, turn_ids, decode_key)
    extractor = case.extractor
    extract, fused = extractor.aextract_turn, extractor.fused_fn

    def observe_fused(message, clauses, labels, hypotheses, threshold):
        result = fused(message, clauses, labels, hypotheses, threshold)
        scores = result["entailment_scores"]
        spans = result["spans_by_clause"]
        trace.update(
            clause_splits=list(clauses),
            nli_scores_by_clause=[dict(zip(hypotheses, row)) for row in scores[:len(clauses)]],
            nli_full_turn_scores=dict(zip(hypotheses, scores[-1])) if len(clauses) > 1 else None,
            extracted_candidates=[{"clause_index": index, "raw_gliner": spans.get(str(index))}
                                  for index in range(len(clauses))],
        )
        return result

    async def observe_extraction(message, prior, ctx, *, now, active_memories):
        trace["prior_context_passed"] = {"prior_turns_received_by_extractor": list(prior),
                                         "prior_turns_in_nli_input": [],
                                         "active_memories": active_memories}
        result = await extract(message, prior, ctx, now=now, active_memories=active_memories)
        fields = {field.key: field.name for field in tool.fields}
        trace["field_bindings"] = [
            {"candidate_id": f"{trace['turn_id']}/candidate/{index}",
             "source_turn_id": trace["turn_id"], "memory_key": candidate.memory.key,
             "field": fields.get(decode_key(candidate.memory.key)[2]),
             "value": candidate.memory.value, "confidence": candidate.memory.confidence,
             "evidence": candidate.evidence}
            for index, candidate in enumerate(result[0].candidates, 1)
        ]
        return result

    extractor.aextract_turn, extractor.fused_fn = observe_extraction, observe_fused
    try:
        write = (await case.add(trace["raw_user_text"], timestamp, [tool.name]))["audit"]
    finally:
        extractor.aextract_turn, extractor.fused_fn = extract, fused

    after, after_records = native_snapshot(case, tool, timestamp, turn_ids, decode_key)
    retrieval = await case.retrieve(PROBE, timestamp + 0.25, [tool.name])
    context = retrieval["context"]
    arguments = context["tool_hints"].get(tool.name, {}).get("argument_hints", {})
    _, query_records = native_snapshot(case, tool, timestamp + 0.25, turn_ids, decode_key)
    visible_values = context["validated_memory_kv"]
    delivery = [{**record, "selected_for_reader_kv": record["memory_key"] in visible_values}
                for record in query_records]
    candidates = {item["memory_key"]: item["candidate_id"] for item in trace["field_bindings"]}
    old_records = {record["memory_key"]: record for record in before_records}
    new_records = {record["memory_key"]: record for record in after_records}
    decisions = [dict(decision, candidate_id=candidates.get(decision["key"]),
                      old_record=old_records.get(decision["key"]),
                      record_after=new_records.get(decision["key"]))
                 for decision in write["gate_audit"]]
    action = state_action(before, after)
    if action in {"admit", "supersede"} and any(
        isinstance(value, list) and value != before.get(field) for field, value in after.items()
    ):
        action = "invalid_multiple_active_values"
    trace.update(
        active_state_before=before, active_state_after=after,
        active_memory_records_before=before_records, active_memory_records_after=after_records,
        ig_decisions=[decision for decision in decisions if decision["gate"] == "IG"],
        fg_decisions=[decision for decision in decisions if decision["gate"] == "FG"],
        actual_action=action, native_write_audit=write,
        og_decisions={"native_audit": retrieval["audit"]["gate_audit"], "record_delivery": delivery},
        retrieved_records=[record for record in delivery if record["selected_for_reader_kv"]],
        reader_context=context, predicted_tool_arguments=arguments,
        reader_probe={"query": PROBE, "tool": tool.name,
                      "reader_type": "offline_mock_copies_argument_hints",
                      "schema_errors": tool.argument_errors(arguments), "tool_executed": False},
    )
    return after


async def run_native(args, inputs, templates, git_commit, output):
    from core.models import Memory, Scope

    phase3_root = args.phase3_root.resolve()
    if not (phase3_root / "phase3_v3" / "slm_extractor.py").is_file():
        raise FileNotFoundError(f"Native Phase 3 v3 extractor not found in {phase3_root}")
    # Resolve the implementation's engine/gates first and the Phase 3-only code second.
    sys.path.insert(1, str(phase3_root))
    from evaluation.phase2 import phase3_v3_worker as worker
    from phase3.stage3_extractor import decode_scoped_key, encode_scoped_key

    source = {}
    for root, modules in (
        (PROJECT, ("core.models", "core.config", "core.embeddings", "core.orchestrator",
                   "gates.input_gate", "gates.forget_gate", "gates.output_gate", "memory.memory_store",
                   "memory.parameter_matcher", worker.__name__, worker.local_encoders.__name__, worker.helpers.__name__)),
        (phase3_root, ("phase3.schema_utils", "phase3.stage3_extractor", "phase3_v3.slm_extractor")),
    ):
        for name in modules:
            path = Path(import_module(name).__file__).resolve()
            if not path.is_relative_to(root):
                raise RuntimeError(f"Unexpected source for {name}: {path}. Expected {root}")
            source[name] = sha256(path.read_bytes()).hexdigest()
    worker.validate_source(phase3_root)
    phase3_commit = subprocess.check_output(["git", "-C", str(phase3_root), "rev-parse", "HEAD"], text=True).strip()
    variant = "native Phase 3 v3 extractor with trigate_mcp_impl gates"
    with output.open("x", encoding="utf-8") as stream:
        for fixture, row in zip(inputs, templates):
            case = await worker.Case.create([TRAVEL_SCHEMA], ig_threshold=.60, phase2_top_k=10)
            if stream.tell() == 0:
                config = {"variant": variant, "encoder_config": case.enc.metadata(), "gate_config": asdict(case.cfg),
                          "source_sha256": source, "mock_schema": TRAVEL_SCHEMA, "probe_query": PROBE}
                config_hash = digest(config)
                metadata = {**config, "config_hash": config_hash, "git_commit": git_commit,
                            "phase3_commit": phase3_commit, "implementation_root": str(PROJECT),
                            "phase3_root": str(phase3_root), "adapter_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                            "diagnostic_archive_sha256": sha256(args.diagnostic_archive.read_bytes()).hexdigest()}
                with (args.output_dir / "diagnostic_run_metadata.json").open("x", encoding="utf-8") as meta:
                    json.dump(metadata, meta, indent=2, ensure_ascii=False, allow_nan=False)
                    meta.write("\n")
            tool = case.tools[0]
            row.update(execution_status="incomplete", git_commit=git_commit, config_hash=config_hash,
                       model_version=config["encoder_config"], scope_id=case.ctx.user, backend_variant=variant)
            try:
                scope = Scope(case.ctx.user, case.ctx.account, "persistent")
                domain = case.short.tool_domains_by_name[tool.name][0]
                entity = case.extractor._tool_topic_slug(case.tools)
                for field in tool.fields:
                    if field.name in fixture["initial_active_state"]:
                        value = fixture["initial_active_state"][field.name]
                        if not tool.accepts(field, value):
                            raise ValueError(f"Invalid fixture value for {field.name}")
                        key = encode_scoped_key(domain, entity, field.key)
                        case.store._put(Memory(key, value, scope, BASE_TIME, 1.0, "user"))
                turn_ids = {BASE_TIME: "fixture_seed"}
                initial, records = native_snapshot(case, tool, BASE_TIME, turn_ids, decode_scoped_key)
                row.update(initial_active_state=initial, initial_memory_records=records)
                if initial != fixture["initial_active_state"]:
                    raise RuntimeError("Fixture seed did not produce the specified active state")
                for index, (turn, trace) in enumerate(zip(fixture["user_turns"], row["turn_traces"], strict=True), 1):
                    timestamp = BASE_TIME + index
                    turn_ids[timestamp] = turn["turn_id"]
                    trace.update(turn_id=turn["turn_id"], raw_user_text=turn["text"])
                    row["final_active_state"] = await native_turn(case, tool, trace, timestamp, turn_ids, decode_scoped_key)
                row["execution_status"] = "completed"
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            print(f"{row['case_id']} {row['execution_status']} {row['error'] or row['final_active_state']}", flush=True)
    if any(row["execution_status"] != "completed" for row in templates):
        raise SystemExit(f"Some cases did not finish. See {output} for errors.")


def main():
    parser = argparse.ArgumentParser(description="Run the 25-case diagnostic through trigate_mcp_impl.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--phase3-root", type=Path, default=PROJECT.parent / "trigate_phase3",
                      help="native Phase 3 v3 source checkout (default: sibling trigate_phase3)")
    mode.add_argument("--backend-archive", type=Path, help="run the archived Phase 2 reconstruction instead")
    parser.add_argument("--diagnostic-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(PROJECT))
    from core.models import MISSING, Tool
    with ZipFile(args.diagnostic_archive) as bundle:
        inputs = read_rows(bundle, "diagnostic_inputs.jsonl")
        templates = read_rows(bundle, "trace_template.jsonl")
    if len(inputs) != 25 or [c["case_id"] for c in inputs] != [c["case_id"] for c in templates]:
        raise ValueError("The diagnostic inputs and trace template must agree on the 25 cases")
    git_commit = subprocess.check_output(["git", "-C", str(PROJECT), "rev-parse", "HEAD"], text=True).strip()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "diagnostic_actual.jsonl"
    if args.backend_archive is None:
        asyncio.run(run_native(args, inputs, templates, git_commit, output))
        return
    with TemporaryDirectory(prefix="trigate_diagnostic_") as temporary:
        work = Path(temporary)
        backend_module = load_backend(args.backend_archive, work)
        tool = Tool.from_mcp(TRAVEL_SCHEMA)
        print("Loading frozen reconstruction encoders", flush=True)
        models = backend_module.shared_models()
        with output.open("x", encoding="utf-8") as stream:
            for case, row in zip(inputs, templates):
                case_id = case["case_id"]
                user_turns = case["user_turns"]
                backend = backend_module.TriGateSLMBackend(
                    full_catalog=(tool,), path=work / "case_metadata", top_k=10, ig_threshold=.60, models=models,
                )
                row.update(execution_status="incomplete", git_commit=git_commit,
                           model_version=backend.metadata["models"],
                           config_hash=digest({"config": backend.metadata["config"],
                                               "source": backend.metadata["source_sha256"],
                                               "hypotheses": backend.metadata["hypotheses"],
                                               "tool": TRAVEL_SCHEMA, "top_k": 10}),
                           scope_id=backend.memory.scope.user,
                           backend_variant=backend.metadata["variant"])
                if not (args.output_dir / "diagnostic_run_metadata.json").exists():
                    metadata = {"backend": backend.metadata, "mock_schema": TRAVEL_SCHEMA,
                                "write_input": "diagnostic_inputs.jsonl", "probe_query": PROBE,
                                "relative_transformation_implemented_in_backend": False,
                                "git_commit": git_commit,
                                "adapter_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                                "backend_archive_sha256": sha256(args.backend_archive.read_bytes()).hexdigest(),
                                "diagnostic_archive_sha256": sha256(args.diagnostic_archive.read_bytes()).hexdigest()}
                    (args.output_dir / "diagnostic_run_metadata.json").write_text(
                        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                try:
                    backend.set_tools([tool])
                    seed(backend, tool, case["initial_active_state"])
                    turn_ids = {BASE_TIME: "fixture_seed"}
                    obs = Trace(backend, turn_ids, MISSING)
                    initial, seeded_records = obs.snapshot(BASE_TIME, TRAVEL_SCHEMA["inputSchema"]["properties"])
                    row.update(initial_active_state=initial, initial_memory_records=seeded_records)
                    if initial != case["initial_active_state"]:
                        raise RuntimeError("Fixture seed did not produce the specified active state")
                    row["turn_traces"] = [dict(template) for template in row["turn_traces"]]
                    if len(user_turns) != len(row["turn_traces"]):
                        raise ValueError("Trace template turn count mismatch")
                    for index, (turn, turn_trace) in enumerate(zip(user_turns, row["turn_traces"]), 1):
                        turn_trace["turn_id"] = turn["turn_id"]
                        turn_trace["raw_user_text"] = turn["text"]
                        timestamp = BASE_TIME + index
                        turn_ids[timestamp] = turn["turn_id"]
                        run_turn(backend, tool, turn_trace, timestamp, turn_ids, MISSING)
                        row["final_active_state"] = turn_trace["active_state_after"]
                    row["execution_status"] = "completed"
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    backend.close()
                stream.write(json.dumps(backend_module.jsonable(row), ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                print(f"{case_id} {row['execution_status']} {row['error'] or row['final_active_state']}", flush=True)


if __name__ == "__main__":
    main()

