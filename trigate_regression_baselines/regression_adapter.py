"""Bind the controlled baselines to the frozen Phase 1 cases and native TriGate APIs."""

from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from run_baselines import FAMILIES, digest

PROJECT = Path(__file__).resolve().parents[1] / "trigate_mcp_impl"
sys.path[:0] = [str(PROJECT), str(PROJECT / "evaluation")]

from core.models import Tool
from evaluation import phase1_unified_v2 as phase1
from evaluation.phase2 import slm_rag_control as rag
from evaluation.phase2 import slm_rag_models as rag_models
from source_annotations import annotate


MANIFEST_SHA256 = "cc30906a640471915435a9962f386f691ecab9daed3c070b06ac088d476c2559"
PHASE3_REFERENCE = "20261213T065515Z_dc85b230"
READER_MODEL = "Qwen/Qwen2.5-7B-Instruct"
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
TOP_K = 10
IG_THRESHOLD = .60
START_TIME = 1_800_000_000.
FULL_PUBLIC_KEYS = {"query", "query_turn_id", "tools"}
TEST_MODEL = "contract-smoke-no-inference"
_reference = None
_contract_smoke = False


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


class ReaderTransport:
    """Capture the exact native request before handing it to the configured client."""

    def __init__(self, client=None):
        self.client = client
        self.request = None
        self.served_response = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.request = request
        if self.client is not None:
            result = self.client.chat.completions.create(**request)
            self.served_response = {"model": result.model, "system_fingerprint": result.system_fingerprint,
                                    "finish_reason": result.choices[0].finish_reason}
            return result
        raw = {"action": "clarify", "tool": None, "arguments": [], "missing_fields": []}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(raw)))],
                               usage=None)


def reader_probe(model):
    transport = ReaderTransport()
    phase1.read(transport, model, (), "", [])
    return transport.request


def initialize(*, reader_reference=None, contract_smoke=False):
    global _reference, _contract_smoke
    _reference = None
    _contract_smoke = contract_smoke
    if contract_smoke:
        if reader_reference is not None:
            raise ValueError("The contract smoke has no live reader reference")
        return
    if reader_reference is None:
        raise ValueError(
            f"Live run blocked: supply the archived Qwen reader settings and arm-independent "
            f"checkpoint shortlists for Phase 3 run {PHASE3_REFERENCE} via --reader-reference"
        )
    reference = json.loads(Path(reader_reference).read_text(encoding="utf-8-sig"))
    if reference["reference_run_id"] != PHASE3_REFERENCE or reference["manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("Reader reference does not match the original Phase 3 regression and frozen manifest")
    reader = reference["reader"]
    if reader["model"] != READER_MODEL:
        raise ValueError("Reader reference uses a different checkpoint from Qwen2.5-7B-Instruct")
    if any(not re.fullmatch(r"[0-9a-f]{40}", reader.get(key, ""))
           for key in ("model_revision", "tokenizer_revision", "source_revision")):
        raise ValueError("Reader reference must record immutable model, tokenizer and source revisions")
    if not reader.get("serving_configuration"):
        raise ValueError("Reader reference must include the original serving and decoding configuration")
    if reader["request_probe"] != reader_probe(reader["served_model"]):
        raise ValueError("Original reader request differs from the installed native prompt, schema, serialization or decoding")
    routing = reference["routing"]
    if (routing.get("arm_independent") is not True or routing.get("uses_gold_or_future_turns") is not False
            or not re.fullmatch(r"[0-9a-f]{40}", routing.get("source_revision", ""))):
        raise ValueError("Reader shortlist reference requires verified arm-independent routing using only allowed inputs")
    if not os.getenv("TRIGATE_REGRESSION_READER_URL"):
        raise ValueError("Set TRIGATE_REGRESSION_READER_URL to the matching Qwen serving endpoint")
    _reference = reference


def load_cases(manifest_path):
    path = Path(manifest_path)
    if file_hash(path) != MANIFEST_SHA256:
        raise ValueError("Expected the exact frozen v2_final manifest bytes")
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    tasks = manifest["tasks"]
    if manifest["status"] != "complete" or phase1.task_digest(
        [(task["group"], task["case"], task["registry"]) for task in tasks]
    ) != manifest["task_digest"]:
        raise ValueError("Manifest task digest mismatch")

    routes = _reference["routing"]["ordered_tool_names_by_checkpoint"] if _reference else None
    cases = []
    for task in tasks:
        case = task["case"]
        if case["family"] not in FAMILIES:
            continue
        registry = task["registry"]
        by_name = {tool["name"]: tool for tool in registry}
        config_id = f"{task['group']}__{case['case_id']}__n{len(registry)}__r0"
        history = []
        query_index = 0
        for event_index, event in enumerate(case["events"]):
            turn_id = str(event_index)
            if event["kind"] == "message":
                history.append({"turn_id": turn_id, "role": "user", "content": event["text"]})
                continue
            if event["kind"] != "query":
                raise ValueError(f"Unexpected frozen event kind in {config_id}/{turn_id}")
            query_index += 1
            checkpoint_id = f"{config_id}/q{query_index}"
            tool_names = list(by_name) if routes is None else routes.get(checkpoint_id)
            if (not isinstance(tool_names, list) or len(set(tool_names)) != len(tool_names)
                    or any(name not in by_name for name in tool_names)):
                raise ValueError(f"Missing or invalid shortlist for {checkpoint_id}")
            cases.append({
                "checkpoint_id": checkpoint_id, "config_id": config_id, "conversation_id": case["case_id"],
                "family": case["family"], "history": list(history),
                "query_input": {"query": event["text"], "query_turn_id": turn_id,
                                "tools": [by_name[name] for name in tool_names]},
                "gold": {"native_reference": event, "scoring_registry": registry,
                         **annotate(history, event)},
            })

    counts = Counter(case["family"] for case in cases)
    if counts != FAMILIES or len({case["config_id"] for case in cases}) != 70:
        raise ValueError(f"Frozen regression subset changed: {counts}")
    if routes is not None and set(routes) != {case["checkpoint_id"] for case in cases}:
        raise ValueError("Reference routing must contain exactly the 398 frozen checkpoints")
    return cases


def tool_from_registry(spec):
    return Tool.from_mcp(spec, keys=spec.get("keys"))


def bge_models():
    os.environ.setdefault("TRIGATE_RAG_OFFLINE", "1")
    os.environ.setdefault("TRIGATE_BGE_REVISION", BGE_REVISION)
    os.environ.setdefault("TRIGATE_SLM_DEVICE", "cuda")
    os.environ.setdefault("TRIGATE_SLM_FP16", "1")
    os.environ.setdefault("TRIGATE_SLM_EMBED_BATCH", "4")
    model = rag_models.rag_models()
    actual = model.metadata()
    if (actual["models"].get("BAAI/bge-m3") != BGE_REVISION or actual["device"] != "cuda"
            or actual["bge_precision"] != "fp16" or actual["embedding_batch_size"] != 4
            or actual["bge_max_seq_length"] != 512):
        raise ValueError("BGE runtime differs from the archived native RAG control")
    return model


def configuration():
    if not _contract_smoke and _reference is None:
        raise ValueError("Initialize with a verified archived reader reference before live execution")
    model = TEST_MODEL if _contract_smoke else _reference["reader"]["served_model"]
    probe = reader_probe(model)
    registry_info = {"source": "frozen Phase 1 task registry", "manifest_sha256": MANIFEST_SHA256}
    router = {"policy": "full frozen catalog in manifest order", "arm_independent": True}
    if _reference is not None:
        routes = _reference["routing"]
        router = {k: v for k, v in routes.items() if k != "ordered_tool_names_by_checkpoint"}
        router["route_digest"] = digest(routes["ordered_tool_names_by_checkpoint"])
    metadata = bge_models().metadata()
    metadata.pop("gpu_allocated_bytes", None)
    return {
        "common": {
            "mode": "contract_smoke_no_reader_inference" if _contract_smoke else "live",
            "phase3_reference": PHASE3_REFERENCE,
            "reader": {"model": TEST_MODEL} if _contract_smoke else _reference["reader"],
            "decoding": {k: v for k, v in probe.items() if k not in {"messages", "response_format", "model"}},
            "router": router, "reader_prompt": probe,
            "scorer": {"callable": "evaluation.phase1_unified_v2.score",
                       "source_sha256": file_hash(phase1.__file__)},
            "input_protocol": {"reader_schema": phase1.reader_schema(), "roles": ["user"],
                               "history": "only message events strictly before checkpoint",
                               "truncation": "no client-side truncation; server behavior from archived reference"},
            "schema_registry": registry_info,
        },
        "rag_bge": {
            "implementation": "evaluation.phase2.slm_rag_control.RagControlBackend",
            "top_k": TOP_K, "chunk_chars": rag.CHUNK_CHARS, "context_chars": rag.CONTEXT_CHARS,
            "rank_weights": {"bge": rag.DENSE_WEIGHT, "bm25": 1 - rag.DENSE_WEIGHT},
            "format": "native chronological output after hybrid ranking and budgeting",
            "cache": "fresh case-local native index per checkpoint",
            "stages": asdict(rag.STAGES["RAG-BGE"]), "models": metadata,
            "source_hashes": {module.__name__: file_hash(module.__file__)
                              for module in (rag, rag_models, sys.modules[rag.bm25.__module__],
                                             sys.modules[rag.EncoderSession.__module__])},
        },
        "adapter_revision": {
            "source_sha256": file_hash(__file__),
            "annotations_sha256": file_hash(Path(__file__).with_name("source_annotations.py")),
            "reader_transport_sha256": file_hash(sys.modules[phase1.json_completion.__module__].__file__),
            "schema_sha256": file_hash(sys.modules[phase1.reader_schema.__module__].__file__),
            "project_git_commit": subprocess.check_output(
                ["git", "-C", str(PROJECT), "rev-parse", "HEAD"], text=True).strip(),
        },
    }


def public_query(query_input):
    if query_input.keys() != FULL_PUBLIC_KEYS:
        raise ValueError("Inference inputs must contain only query, turn ID and routed tools")
    return [tool_from_registry(spec) for spec in query_input["tools"]]


def validate_prefix(query_input, context):
    checkpoint = int(query_input["query_turn_id"])
    ids = [int(turn["turn_id"]) for turn in context]
    if (ids != sorted(set(ids)) or any(i < 0 or i >= checkpoint for i in ids)
            or any(turn["role"] != "user" for turn in context)):
        raise ValueError("Inference context must contain only unique, chronological prior user turns")


def retrieve_bge(public_case):
    query_input = public_case["query_input"]
    tools = public_query(query_input)
    validate_prefix(query_input, public_case["history"])
    with TemporaryDirectory(prefix="trigate_rag_regression_") as path:
        backend = rag.RagControlBackend(full_catalog=tools, path=path, top_k=TOP_K,
                                       ig_threshold=IG_THRESHOLD, arm="RAG-BGE", models=bge_models())
        try:
            backend.set_tools(tools)
            turn_by_source = {}
            for turn in public_case["history"]:
                backend.add(turn["content"], START_TIME + int(turn["turn_id"]))
                entries = backend.last_audit["rag_chunks"]
                if len(entries) != 1 or entries[0]["clause"] != turn["content"]:
                    raise ValueError("Frozen input is no longer one unchanged native chunk per turn")
                turn_by_source[entries[0]["source_id"]] = turn
            context, _ = backend.retrieve(query_input["query"], START_TIME + int(query_input["query_turn_id"]))
            selected = [turn_by_source[source_id] for source_id in backend.last_audit["retrieved_source_ids"]]
            if context != [turn["content"] for turn in selected]:
                raise ValueError("Selected source IDs do not reconstruct native retrieval output")
            return [turn["turn_id"] for turn in selected]
        finally:
            backend.close()


@lru_cache(maxsize=1)
def reader_client():
    from openai import OpenAI
    return OpenAI(base_url=os.environ["TRIGATE_REGRESSION_READER_URL"],
                  api_key=os.getenv("TRIGATE_REGRESSION_READER_KEY") or "EMPTY")


def predict(query_input, context, arm):
    tools = public_query(query_input)
    validate_prefix(query_input, context)
    if not _contract_smoke and _reference is None:
        raise ValueError("Live reader configuration is missing")
    client = None
    model = TEST_MODEL
    if not _contract_smoke:
        client = reader_client()
        model = _reference["reader"]["served_model"]
    transport = ReaderTransport(client)
    response, usage, _, raw = phase1.read(transport, model, tools, query_input["query"],
                                         [turn["content"] for turn in context])
    calls = []
    if response.get("action") == "call" and not response.get("_format_errors") and isinstance(response.get("tool"), str):
        calls.append({"tool": response["tool"], "arguments": response["arguments"]})
    prompt, completion = usage["input_tokens"], usage["output_tokens"]
    return {
        "calls": calls, "native_response": response, "raw_output": raw,
        "reader_request": transport.request, "reader_input_tokens": prompt, "reader_output_tokens": completion,
        "known_total_llm_tokens": prompt + completion if prompt is not None and completion is not None else None,
        "reader_response_metadata": transport.served_response, "client_truncation": False, "server_truncation": None,
    }


def score(case, prediction):
    gold = case["gold"]
    tools = {spec["name"]: tool_from_registry(spec) for spec in gold["scoring_registry"]}
    native = phase1.score(prediction["native_response"], gold["native_reference"], tools)
    return {"strict_success": native["strict_task_success"], **native}

