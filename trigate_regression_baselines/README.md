# TriGate — controlled Phase 1 regression baselines

This package implements the **Full-history** and **RAG-BGE** baseline paths, trace recording, annotation-based tool-argument diagnostics, resume, and paired conversation-clustered analysis. It does not contain your repository, pretrained models, the frozen manifest, or an executable binding to your project's private API. The four inference/data hooks and configuration hook in `regression_adapter.py` must be connected to your actual code. No research benchmark has been executed by this package until those hooks are wired and the real dataset is supplied.

## 1. Scientific protocol (freeze before running)

- Use the exact 70 configurations and 398 checkpoints from `results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json`: 139 distractors, 139 corrections, 120 cross_tool.
- Use the same Qwen2.5-7B-Instruct reader revision, input serialization, tool schema, tool shortlist/routing policy, decoding, query-history protocol and `evaluation.phase1_unified_v2.score()` semantics as the intended comparison. Verify the real source signatures instead of guessing them. Phase 3 v2.1 and v3 have different write-side processing; hold the reader-side controls fixed for the controlled experiment.
- **Routing caveat:** if the existing TriGate shortlist depends on its private memory state, first freeze an arm-independent shortlist derived solely from permitted inputs (not the gold tool), and rerun gated arms under that shortlist. Do not reuse their old numbers as if they were controlled. You can also report native-routing results separately, explicitly as a system comparison.
- Full-history receives the complete chronological pre-query prefix; RAG receives ranked raw prior turns. Use the native RAG-BGE implementation and pinned chunking, top-k, ranking and formatting. The optional `DenseRetriever` is a cosine top-k helper only, not a claim that your previous RAG implementation used precisely those settings. If native RAG retrieves chunks rather than turns, export those chunks with stable IDs for retrieval and preserve the original raw history for Full-history, or adapt `select_context` explicitly. Do not silently change retrieval granularity.
- Never send gold labels, future turns, other case histories, or the gold tool to inference unless the original protocol explicitly supplies the tool to every arm (gold-tool setting). Do not pad, trim or otherwise change history to make a baseline look weaker. Record any context-window truncation and actual final prompts from the native reader. Match roles (e.g. user-only) to the frozen protocol.
- Freeze contaminant and valid-update annotations independently of predictions. A value that is correct for the queried entity or adopted by the user must not be marked forbidden merely because it also appears in third-party or hypothetical text. Exclude ambiguous provenance, or mark annotation eligibility unknown. Matching a demonstrably wrong value measures a wrongly sourced/stale argument *value*, not causal proof of which source the reader used.
- A no-call or clarification counts as no emitted call, but remains in the all-eligible-checkpoint denominator. Report strict success, valid-update recall and unnecessary clarification to guard against abstention. Failures in infrastructure are reported separately, not interpreted as model behavior. Native `parameter_f1` can be null for ineligible cases.

## 2. Project adapter contract

Edit `regression_adapter.py` to use your repository's actual APIs. `load_cases(manifest_path)` must return JSON-serializable dictionaries in the following shape. This is an illustration, **not** one of the original cases. `checkpoint_id` is stable and unique; `config_id` identifies the 70 original configurations; `conversation_id` groups repeated configurations from the same underlying conversation for clustered analysis. Do not use a different conversation ID per checkpoint.

```json
{
  "checkpoint_id": "original-checkpoint-id",
  "config_id": "original-config-id",
  "conversation_id": "underlying-original-conversation-id",
  "family": "distractors",
  "history": [
    {"turn_id": "t1", "role": "user", "content": "We are going to Paris."},
    {"turn_id": "t2", "role": "user", "content": "My friend is visiting London."}
  ],
  "query_input": {
    "query": "Find our flights.",
    "query_turn_id": "t3",
    "tools": []
  },
  "gold": {
    "native_reference": {"tool": "search_flights", "arguments": {"destination": "Paris"}},
    "contamination_eligible": true,
    "contaminants": [
      {"tool": "search_flights", "path": ["destination"], "value": "London", "kind": "third_party", "source_turn_id": "t2"}
    ],
    "updates": null
  }
}
```

`query_input` carries all native reader-side inputs necessary for the controlled setting, including the exact shared shortlist; **never include gold or the full raw history**. `gold.native_reference` is an opaque illustration; the adapter should preserve the native expected object/scoring metadata. A case with no complete annotation has `contamination_eligible: false` or omitted, not `true` and an empty list. Use `true` with `contaminants: []` only when independently annotated as eligible and no forbidden values exist. `updates: null` means unannotated; `updates: []` means annotated but none required; otherwise give one annotation per expected updated field (same `tool`, `path`, `value` format, no `kind` necessary). Deduplicate annotations for valid updates. Paths support nested dictionaries and integer array indexes. The runner uses typed JSON equality; canonicalize both predicted values and annotations with the native normalization rules when justified (e.g. equivalent dates), retaining raw prediction separately.

`configuration()` returns `{'common': {...}, 'rag_bge': {...}, 'adapter_revision': ...}`. Common keys: `reader`, `decoding`, `router`, `reader_prompt`, `scorer`, `input_protocol`, `schema_registry`. Record actual model revisions and source hashes, not placeholders. `rag_bge` describes model revision, k, chunking, cache/index policy, ranking and formatting. This metadata and case digests protect resume and paired comparison from accidental incompatibility. Hash equality is not proof of an honest adapter.

`retrieve_bge(public_case)` receives only checkpoint ID, history and query_input; returns ranked `turn_id` values. `predict(query_input, context, arm)` receives only selected context, not the full case. It calls the original reader and returns canonical `calls`, raw prediction/clarification metadata required by the native scorer, actual `reader_input_tokens`, `reader_output_tokens`, `known_total_llm_tokens` (if complete including query routing; otherwise null). Log the actual final formatted reader prompt/context and any truncation as additional prediction fields. No generative write operations are permitted for the two baselines. If a generative router is used, count its usage as query cost, not write tokens.

`score(case, prediction)` calls the original scorer; return `strict_success` (0/1), `parameter_f1` ([0,1] or null if ineligible), `unnecessary_clarification` (0/1/null if not measured) plus additional native metrics. Both arms use the same scorer. Only the scoring path sees gold.

## 3. Run locally (PowerShell)

Extract this directory into the project root (the folder containing `evaluation/`, `phase3_v3/`, and `results/`). The runner itself uses the standard library only. Use your existing environment for reader/BGE/Modal dependencies. The adapter intentionally stops until wired.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$manifest = 'results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json'
python -m unittest discover -s trigate_regression_baselines -p test_baselines.py -v

# Smoke: 6 checkpoints (2 per family), 12 method-checkpoints
python -u trigate_regression_baselines/run_baselines.py `
  --adapter regression_adapter `
  --manifest $manifest `
  --out results/phase3_v3/controlled_baselines_smoke `
  --limit 6

# Full: 398 checkpoints x 2 arms = 796 method-checkpoints
python -u trigate_regression_baselines/run_baselines.py `
  --adapter regression_adapter `
  --manifest $manifest `
  --out results/phase3_v3/controlled_baselines_full

# If interrupted: repeat the exact command with --resume.
# It skips previously successful calls and retries logged infrastructure errors.

python trigate_regression_baselines/compare.py `
  results/phase3_v3/controlled_baselines_full/queries.jsonl `
  --out results/phase3_v3/controlled_baselines_full/paired_comparison.json
```

Run one arm by adding `--arms Full-history` or `--arms RAG-BGE` and use a different output directory. Do not change settings inside a resumed run. Do not use a shared output path concurrently. An incomplete or interrupted JSONL final line should be preserved in a backup and repaired before resuming; the runner refuses malformed logs rather than guessing. Protect the logs because they include raw conversation context.

## 4. Results

- `run_config.json`: dataset/runner hashes, common signature, explicit configuration.
- `queries.jsonl`: trace per checkpoint/arm with predictions, selected turns, native metrics, explicit annotation-based errors, reader token usage, retrieval and query timings. The last row for an arm/checkpoint is the effective row after resume. Raw context byte counts are raw selected text, not exact serialized prompts or physical storage. Timings are retrieval and reader-adapter times, not independent write latency or full server/tool execution; account separately for shared routing, model initialization and embedding compute. No live MCP calls are required for the frozen prediction-level scoring protocol.
- `summary.csv`: per-family and overall metrics, completion denominators, contamination per annotated checkpoint and per emitted call, update recall, usage coverage. Null means unmeasured. Do not treat missing labels as zero errors.
- `paired_comparison.json`: B minus A paired differences with descriptive 95% percentile bootstrap intervals, sampling underlying conversation clusters. Explicitly reports matched/complete and eligible counts. These are development results, not an independent non-inferiority test; sparse clusters/rare events need caution and a preregistered held-out analysis.

To compare Hybrid v2.1 or SLM v3, export their *actual* per-checkpoint traces to the same canonical fields after checking reader, input, tool shortlist, scorer, dataset and annotation compatibility; score their predictions with the exact same diagnostics. The paired script refuses mismatched case/common signatures. Never copy aggregate results or attach a matching signature to a run without verifying its real configuration. If controls differ, rerun the gated arms. This package does not rerun or modify the gated implementations.

## 5. Interpret before tuning

The main comparison is contamination of emitted tool arguments versus ungoverned baselines. Correct tool/argument success and valid-update recall must remain strong. If raw RAG/full history already handles the distractor cases nearly perfectly, treat the result as a limitation of the development suite; construct independently written harder cases instead of claiming a benefit. If cross-tool grounding is the only consistent gain, narrow the hypothesis accordingly. Use the development results to estimate disagreement before fixing the held-out sample size and non-inferiority analysis plan.
