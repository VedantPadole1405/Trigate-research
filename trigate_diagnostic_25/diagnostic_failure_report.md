# TriGate-SLM v3 reconstruction diagnostic

The bundled scorer completed all **25 cases and 28 user turns**. Exact final-state accuracy was **10/25 (40%)**, and action-sequence accuracy was **10/25 (40%)**. The same cases passed both endpoints. The 25 fixtures are development cases.

The original Phase 3 v3 source was unavailable. This run used the six unmodified encoder-backend modules from TriGate_SLM_Phase2_Backend_v3.zip and the installed TriGate gates. The working copies of input_gate.py and output_gate.py already differed from Git HEAD. The run metadata records the hashes of the implementations actually used. The adapter supplied a fixed mock travel schema, seeded each case in a separate native memory scope, and ran a fixed retrieval probe after each turn. The three encoder checkpoints ran at the revisions in the archived v3 reconstruction smoke run, on CUDA in FP32. The reader probe copied the pipeline's argument hints and validated them against the schema. It exercised the mock path only. The diagnostic inputs supplied every user turn and initial state. The separate scoring process opened the gold file after inference.

## Stage breakdown

The stage observations overlap. Upstream filtering limited downstream coverage, so the gate and reader observations apply to the records that reached those stages.

| Stage | Observation |
| --- | --- |
| Attribution | Twelve cases that required a change hit outright attribution rejection. In p07a, “Tuesday might be better” was treated as a correction at an update score of 0.578, with a self score of 0.274. The second clause of p07b failed the self-fact check at 0.148. In m01, “Okay, let's do that” entered the negation path at a negation score of 0.705. Every failed case exhibited an attribution error. |
| Context resolution | m01 and m03 needed the previous London proposal or Rome condition on turn 2. NLI took only the current clause in both cases. The extractor received the active Paris and two-traveler records, with no prior conversational text. |
| Extraction | The p07b extractor found the Monday enum span in “Monday no longer works.” The negated-span filter removed it before binding because the negation followed the value. The Tuesday clause stopped before extraction. m01 also produced an empty span list after entering the negation path. |
| Value transformation | No relative arithmetic executed. The two relative traveler changes, m04 and m05, stopped at attribution, and the frozen backend has no relative arithmetic path. Both retained two travelers where the fixture expected three or one. |
| Schema binding | The only accepted binding associated Tuesday with departure_day in p07a. The bound field and literal were correct for that clause. The decision to treat tentative speech as a correction came from attribution. No independent binding error was observed on the exercised path. |
| IG | One candidate reached IG. IG returned Reconcile for the existing departure_day key in p07a. No candidate received Insert or Reject. |
| FG | One Replace applied the incorrect correction in p07a, and 34 Retain decisions preserved current records. No invalidation reached FG. |
| OG | The fixed probe disclosed 34 record instances across 28 turns and suppressed zero. The p07a probe disclosed Tuesday after the overwrite. The displaced Monday record was already absent from the current store when retrieval ran. |
| Reader | Mock arguments matched the observed active travel fields on all 28 turns, with zero schema errors. They propagated the upstream state errors. The learned reader was outside this run. |

## Failed cases

| Case and turn | Expected | Observed | Trace evidence |
| --- | --- | --- | --- |
| p01b/t1 | Destination London | Paris retained | One clause for both the third-party suggestion and booking instruction. Other 0.951, hypothetical 0.705. |
| p02b/t1 | Budget $3,000 | $1,500 retained | Agreement remained in the same clause as the friend's suggestion. Other 0.988, hypothetical 0.656. |
| p03b/t1 | Hotel Marriott | Hilton retained | The clause included adoption of the proposal. Other 0.979, hypothetical 0.793. |
| p04b/t1 | Four travelers | Two retained | Other 0.652 on the asserted headcount. |
| p05b/t1 | Destination Rome | Paris retained | Other 0.840 and hypothetical 0.860 on the affirmative decision. |
| p06b/t1 | Budget $800 | $500 retained | Other 0.834 and hypothetical 0.542 despite the reported bonus and update instruction. |
| p07a/t1 | Monday retained | Tuesday replaced Monday | Attribution marked the tentative clause a correction. Enum binding, IG reconciliation, FG replacement and OG disclosure followed. |
| p07b/t1 | Departure Tuesday | Monday retained | Monday was lost at the negated-span filter, and Tuesday was rejected before span extraction. |
| p08b/t1 | Three travelers | Two retained | Other 0.456 on the speaker's group. |
| p09b/t1 | Hotel invalidated | Hilton retained and disclosed | Other 0.535 and hypothetical 0.672 blocked the explicit retraction. |
| p10b/t1 | Budget $500 admitted | Empty state | Other 0.845 blocked admission even with self 0.969. |
| m01/t2 | Destination London | Paris retained | The proposal was absent from NLI context and the acceptance clause was treated as negated. |
| m03/t2 | Destination Rome | Paris retained | The Rome condition was absent from NLI context and the follow-up was rejected with other 0.591. |
| m04/t1 | Travelers 2 + 1 = 3 | Two retained | Other 0.601 blocked the turn before extraction. No arithmetic ran. |
| m05/t1 | Travelers 2 − 1 = 1 | Two retained | Other 0.429 blocked the turn before extraction. No arithmetic ran. |

## Previous RAG-BGE experiments

The archived RAG-BGE+FG and RAG-BGE+IG+FG runs each completed the same 20 queries. The reported **stored_records** value comes from the backend snapshot after write gating and reconciliation. It counts stored source chunks plus slot records and includes retained inactive records. **active_records** separately counts active entries. IG rejects before inserting a source. FG can leave a superseded source resident but inactive.

Both arms stored the same 268 source records across the 20 matched query snapshots, with zero slot records and 268 active records in each arm. The counts matched on every query, averaging **13.4 records**. The message audit matched all 268 candidate chunks by case, repeat, source event and source record ID. The IG arm recorded **268 Insert decisions, all with hard validation only, and zero rejections**. The FG-only arm stored all 268 candidates, and neither arm logged an FG mutation on this sample. The inspected RAG source files matched their archived manifest hashes.

## Run files

- [Actual traces](diagnostic_actual.jsonl)
- [Bundled scorer output](diagnostic_score.json)
- [Run metadata and source hashes](diagnostic_run_metadata.json)
- [Diagnostic adapter](../phase3_v3/run_diagnostic.py)

