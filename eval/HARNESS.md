# JobSwarm offline eval harness (improvement loop)

Built 2026-09-29. Measures the two ranking stages of the nightly pipeline against hand labels:

1. **Embedding fit** (`trajectory_engine.alignment_score`, the `align` that `js_graph` ranks postings by).
2. **LLM listwise re-rank** (`js_graph._rerank_postings` with `_RERANK_SYSTEM_PROMPT`, top 24).

Every loop iteration must beat the **V0 baseline** below on the primary pool, and the comparison must use the paired bootstrap (`rescore.py --vs V0`).

## Layout

| where | what |
|---|---|
| `scratchpad/loop/harness/` (local) = `/scratch/lmk04992/jseval/harness/` (sapelo2) | code (mirrored by tar, see Sync) |
| `harness/inputs/grades.json` | Liam's 69 hand grades (from `scratchpad/grades.py`) |
| `harness/inputs/recall.json` | 52 web-found good fits from the recall audit (`tasks/w6qtp1xxo.output`), joined to DB doc_ids |
| `harness/inputs/bg_grades.json` | hand grades of 51 background rows (graded by the eval agent with the same rubric) |
| `harness/inputs/resume.tex` | copy of `pav/resume/generated/master/resume.tex` (for resume variants) |
| `jseval/db/job_swarm.snap.db` | read-only `.backup` SNAPSHOT of the live DB, taken 2026-09-29 15:06 ET |
| `jseval/prod_code/` | copy of deployed `/scratch/lmk04992/quant_swarm/job_swarm/*.py,*.json` (the harness imports production logic from here) |
| `jseval/profile/`, `jseval/profile_cache/` | copies of the deployed `profile/*.md` and `data/profile_cache/profile.{json,npy}`, `profile_facets.npy` |
| `jseval/data/dataset.jsonl` | the packed dataset (255 rows) + `prod_emb.npy` (stored production embeddings) |
| `jseval/results/` | `embed_<variant>.json` (metrics + per-doc scores), `leaderboard.tsv`, `rerank_*.json`, `rerank_leaderboard.tsv` |
| `scratchpad/loop/mirror/` | local mirror of `jseval/{data,profile,profile_cache,prod_code,results}` for GPU-free rescoring |

Nothing writes outside `/scratch/lmk04992/jseval/`. The live DB is only read, once, by `sqlite3 -readonly ... ".backup"`.

## Dataset (`build_dataset.py`)

255 postings, one JSON row each: `doc_id, org_key, title, url, text` (as stored), `clean` (the exact string production embeds: html double-unescape, tag strip, whitespace squeeze, `[:6000]`), `extra`, `days_open`, `set`, `grade`, `reason`, `gain`, and `gate` (the verdict of production `js_graph._posting_gate`, run from `prod_code/`).

| set | n | labels |
|---|---|---|
| graded | 69 | 4 apply, 23 stretch, 42 reject (14 seniority, 8 wrong-field, 8 geography, 8 bench, 2 contract/fellowship, 2 duplicate) |
| recall | 36 | web-found fits that are in the DB, US only, not already graded: 5 strong, 22 good, 9 stretch (all counted as positives) |
| background | 150 | random live `ats_jobs` postings (seen within 36h of the snapshot's newest fetch; seed 20260929; 9,860 candidates). 41 pass the production gate |

**The background assumption does not hold.** The task spec treated background as "unlabeled, mostly irrelevant". So I hand-graded all 41 gate-kept background rows plus 10 gate-rejected ones. Of the 41 gate-kept rows, **18 (44%) are fits**: 1 apply (Palantir FDSE New Grad, US Gov) and 17 stretch. The boards are curated to Liam's lanes, so the post-gate pool is fit-dense. Any metric that treats background as negative understates every variant. That is why the primary pool uses the hand grades.

Gains: 2 = apply, recall-strong, background apply; 1 = stretch, recall good or stretch, background stretch; 0 = everything else.

### Pools (`common.pools`)

| pool | contents | use |
|---|---|---|
| **`gated_bgfix` (PRIMARY)** | graded + recall (minus geo/bench/contract/dup rejects) + the 41 gate-kept background rows with their hand grades. **Fully hand-labeled**, n=126, 81 positive | headline number |
| `gated` | same rows, background treated as negative (the original spec) | spec-conformant comparison |
| `excl_bgfix` / `excl` | all 150 background rows (gate ignored), filter-concern rejects removed | realistic pre-gate pool |
| `incl` | everything, with geo/bench/contract/dup rejects kept as negatives | "filter rejects included" view |

Fit AUCs (`common.fit_metrics`):
- `auc_fit_excl_filter`: graded apply+stretch vs wrong-field+seniority rejects (the spec's primary AUC).
- `auc_fit_incl_filter`: vs every reject.
- `auc_fit_labeled_all`: adds the graded background rows. This is the largest labeled AUC: 45 positives vs 45 negatives.
- `auc_rel_vs_wrongfield` and `auc_rel_vs_seniority`: split the failure into topic and eligibility.

Pool metrics: NDCG@12 (exponential gain), P@12, R@30, mean rank of `apply` items, and median rank of positives. Every pool line also prints its **chance level**, averaged over 500 random permutations. Positives are dense here, so read every number against chance.

## Baseline: V0 = production (the number to beat)

V0 reproduces production exactly:
- Qwen3-Embedding-8B, fp16, `max_seq_length` 512.
- Postings get no instruction prefix.
- Profile vector = 0.6 × `embed_text(expertise_matrix)` + 0.4 × `embed_text(corpus[:30000])`, using 350-word chunks mean-pooled. `expertise_matrix` comes from the production `profile.json`.
- 27 facets: 12 expertise items + 15 project files.
- Score = 0.5 × pooled cosine + 0.5 × mean of the top-2 facet cosines.

Exactness checks (job 48674366, L40S):
- Recomputed profile vector vs production `profile.npy`: cosine **0.999999**.
- Corpus SHA-1 matches `profile.json._corpus_sha1`.
- Recomputed posting embeddings vs `docs.embedding`: mean cosine **0.9993**, min 0.958. A few docs were re-fetched after they were embedded.
- `V0_stored` (the production vectors themselves, no GPU) gives the same metrics as V0 within noise.

| variant | AUC graded (rel vs wf+sen) | AUC labeled-all | AUC rel vs wrong-field / seniority | **NDCG@12 primary** (chance 0.291) | P@12 (chance 0.643) | R@30 | mean rank apply (chance 63.5) |
|---|---|---|---|---|---|---|---|
| **V0 (production align)** | **0.466** | **0.632** | 0.780 / 0.442 | **0.346** | **0.750** | 0.296 | **67.2** |
| V0_stored (prod vectors as stored) | 0.493 | 0.638 | 0.780 / 0.455 | 0.339 | 0.750 | 0.296 | 67.2 |
| V0_pooled (no facets) | 0.483 | 0.624 | 0.759 / 0.451 | 0.365 | 0.833 | 0.309 | 67.6 |
| V0_facets (facets only) | 0.470 | 0.631 | 0.779 / 0.441 | 0.270 | 0.583 | 0.284 | 65.8 |
| V0_prodscore (align × prod multipliers) | 0.763 | 0.770 | 0.837 / 0.684 | 0.417 | 0.917 | 0.346 | 43.8 |
| R1_resume (profile = resume.tex, no facets) | 0.439 | 0.616 | 0.747 / 0.448 | 0.443 | 0.917 | 0.309 | 54.2 |
| R2_resume_facets | 0.463 | 0.636 | 0.787 / 0.442 | 0.353 | 0.750 | 0.296 | 60.6 |

Paired bootstrap vs V0 on the primary pool (n=400):

| variant | ΔNDCG@12 | 90% CI | P(better) | ΔAUC labeled |
|---|---|---|---|---|
| V0_prodscore | +0.075 | [−0.084, +0.253] | 0.76 | **+0.093, CI [+0.032, +0.163]** |
| R1_resume | **+0.117** | **[+0.024, +0.241]** | 0.99 | +0.005 (n.s.) |
| V0_pooled | +0.039 | [−0.015, +0.119] | 0.85 | ~0 |
| V0_facets | −0.071 | [−0.144, −0.004] | 0.04 | −0.016 |

What the baseline says:

1. **The production embedding score is at chance for Liam's decisions.**
   - It separates topic: relevant vs wrong-field AUC 0.78.
   - It cannot see eligibility: relevant vs seniority AUC 0.44, below chance.
   - On the graded set it is below chance overall (AUC 0.466).
   - The 4 `apply` items average rank 67 of 126, worse than random (63.5).
2. **The deterministic multipliers do the real work.** These are the title regexes (priority lane ×1.30, senior ×0.75, early-career ×1.15), `_hard_constraints` and `_substance_penalty`. With them, graded AUC goes 0.47 → 0.76 and seniority AUC 0.44 → 0.68. So the next gains are in eligibility-aware scoring (years, level, PhD), not in the embedder.
3. **Facets hurt.** Facets-only scores below chance, and V0_pooled beats the blend. The facets come from a Sep-2 `expertise_matrix` that leads with "Markov-Switching GMM regime modeling" and "Numba CUDA". That matrix is stale relative to the Sep-28 lanes.
4. **A resume-only profile gives the best embedding NDCG@12**: +0.117, with a CI that excludes 0. It is a cheap first loop candidate. AUC does not move, so it improves the top of the list rather than the separation overall.

Caveats:
- n is small: 81 positives, 45 labeled negatives in the primary pool.
- The recall set was found by an agent via web search, so it may favor title-obvious fits.
- The background grades are the agent's, not Liam's. Spot-check `inputs/bg_grades.json`.
- 12 graded positives are non-US or big-pharma and are gated out in production. They still count as fit-positives in the AUCs, because the embedder should not be judged on geography.

### First exploratory variants (job 48674605; none is yet a proven win)

| variant | AUC graded | AUC labeled-all | rel vs seniority | NDCG@12 primary | ΔNDCG vs V0, 90% CI | mean rank apply |
|---|---|---|---|---|---|---|
| I1_instruct (Qwen query instruction on the profile) | 0.473 | 0.653 | 0.421 | 0.412 | +0.054 [−0.084, +0.195] | 56.2 |
| I2_instruct_resume | 0.473 | 0.636 | 0.452 | 0.444 | +0.111 [−0.010, +0.253] | 42.4 |
| L1_len2048 (2048-token cap for postings) | 0.456 | 0.558 | 0.480 | 0.334 | −0.011 [−0.145, +0.120] | 77.2 |
| S1_emb06b (Qwen3-Embedding-0.6B) | 0.582 | 0.655 | 0.524 | 0.428 | +0.074 [−0.093, +0.254] | 55.4 |
| S2_bge_large (previous production embedder) | **0.690** | **0.698** | **0.614** | 0.434 | +0.085 [−0.092, +0.273] | 54.2 |

- The 8B embedder is not better than bge-large or the 0.6B model on these labels. bge-large has the best graded AUC of any pure-embedding variant.
- Longer context hurts: more of the posting's boilerplate gets embedded.
- The combined table is in `loop/BASELINE_LEADERBOARD.tsv`.

## Re-rank baseline (Llama-3.3-70B-AWQ, production prompt): job 48674409, 2×L40S, vLLM 0.22.1

Setup:
- 12 lists of 24 postings each (the nightly `JOB_SWARM_RERANK_N`). Each list has 8 positives, 6 labeled fit negatives (wrong-field or seniority) and 10 gate-kept background rows graded non-fit. Seed 7.
- Input order is the V0_stored score order, like the nightly head.
- Windows of 5, stride 2, 2 passes: 264 LLM calls per persona, 5.2 s per call, about 23 min.
- The server honors `guided_json`.

| persona | NDCG@12 input → LLM → blend(w=0.15) | NDCG@24 input → LLM | pair acc input → LLM | mean rank apply input → LLM | JSON fail | partial perms |
|---|---|---|---|---|---|---|
| prod (`CANDIDATE_PERSONA` + lanes: what the nightly actually sees, since no resume.tex is reachable on sapelo2) | 0.574 → **0.776** → 0.703 | 0.712 → 0.844 | 0.721 → 0.831 | 11.25 → 4.25 | **0.0%** | 1.1% |
| resume (`_persona_from_tex(resume.tex)` + lanes) | 0.574 → 0.765 → 0.707 | 0.712 → 0.843 | 0.721 → 0.825 | 11.25 → 3.25 | 0.0% | 1.1% |

- **The listwise re-rank is the strongest ranking signal in the pipeline**: +0.20 NDCG@12 over its input order.
- The ±15% blend gives back about 40% of that gain. The blend here multiplies the raw align score. Production blends the full multiplied score, so re-run with `--order-from V0_prodscore` for a production-faithful blend number.
- Persona source makes no difference within noise.
- JSON reliability is not a problem: 0 failures in 528 windows. The 1.1% partial permutations (the model dropped a number) are repaired by `_rank_window`.

## Exact commands

All sapelo2 commands go through the persistent socket: `ssh <jump-host> "ssh sapelo2 '...'"`. The sbatch scripts refuse to start when `[now, now+expected runtime]` overlaps the **23:30–01:30 ET** nightly window (`window_guard.sh`). Limits: ≤2 GPUs, ≤2h, `--ntasks=1`.

```bash
S=/private/tmp/claude-502/-Users-dude-Documents-JobSwarm/274cfe3a-ad86-4492-b5f3-f90c8466546c/scratchpad
H=$S/loop/harness

# 0. sync code to sapelo2 (never touches data/results there)
cd $H && COPYFILE_DISABLE=1 tar czf - --exclude data --exclude results --exclude __pycache__ . | \
  ssh -q <jump-host> "ssh -q sapelo2 'tar xzf - -C /scratch/lmk04992/jseval/harness'"

# 1. (optional) fresh snapshot + copies of deployed code/profile, then rebuild the dataset.
#    A new snapshot changes the background sample, so re-run V0 before comparing.
ssh -q <jump-host> "ssh -q sapelo2 'J=/scratch/lmk04992/jseval; \
  cp -p /scratch/lmk04992/quant_swarm/job_swarm/*.py /scratch/lmk04992/quant_swarm/job_swarm/*.json \$J/prod_code/; \
  cp -p /scratch/lmk04992/quant_swarm/job_swarm/profile/*.md \$J/profile/; \
  cp -p /scratch/lmk04992/quant_swarm/job_swarm/data/profile_cache/profile.{json,npy} /scratch/lmk04992/quant_swarm/job_swarm/data/profile_cache/profile_facets.npy \$J/profile_cache/; \
  /apps/eb/SQLite/3.51.1-GCCcore-15.2.0/bin/sqlite3 -readonly /home/lmk04992/job_swarm/state/job_swarm.db \".backup \$J/db/job_swarm.snap.db\"; \
  cd \$J/harness && sbatch build_dataset.sbatch'"          # batch partition, ~1 min

# 2. embedding eval (1 GPU; L40S usually starts within minutes, A100 queues for hours)
ssh -q <jump-host> "ssh -q sapelo2 'cd /scratch/lmk04992/jseval/harness && \
  sbatch --gres=gpu:L40S:1 --exclude= --mem=48G --cpus-per-task=4 embed_eval.sbatch V0,V0_pooled,R1_resume'"
#    ad-hoc variant without editing the registry:
ssh -q <jump-host> "ssh -q sapelo2 'cd /scratch/lmk04992/jseval/harness && \
  sbatch --gres=gpu:L40S:1 --exclude= embed_eval.sbatch MYTRY \"{\\\"base\\\":\\\"R1_resume\\\",\\\"max_seq\\\":2048,\\\"batch\\\":4}\"'"
#    list registered variants:  python3 eval_embed.py --list  (V0, V0_stored, V0_pooled, V0_facets, V0_prodscore,
#    R1_resume, R2_resume_facets, I1_instruct, I2_instruct_resume, L1_len2048, S1_emb06b, S2_bge_large)
#    V0_stored needs no GPU:  (inside agent_env.sif) python3 eval_embed.py --variant V0_stored

# 3. re-rank eval (2 GPUs; starts vLLM exactly like nightly_analyze.sbatch, then eval_rerank.py)
ssh -q <jump-host> "ssh -q sapelo2 'cd /scratch/lmk04992/jseval/harness && \
  sbatch --gres=gpu:L40S:2 --exclude= --export=ALL,PERSONAS=\"prod resume\" \
    rerank_eval.sbatch /data/models/llama-3.3-70b-instruct-awq --tag llama33'"
#    default GPUs are A100:2 with the nightly's bad-driver exclude list; L40S gets util 0.92 + max-model-len 16384 automatically
#    other models: /data/models/qwen3-next-80b-a3b-instruct-fp8 (H100/B200/L40S only; vllm2 sif), /data/models/dianjin-r1-32b
#    prompt iteration: --prompt-file /scratch/lmk04992/jseval/harness/prompts/<new>.txt --tag llama33_p1
#    input order: --order-from V0_stored (default) | <any embed variant> | random ; lists: --lists 12 --n-pos 8 --n-neg 6 --n-bg 10

# 4. pull results and compare locally (no GPU): paired bootstrap against V0
ssh -q <jump-host> "ssh -q sapelo2 'cd /scratch/lmk04992/jseval/results && tar czf - *.json *.tsv'" | tar xzf - -C $S/loop/mirror/results
cd $H && JSEVAL_ROOT=$S/loop/mirror python3 rescore.py V0 R1_resume MYTRY --vs V0 --boot 1000
cat $S/loop/mirror/results/leaderboard.tsv $S/loop/mirror/results/rerank_leaderboard.tsv

# 5. more labels -> rescore everything without re-embedding
#    edit inputs/bg_grades.json (key = doc_id[:10]); then step 0 + step 4
```

Status and cleanup: `squeue -u lmk04992 -n jseval_embed,jseval_rerank,jseval_build` and `scancel <id>`. Logs are in `/scratch/lmk04992/jseval/logs/`, with the vLLM server log at `rerank_vllm_<jobid>.log`.

## Loop protocol

1. Add a variant to `VARIANTS` in `eval_embed.py`, or pass `--spec`. For the re-rank, add a prompt file. Never edit `V0`.
2. Run it, then run `rescore.py --vs V0`. A variant **wins** only if ΔNDCG@12 on `gated_bgfix` has a 90% CI above 0 and `auc_fit_labeled_all` does not drop. Also report `auc_rel_vs_seniority`, since that is where production is weakest.
3. A winner becomes a patch under `scratchpad/loop/` against `scratchpad/code/`, never deployed code. Record its leaderboard row.
4. Guard against overfitting: 69 + 36 + 51 labels is small. Before claiming a win, add ~30 fresh hand grades from a new snapshot and confirm the delta holds.
