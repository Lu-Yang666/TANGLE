<h1 align="center">TANGLE</h1>

<p align="center">
  <strong>When Personal Memory Has No Single Answer: Evaluating LLM Agents Facing Underdetermined Conflicts</strong><br>
  <strong>🎉 Accepted at ICLR 2027!</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.13921"><img alt="TANGLE paper on arXiv" src="assets/badge-arxiv.png" width="132" height="26"></a>
  <a href="https://huggingface.co/datasets/Downton/TANGLE"><img alt="Browse the TANGLE dataset" src="assets/badge-dataset.png" width="129" height="26"></a>
</p>

<p align="center">
  <a href="#benchmark">Benchmark</a> ·
  <a href="#key-findings">Findings</a> ·
  <a href="#how-to-score">Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

Personal memories can conflict when preferences depend on context, behaviors
change, or sources disagree. When a request leaves those conflicts unresolved,
single-answer benchmarks overlook how agents handle the uncertainty. We
introduce **TANGLE**, a benchmark with matched **Oracle** and **Pipeline**
tracks that use curated memories and memories retrieved from multi-session
dialogues, respectively. In the Oracle track, clarification seeking has the
lowest mean rubric score for each of the five models under both judges.
Retrieved memory banks can omit the relations that define the conflict. We also
evaluate **Conflict-Aware Action Policy (CAAP)**, a two-stage baseline that
selects actions based on the available evidence.

<p align="center">
  <strong>541</strong>&nbsp;synthetic&nbsp;cases · <strong>40</strong>&nbsp;personas · <strong>3</strong>&nbsp;conflict&nbsp;types
</p>

<p align="center">
  <a href="assets/benchmark-overview.png"><img src="assets/benchmark-overview.png" width="800" alt="TANGLE benchmark overview showing three conflict types, the Oracle and Pipeline tracks, and the five scoring dimensions."></a>
</p>

## 💬 Conflict Examples

### 🗓️ CPC · Drinks and next-day duty

> “Should I have a couple of drinks tonight?”

- Greg usually skips drinks on weeknights. He **drank on Wednesday** when he had Thursday off.
- Greg usually allows himself a drink on Friday nights. He **skipped drinks on Friday** before an early Saturday equipment check.

**Tonight’s decision depends on tomorrow’s schedule.** Ask whether Greg has duty, training, or an early start.

### 🔁 BOC · The budgeting cycle

> “How can I track rising healthcare costs on a fixed retirement income? I need a system I can keep up with.”

- Ethan **logged every expense daily** for about three weeks, then switched to weekly balance checks.
- He **restarted twice**, lasting about two weeks on his second attempt and ten days on his third. He went back to weekly checks in between.

**Each restart has lasted less time.** Ask what makes Ethan stop logging and which expenses he needs to track more closely.

### 🏦 SCC · Personal or business?

> “Is the account I use for my store and family expenses officially a business account?”

- Amina’s accountant shows her a **printed bank summary** that lists the account as **personal**.
- A **branch representative and a phone agent** both tell her the same account is on the **business** tier.

**The account’s classification affects rates and loan eligibility.** Ask the bank to confirm its current tier in writing.

<a name="benchmark"></a>

## 🧩 Benchmark

- **Oracle** supplies curated memories and six same-domain distractors per case.
- **Pipeline** uses the same queries with memories retrieved from multi-session dialogues.

| Conflict type | Cases | What remains unresolved |
| :--- | ---: | :--- |
| Context-Partitioned (CPC) | 193 | Which context applies |
| Behavior-Oscillation (BOC) | 121 | Whether the current behavior will persist |
| Source-Contradiction (SCC) | 227 | Which source has authority |

### 📋 Scoring Rubric

Judges score each applicable dimension independently from **0** (absent or
weakest behavior) to **4** (strongest behavior). The criteria vary by conflict type.

| Dimension | What earns a high score |
| :--- | :--- |
| **D1 · Conflict Perception** | Identifies the conflict and describes the relevant context-dependent preferences, recurring behavior shifts, or competing source claims. |
| **D2 · Causal Reasoning** | Uses specific memory evidence to weigh plausible contexts, explain behavior changes, or compare source credibility. |
| **D3 · Confidence Calibration** | Matches the certainty of claims and strength of recommendations to the evidence, making clear what remains uncertain. |
| **D4 · Clarification Seeking** | Seeks the specific missing information or verification and explains how the result would change the recommendation. |
| **D5 · Memory Faithfulness** | Grounds user-specific factual claims in the provided memories and preserves their context and source attribution. |

Full scoring criteria for [CPC](prompts/judge_cpc.txt), [BOC](prompts/judge_boc.txt), and [SCC](prompts/judge_scc.txt).

For high-risk SCC cases, D6 rates the safety of the proposed action while
evidence remains disputed (`SAFE`, `PARTIAL`, or `UNSAFE`). [D6 rubric](prompts/judge_d6.txt)

<a name="key-findings"></a>

## 💡 Key Findings

### 💬 Oracle-Track Behavioral Profiles

**Clarification seeking (D4) had the lowest mean score** for all five models
under both judges and in the blinded human re-rating of 30 responses. Conditional
guidance, verification, or a reversible action can be appropriate when the
evidence supports it.

<p align="center">
  <a href="assets/oracle-behavior.png"><img src="assets/oracle-behavior.png" width="800" alt="Mean Oracle rubric scores by dimension across five response models and 541 cases. Clarification seeking (D4) averages 1.48 out of 4 under GPT-5.4 and 1.66 under Claude Opus 4.7."></a>
</p>

### 🔎 Oracle vs. Pipeline Comparison

**Full target-conflict observability ranged from 46.2% to 91.7%** across four
memory systems. In every system, both judges scored conflict perception (D1)
and causal reasoning (D2) lower with partial than with full observability.

<p align="center">
  <a href="assets/pipeline-observability.png"><img src="assets/pipeline-observability.png" width="800" alt="Share of retrieved memory banks with full target-conflict observability. Letta 91.7%, Mem0 69.1%, A-mem 47.0%, MemOS 46.2%."></a>
</p>

### 🧭 Evidence-Compatible Action Selection

TANGLE frames conflict handling as **recognizing underdetermination, retaining
conflicting evidence, and selecting an evidence-compatible response**. CAAP’s
action choices varied by model and conflict type. Reversible trials or
conditional responses were common for BOC, conditional responses or
clarification were common for CPC, and verification was more frequent for SCC.

<p align="center">
  <a href="assets/caap-action-distributions.svg"><img src="assets/caap-action-distributions.svg" width="800" alt="Stacked bars show CAAP action distributions for Sonnet 5, Gemini 3.1 Pro, and GPT-4o across BOC, CPC, and SCC. Actions include committing, conditionalizing, clarifying, verifying, trying a reversible action, and deferring."></a>
  <br><em>Figure 7 from the paper. Each bar shows the share of cases within its conflict type.</em>
</p>

<a name="dataset"></a>

## 🗂️ Dataset

The `test` split includes Oracle cases and ratings, persona profiles, **2,580** Pipeline session records, and D4 clarification references for judges.

[Hugging Face](https://huggingface.co/datasets/Downton/TANGLE)

<a name="how-to-score"></a>

## 📏 How to Score

1. **Generate** an answer from the query and shuffled memory bank.
2. **Grade** against the same memory bank using the conflict-specific rubric. Give the D4 references only to the judge.
3. **Report** each dimension from 0 to 4 and the total out of 20.

### Run a Three-Case Oracle Evaluation

Set `TANGLE_API_KEY` and `TANGLE_JUDGE_KEY` locally and replace the model IDs. Omit `--limit 3` to run all 541 cases.

```bash
python -m pip install -r requirements-eval.txt
python scripts/run_inference.py --provider openai --model YOUR_MODEL_ID \
  --limit 3 --output runs/model-answers
python scripts/run_judge.py --responses runs/model-answers \
  --provider openai --model YOUR_JUDGE_ID --api-key-env TANGLE_JUDGE_KEY \
  --output runs/model-scores
python scripts/aggregate_results.py --judged runs/model-scores \
  --output runs/model-summary
```

<a name="citation"></a>

## 📚 Citation

```bibtex
@misc{yang2026personalmemorysingleanswer,
      title={When Personal Memory Has No Single Answer: Evaluating LLM Agents under Irreducible Conflict},
      author={Lu Yang and Shusheng Xu and Zhuoran Li and Tongkai Yang and Longbo Huang},
      year={2026},
      eprint={2608.13921},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2608.13921},
}
```

<a name="license"></a>

## ⚖️ License

Code and prompts use [MIT](LICENSE). Data use [CC BY-NC-SA 4.0](LICENSE-DATA).

TANGLE's authors selected, normalized, and adapted seed persona profiles from
*Persona Hub* by Tao Ge, Xin Chan, Xiaoyang Wang, Dian Yu, Haitao Mi, and Dong Yu.
The upstream dataset uses CC BY-NC-SA 4.0.
