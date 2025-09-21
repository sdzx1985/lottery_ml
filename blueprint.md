# FINAL_BLUEPRINT — Powerball & Mega Millions Simulation System
> **Purpose:** Combine ML-lite scoring and large-scale simulations to produce reliable Top-N number combinations per game (Powerball / Mega Millions), with strict reproducibility, incremental updates, and app-ready exports.

---

## 1) Vision & Scope

- **Games are fully independent**: Powerball (PB) and Mega Millions (MM) share architecture but maintain separate rules, configs, states, and artifacts.
- **Two pillars**:
  1. **ML-lite Scoring** (rules + weighted features like frequency, recency, gaps, basic patterns)
  2. **Monte Carlo Simulation** (large draws to enrich candidate diversity and stabilize ranking)
- **Ensemble**: Normalize and combine ML-lite score with simulation frequency to rank and output **Top-N** combinations.
- **Operation**: Incremental (online-ish) updates per new draw; periodic high-budget refreshes.
- **Output**: App-ready JSON/CSV with per-combination sub-scores (ml_score, sim_score, ensemble_score).

---

## 2) Execution Flow (User UX & CLI)

We support **both** interactive menu and CLI arguments:

- **Interactive (no args)**  
  1) Select function: `[1] predict` / `[2] check`  
  2) Select game: `[1] powerball` / `[2] megamillions`  
  3) Run selected pipeline with prompts for any extra options (e.g., sample size mode: dev/ops).

- **CLI (with args)**  
  - `python main.py predict powerball`
  - `python main.py check megamillions`

**Responsibilities**
- `main` : Input/flow control (menu or args), routing to feature modules.
- `core/predict` : Simulation+scoring+ensemble+rank → export Top-N.
- `core/check` : Compare provided winning draw(s) vs last prediction set(s); compute hit metrics.
- `games/*` : Game-specific rules (number ranges, draw schema), config keys, loaders/validators.

> **Cursor Guardrail:** Implement interactive + CLI dual-mode. If args provided, run directly; else open menu. No business logic in `main`; only routing and minimal validation.

---

## 3) Data Layer & Validation

**Inputs**
- Historical draw CSV per game (validated schema): date, white balls (sorted), bonus ball, optional jackpot/meta.
- Config per game (YAML/JSON): weights, normalization params, sampling defaults, file paths.

**Validation Rules**
- Number ranges per game (PB: 1–69 + PB 1–26; MM: 1–70 + Mega 1–25).
- No duplicates among white balls; sorted ascending.
- No missing/invalid fields; dates strictly increasing (or strictly validated with draw_id).

**Feature Builders**
- Frequency (raw and decayed), recency (last_seen_index), gap stats, simple co-occurrence if needed (optional).
- All feature definitions and weights **must** be in config, not hard-coded.

---

## 4) State Management (Checkpoints)

**Goal:** Fast incremental updates, robust recovery, reproducible runs.

**Storage Strategy (Laptop-friendly)**
- **Primary**: SQLite (`state/db/lotto_state.sqlite`) for state/meta/params, ACID transactions.
- **Aggregates**: Parquet files for heavy tabular artifacts (histograms, candidate pools).
- **Optional**: Flat JSON checkpoints (compressed) for human-readable snapshots.

**Directory Layout**
project_root/
├─ data/ # raw CSVs (inputs)
├─ config/ # per-game configs (YAML/JSON)
├─ state/
│ ├─ db/lotto_state.sqlite
│ ├─ powerball/checkpoints/...
│ └─ megamillions/checkpoints/...
└─ artifacts/
├─ powerball/runs/<timestamp>/{topN.json, hist_numbers.parquet, run_meta.json}
└─ megamillions/runs/<timestamp>/...

**SQLite Tables (concept)**
- `state_meta(game, version, updated_at, upto_draw_id, config_hash, rng_seed)`
- `counts_numbers(game, number, count, last_seen_index, decayed)`
- `counts_bonus(game, number, count, last_seen_index, decayed)`
- `model_params(game, key, json_value)`
- `runs_history(run_id, game, created_at, samples, config_hash, seed, notes)`
- `events_log(id, game, draw_id, draw_date, payload_json, created_at)` *(optional but recommended)*

**Update Cycle**
1. Append event (new draw).  
2. Transactional update of counts/recency/decay + model params (if any).  
3. Commit → atomic checkpoint (or JSON tmp+rename).  
4. (Optional) Run simulation and export artifacts.  

**Reproducibility Keys**
- Every artifact includes: `rng_seed`, `config_hash`, `upto_draw_id`, timestamps.

**Retention**
- Keep latest state + periodic snapshots.
- Store only **aggregates** (Top-N, histograms); no raw per-trial samples.

---

## 5) ML Strategy

**Baseline (Phase 1 — ML-lite)**
- **Scoring = Σ(weight_k × feature_k)** across features: raw frequency, decayed frequency, recency, gap statistics, simple patterns.
- Config-driven weights (e.g., `w_freq`, `w_recency`, `w_pattern`), normalization bounds in config.
- Incremental updates: adjusting frequencies/recency/decay per new draw is O(1) per number → trivial on a laptop.

**Advanced (Phase 2 — Optional)**
- **XGBoost/LightGBM** as a stronger scorer on engineered features.  
  - Data volume is small (≈1.8k draws), so **batch retraining is fast** on a laptop.  
  - Online learning is not strictly necessary; warm-start or periodic retrain is fine.

**Research (Phase 3 — Optional)**
- **Small MLP** (2–3 layers) if exploring nonlinear patterns.  
  - Risk of overfit due to small data; keep simple; few epochs; strong validation.

**Laptop Feasibility**
- Phase 1: trivial.
- Phase 2: also trivial (fast batch retraining).
- Phase 3: feasible with CPU; GPU not required for tiny models.

---

## 6) Simulation Engine

**Purpose**
- Expand candidate diversity and stabilize ranking; not to store raw trials.

**Scales & Modes**
- **Dev Mode:** 0.2–2.0 million samples (fast iteration).
- **Ops Mode:** 5–20 million samples depending on stability needs.

**Performance Principles**
- Vectorized sampling (NumPy), no Python loops per trial.
- Multiprocessing/batching; accumulate histograms incrementally.
- Consider **Numba** or compiled kernels if needed.
- Optional **QMC (Sobol/Halton)** to improve convergence with fewer samples.

**Early-Stop / Stability**
- Track Top-N churn (rank swaps); if below threshold over K batches → stop early.

**Candidate Pool Reuse**
- Keep a rolling candidate pool; on each run, **reweight & resort** by new ML-lite scores, then **top-up** with fresh samples where diversity is lacking.

---

## 7) Ensemble & Ranking

**Normalization**
- Normalize ML-lite scores and SIM frequencies separately (config-defined min/max or robust scaling).

**Fusion**
- `ensemble = α * ml_norm + (1 - α) * sim_norm` (α in config).
- Tie-breaking, duplicate prevention, sorting rules are deterministic and documented.

**Outputs**
- **Top-N list** with `numbers[]`, `bonus`, `ml_score`, `sim_score`, `ensemble_score`.

**Export Schema (JSON example)**
```json
{
  "game": "powerball",
  "generated_at": "2025-09-21T12:00:00Z",
  "config_version": "v1.0.0",
  "upto_draw_id": "PB-2025-09-20-001",
  "seed": 42,
  "results": [
    {
      "numbers": [1, 5, 19, 27, 44],
      "bonus": 12,
      "ml_score": 0.71,
      "sim_score": 0.64,
      "ensemble_score": 0.68
    }
  ]
}
8) Check Function (Hit-Rate & Accuracy)
Use Cases
	•	Historical check (backtest): At each historical step, what would our Top-N have hit?
	•	Operational check: After user inputs the latest winning draw, compute hit metrics against the last prediction set.
Metrics
	•	Exact match counts, partial hits (k-of-5), bonus matches, weighted scores if needed.
	•	Rolling summaries: hit rate over last 30/50/100 draws.

9) Backtesting & Budgeting Strategy
One-off Deep Backtest (Research-grade)
	•	Entire timeline (e.g., 2010 → latest) with sequential updates and per-step evaluation.
	•	Adaptive budget:
	◦	Early segments: small (0.2–1.0M)
	◦	Mid segments: medium (1–5M)
	◦	Recent segments or high-churn steps: high (5–20M)
Operational (Daily/Weekly)
	•	On each new draw:
	1	Incremental feature/state update.
	2	Adaptive simulation:
	▪	Stable Top-N → low budget
	▪	High churn/close scores → increase budget
	3	Weekly full refresh at higher budget for diversity.
Why not 20M × 1,800 every time?
	•	It’s the purest but costly; adaptive/pooled approaches typically reach similar predictive quality with a fraction of compute on a laptop.

10) Reproducibility, Testing, and Drift Control
Reproducibility
	•	Embed rng_seed, config_hash, upto_draw_id into all artifacts.
	•	Seed all RNG entry points at run start.
Testing
	•	Unit tests for validators, samplers, feature builders, normalizers.
	•	Distribution tests: simulated marginals match expected ranges; no rule violations.
	•	Snapshot tests: stable outputs for fixed seed/config over small dev runs.
Drift Control
	•	Config-first policy: weights/thresholds in config only; core logic immutable unless version-bumped.
	•	Change log: any logic change increments config version and updates blueprint.

11) App/Client Integration (Flutter)
UI Expectations
	•	Latest official winning numbers.
	•	Three blocks: ML-lite Top-5, Simulation Top-5, Ensemble Top-10.
	•	Per-combination badges: ML/SIM/Ensemble.
Data Contract
	•	Stable JSON schema as above; CSV parallel optional.
	•	Timestamps in ISO8601 UTC; include upto_draw_id.

12) Operational Procedure (User Input & Incremental Update)
Daily Routine
	1	User inputs the new winning draw (date + numbers + bonus).
	2	System appends event → updates state (frequencies/recency/decay).
	3	Adaptive simulation (budget depends on stability).
	4	Export updated Top-N artifacts.
	5	(Optional) Run check to compute hit metrics on the just-completed prediction cycle.
No need to re-train from scratch; the incremental state is sufficient.

13) Implementation Roadmap
Phase 0 — Project Skeleton & Contracts
	•	Create folders, configs, SQLite schema, minimal validators.
	•	Implement interactive+CLI main flow (routing only).
Phase 1 — ML-lite & Simulation (Dev Mode)
	•	Feature builders; config-driven weights; normalized ML-lite scoring.
	•	Vectorized sampler; histogram; Top-N ranking; dev budgets (≤2M).
	•	State checkpoints; artifacts export; basic tests.
Phase 2 — Operational Mode & Backtesting
	•	Adaptive budgeting; candidate pool reuse; early-stop criteria.
	•	One-off deep backtest with sequential evaluation + metrics.
	•	Weekly high-budget refresh routine; logging & run history.
Phase 3 — Advanced Models (Optional)
	•	XGBoost/LightGBM scorer with engineered features; small MLP experiments.
	•	Compare against ML-lite; keep ML-lite as reliable fallback.
Phase 4 — Hardening & Integration
	•	Snapshot tests; distribution checks; drift alarms.
	•	Finalize JSON/CSV contracts; Flutter integration guide.
	•	Docs completed (README, CONFIG_GUIDE, STATE_CHECKPOINTS, this FINAL_BLUEPRINT).

14) Cursor Implementation Guardrails
	•	Do NOT hard-code game rules/weights; all tunables in config.
	•	Do NOT store raw per-trial simulation samples; only aggregated histograms and Top-N artifacts.
	•	MUST seed all RNGs and record seed/config hash in artifacts.
	•	MUST implement atomic writes: SQLite transactions; JSON tmp+rename.
	•	MUST keep PB/MM completely isolated in state/artifacts.
	•	Prefer vectorization/batching; prohibit per-trial Python loops in core paths.
	•	Expose small, well-named functions; keep main thin and testable.

15) Ethics & Disclaimer
	•	This system is a research/analysis tool; it does not guarantee winnings.
	•	Use responsibly; comply with local laws and platform policies.

16) Definition of Done (DoD)
	1	Independent PB/MM pipelines with validated inputs and configs.
	2	ML-lite scorer + simulation + ensemble + Top-N export, reproducible by seed/config.
	3	Interactive and CLI flows supported; documented.
	4	Incremental state with SQLite + Parquet artifacts; checkpoints and snapshots.
	5	One-off deep backtest completed; operational adaptive budgeting in place.
	6	Tests (unit/snapshot/distribution) and drift controls active.
	7	App-ready JSON schema finalized; README/CONFIG/STATE docs complete.
