# Avito ML Cup 2026 — Plateau Forensics, CPU Validation Probes & Top-1 Roadmap

*Date: 2026-11-30 | Best Public LB: `v053d_live_slg` = **`0.4030580`** | Target: **`0.405+` (Top 1)** | Uploads close: **2026-12-08 20:59 UTC** (Team merge deadline: **2026-12-01**)*

---

## 1. Executive Bottom Line

- **Where we actually stand:** Our best Public LB score is **`0.40306`** (`configs/v053d_live_slg.json`). Accounting for best-of-$N$ selection across near-copy submissions (paired Public click-noise SE `0.0003–0.0005`), our true underlying Public level is roughly **`0.4028`**.
- **The gap to `0.405+`:** Reaching **`0.405+`** reliably requires **`≈ +0.002` real gain** (`~+0.0022` over true level). **No single measured modeling lever in the codebase or data is worth `+0.002` on its own.**
- **Realistic path to Top 1:** Stack **3–4 genuinely orthogonal `+0.0003–0.0008` gains** (next-gen `NI` neural rankers with P0 bug fixes, clean de-noised blending, history stitching / clean function-matching / lag-matched cooldown) **+ disciplined submission/selection hygiene**.
- **Public vs. Private asymmetry (critical for final ranking):** Final prizes are decided on **Private LB (70% of test, 20,033 feeds)**, which has **lower future-observation density** (`14.7%` `has_fut` decaying to `7.9%` on Day 3 and `1.8%` in the last 2h vs. `25.4%` on Public) and **staler popularity statistics** (`11.23d` lag vs. `9.34d` Public and `5.7d` val). One of our two final submissions **must be explicitly Private-robust**.

**Decisive CPU Probe Verdicts (Nov 30):**
- **P0-1 (Stage-2 / Overlay De-noising):** **KEEP Stage-2; use clean S2 (`~hit_feed`, no `1e3·hits`) for hygiene (`EV ≈ 0`).** `val_clean` (`0.40753`) already excludes the `+1e3·hits - 3·neg` overlay, and dropping S2 hurts every slice (`-0.00019 ± 0.00032` all, `-0.00051` priv, `-0.00063` late).
- **P0-2 (Residual-Tree Data Scaling, 25%→50%→100% of 292k feeds):** **CLOSE `A3` (533k tree scale-up).** `R6_XGB_d6` is already data-saturated by 73k–146k feeds (`50%→100%`: `on_L6M6 = +0.00004 ± 0.00042`, feed-weighted OOF `repl_rv = +0.00006`).
- **P0-3 (Meta-Ranker Data Scaling on Val):** **DEMOTE `A2` meta-ranker to Tier B.** Residual LightGBM `lambdarank` improves sharply with data (`+0.00395`, `+0.00258 ± 0.00087`), but remains **`-0.00217 ± 0.00075`** below the linear `v053d` blend at 100% of val (`< -0.0003` threshold).

---

## 2. Empirical Evidence Table (Audit + P0-1 / P0-2 / P0-3)

### 2.1 Corrected `v053d` Component Val Ladder (Full-List NDCG, Clean — No Hits Overlay)

| Stage / Component | Val All (14,423) | Public-Weighted | Private-Weighted | Marginal Δ All |
|---|---:|---:|---:|---:|
| `s1_44a` only (legacy neural/tree base) | `0.39829` | `0.39570` | `0.40174` | — |
| `MT + NI` Stage-1 ensemble (train-only, `ftw=0.0`) | `0.40395` | `0.40130` | `0.40717` | `+0.00566` |
| `+ FT (0.50)` (5-fold val fine-tune mix) | `0.40437` | `0.40146` | `0.40711` | `+0.00042` |
| `+ rv` (4-family 292k residuals: `r1_cb + r1_xg + tsg_s + lupi_old`) | `0.40587` | `0.40224` | `0.40754` | `+0.00150` |
| `+ CP` (`wcp0`: `cp5 + fj9` Counter-Physics) | `0.40699` | `0.40347` | `0.40866` | `+0.00112` |
| `+ live` (`0.45·LG_ENS3 + 0.35·SLG_all`) | `0.40733` | `0.40382` | `0.40899` | `+0.00034` |
| `+ S2` (5-seed bagged linear QSM; **already free of hits overlay**) | **`0.40753`** | **`0.40412`** | **`0.40950`** | `+0.00020` |

### 2.2 Ceiling, Physics, Blend, Diversity & Noise Measurements

| Audit Area | Key Measurement | Implication |
|---|---|---|
| **Oracle on `has_fut` rows** | Oracle labels on `has_v` rows (`10.8%` of val rows, `10.5%` of clicks) → **`0.48535` (`+0.078`)** (`+0.067` promote clicks, `+0.012` demote non-clicks). | The *oracle* ceiling on future-observed items is huge, **not** because CP models are weak, but because `f5` itself is noisy. |
| **CP & `f5` Physical Ceiling** | Warm `has` rows: `AUC_cp = 0.583`, capturing **`0.69%`** of residual logloss. Cold `has` rows: `AUC_cp = 0.79` (`10.8%` residual logloss), but only **60 cold clicked `has`-rows** (of 21,983 total clicks). By next-obs gap on warm items: `[16m,1h)` `P(Δf5>0\|y=1)=0.121` vs `0.069`; `[1h,3h)` `0.201` vs `0.134`; `[3h,12h)` `0.400` vs `0.303` ⇒ **`LR ≈ 1.5–1.75`**, `CP AUC ≈ 0.60` in every bin vs raw `Δf5` AUC `0.56–0.58`. | **Counter-Physics is already at the physical information ceiling of the `f5` channel.** Further CP feature/architecture iterations (`v13+`) cannot unlock meaningful LB gains. |
| **Blend Scale Sensitivity** (vs `s1+rv+cp+lv = 0.40733`) | `rv×0.5: -0.00066±0.00041`, `rv×1.5: -0.00086`, `rv×2.0: -0.00241`; `cp×0.8: -0.00008`, `cp×1.25: -0.00065±0.00023`, `cp×1.5: -0.00107`; `live×0: -0.00035`, `live×2: -0.00018`; `s1×0.8: -0.00059`, `s1×1.2: +0.00018±0.00029`. | Component blend knobs are already sitting at their val optimum; tuning multipliers further has zero headroom. |
| **Ensemble Diversity & Weight Overfit** | Mean pairwise within-feed corr across 18 Stage-1 members = **`0.958`** (`min = 0.938`); best single `MT20 = 0.40318` vs ensemble `0.40395`. Equal weights over 18 members: **`-0.00113 ± 0.00045`**. User-5-fold CV-fitted QSM weights: **`-0.00075 ± 0.00054`** vs hand weights (`0.40658` vs `0.40733`), and CV allocates top weight to `NI4` (~22%), `MT20` (~14%), `MT7` (~10%), `MT22` (~9.5%), `MT19` (~9.8%) — members "banned" after single noisy Public reads! | Hand weights carry material **in-sample optimism on val**, and single-read LB bans discarded models that out-of-fold QSM prefers. |
| **Weekend / Hour Priors** (`R90` random train feeds, `L1–L6` base, held-out Sep 13–19) | Category bias: `+0.00005 ± 0.00016`; `category × weekend`: **`-0.00057 ± 0.00035`** on weekend feeds (`-0.00016 ± 0.00017` weekday); `category × hour`: **`-0.00030 ± 0.00019`**. | The all-weekend Public split is **not exploitable** via calendar or category priors. |
| **Earlier Pilots & Overlays** | Transductive CP-soft-label FT (`MT18`): `CP − CTRL = +0.00016 ± 0.00031` (**closed**). Hivaze controlled Public A/B on same-user later-feed hits: `0.392820 → 0.392819` (**`0.000000`** change). | Same-user hit/neg overlays are worth ~0 on Public and harmless at test time; transductive CP-FT does not generalize. |
| **Measurement Noise** | Public click-redraw paired SE = **`0.0003–0.0005`**; most post-`v046c` decisions were `\|Δ\| < 0.0003`; empirical "laws" were fit on 2–6 submissions; best-of-$N$ selection inflates `0.40306` by ~`+0.0002–0.0003`. | Single-submission Public reads `< 0.0006` cannot reliably separate candidate changes. |

### 2.3 P0-1: Stage-2 / Overlay De-noising Probe

Verified `max|r['vc'] - (base + s2_o)| = 0.00e+00` (`hit_feeds = 25` / `14,423` = `0.17%`, `hits_v = 38`, `neg_v = 94`). All paired Δ vs `(a) base + s2_o` use user-clustered SE:

| Variant | Val All | Δ All (±SE) | Δ Public (±SE) | Δ Private (±SE) | Δ Late (±SE) | Δ `~hit_feed` (±SE) |
|---|---:|---:|---:|---:|---:|---:|
| **(a) `base + s2_o` (`v053d vc`, already no hits)** | `0.40753` | *ref* | *ref* | *ref* | *ref* | *ref* |
| **(b) `base` (drop S2)** | `0.40733` | `-0.00019 ± 0.00032` | `-0.00030 ± 0.00040` | `-0.00051 ± 0.00049` | `-0.00063 ± 0.00058` | `-0.00019 ± 0.00032` |
| **(c) `base + s2_clean` (`~hit_feed`, no `1e3·hits`)** | `0.40755` | **`+0.00002 ± 0.00004`** | `+0.00003 ± 0.00004` | `+0.00004 ± 0.00005` | `+0.00000 ± 0.00001` | `+0.00002 ± 0.00004` |
| **(d) `base + s2_nohits_all` (all feeds, no `1e3·hits`)** | `0.40764` | `+0.00012 ± 0.00010` | `+0.00014 ± 0.00011` | `+0.00012 ± 0.00012` | `+0.00010 ± 0.00011` | `+0.00012 ± 0.00010` |
| *(ref) `base + s2_o + 1e3·hits - 3·neg`* | `0.40854` | `+0.00101 ± 0.00022` | `+0.00085 ± 0.00023` | `+0.00071 ± 0.00021` | `+0.00038 ± 0.00027` | `+0.00000 ± 0.00000` |

- `corr(s2_o, s2_clean) = 0.999974` (`std = 0.03245` for both). Note: `(d)` is NOT adopted because keeping `hit_feeds` without `1e3·hits` allows S2 to upweight non-LUO `XQv` columns (`vt3_ht1_lcnt` / `v4_h1_*`) that spike on `hits_v` (`DEEP_AUDIT_AND_BREAKTHROUGHS.md`, P1.5).
- **Takeaway:** Keep S2 (mildly positive across every slice, within ~1 SE) and fit with `(c)` `~hit_feed` & no `1e3·hits` for hygiene (`EV ≈ 0`).

### 2.4 P0-2: Residual-Tree Data-Scaling Curve

Exact `R6_XGB_d6` (`2` seeds, `950` rounds, `336` clean-orth features on un-memorized `L6+M6` margin, `L6+M6 val NDCG = 0.39626`) trained on nested `25%` / `50%` subsets vs saved `100%` (`val_R6_XGB_d6.npy`):

| Train Frac | Feeds | (i) `on_L6M6` ΔALL (±SE) | `on_L6M6` Pub / Priv | (ii) `repl_rv` OOF Δ (±SE) | Halves `012→34` / `34→012` (unweighted mean) | `corr` vs 100% |
|---:|---:|---:|---:|---:|---:|---:|
| **25%** | 73,028 | `+0.00331 ± 0.00078` | `+0.00318` / `+0.00315` | `-0.00116 ± 0.00047` | `-0.00123 (w=1.00)` / `-0.00112 (w=0.75)` (`-0.00117`) | `0.8326` |
| **50%** | 146,031 | `+0.00315 ± 0.00077` | `+0.00262` / `+0.00235` | `-0.00100 ± 0.00047` | `-0.00146 (w=1.25)` / `-0.00070 (w=0.75)` (`-0.00108`) | `0.9119` |
| **100%** | 292,754 | `+0.00320 ± 0.00074` | `+0.00281` / `+0.00250` | `-0.00095 ± 0.00046` | `-0.00071 (w=1.00)` / `-0.00110 (w=0.50)` (`-0.00091`) | `1.0000` |

- **50% → 100% scaling delta:**
  - Metric (i) `on_L6M6`: **`+0.00004 ± 0.00042`** (completely flat across a 4× increase from 73k → 293k feeds!).
  - Metric (ii) `repl_rv` feed-weighted OOF: **`+0.00006`** (total 4× gain only `+0.00021`; single `R6_XGB_d6` remains `-0.00095` below the 4-paradigm `rv` blend). *(The unweighted 40%/60% half-mean moved `+0.00017` solely because the 40% half flipped its discrete grid weight `w` from `1.25 → 1.00`, while the larger 60% half degraded by `-0.00040`.)*
- **Verdict:** **CLOSE `A3` (533k-feed residual-tree scale-up).** The bottleneck for residual trees is model/feature diversity, not training feed count beyond ~150k.

### 2.5 P0-3: Meta-Ranker Data-Scaling Curve on Val

5-fold user-grouped (`fold42`) LightGBM `lambdarank` (`num_leaves=15`, `lr=0.03`, `400` rounds, `min_data_in_leaf=200`, 27 features: 18 train-only Stage-1 `fz` + `s1_44a_fz` + `rv, cp, lv, log(M), h_v, fr_v, has_v, cat_share`) vs in-sample-tuned linear hand blend (`s1 + rv + cp + lv = 0.40733`):

| Variant | Train Frac (Feeds/Fold) | Abs Val NDCG | Δ All vs Hand (±SE) | Δ Public (±SE) | Δ Private (±SE) | Δ Late (±SE) |
|---|---:|---:|---:|---:|---:|---:|
| **A (scratch)** | 25% (2,868) | `0.39598` | `-0.01135 ± 0.00118` | `-0.01212 ± 0.00147` | `-0.01238 ± 0.00179` | `-0.00908 ± 0.00216` |
| **A (scratch)** | 50% (5,735) | `0.40052` | `-0.00682 ± 0.00098` | `-0.00608 ± 0.00117` | `-0.00543 ± 0.00139` | `-0.00490 ± 0.00171` |
| **A (scratch)** | 100% (11,470) | `0.40328` | `-0.00405 ± 0.00086` | `-0.00484 ± 0.00105` | `-0.00506 ± 0.00126` | `-0.00354 ± 0.00143` |
| **B (residual on hand)** | 25% (2,868) | `0.39864` | `-0.00869 ± 0.00107` | `-0.00832 ± 0.00122` | `-0.00761 ± 0.00143` | `-0.00769 ± 0.00196` |
| **B (residual on hand)** | 50% (5,735) | `0.40259` | `-0.00475 ± 0.00089` | `-0.00382 ± 0.00104` | `-0.00298 ± 0.00126` | `-0.00450 ± 0.00161` |
| **B (residual on hand)** | 100% (11,470) | `0.40516` | **`-0.00217 ± 0.00075`** | `-0.00229 ± 0.00085` | `-0.00200 ± 0.00099` | `-0.00112 ± 0.00127` |

- **Scaling slope (`B`):** `25%→50% = +0.00395`, `50%→100% = +0.00258 ± 0.00087` (`avg = +0.00326` per doubling), confirming that a non-linear tree stacker is **severely data-starved** on 11.5k val feeds.
- **Verdict:** **DEMOTE `A2` meta-ranker to Tier B** (`B@100 = -0.00217 < -0.0003` threshold; note hand weights carry ~`+0.00075` in-sample optimism, so `B` still trails even a fair CV linear blend by `~-0.0014` at 11.5k feeds).

---

## 3. Root-Cause Diagnosis: What We Are Doing Wrong

1. **(a) Over-reusing a single 14.4k-feed `val` set for everything:** The exact same 14,423 feeds are simultaneously used for 5-fold neural FT, Stage-2 Linear QSM, Stage-1 ensemble weights, CP scaling/calibration, ItemEB, and 5-gate model selection. Our CV-weight check proved this adds ~`+0.00075` of in-sample optimism to hand-tuned weights alone, while P0-3 shows 11.5k training feeds cannot even support a lightweight tree meta-ranker without heavy variance.
2. **(b) Public single-read bans and 2-to-6-point "laws":** Public click-redraw SE between near-copies is `0.0003–0.0005`. Banning `MT20`, `MT22`, `NI4`, or `LG2_clean` on single Public deltas of `-0.00016` to `-0.00032`—or extrapolating exact `0.2823` QSM-to-LB laws from 2 transitions and `df5/dcp` monotonicity from 6 points—is fitting noise. Out-of-fold QSM weights explicitly *prefer* `NI4`, `MT20`, `MT22`, and `MT19`.
3. **(c) Structural mismatch between `val`, `Public`, and `Private`:** `val` has 2 non-contiguous days (`10.8%` `has_fut`, `5.7d` popularity lag), `Public` has 1.5 contiguous weekend days (`25.4%` `has_fut`, `9.34d` lag), and `Private` has 2.5 contiguous weekday days (`14.7% → 7.9% → 1.8%` `has_fut`, `11.23d` lag). Future-density signals (`LG`, `CP`) behave completely differently across the three splits, and val-only optimization systematically under-protects Private lag.
4. **(d) Over-investing in a physically capped channel (`f5` Counter-Physics):** Warm `f5` increments carry only `LR ≈ 1.5–1.75` (`AUC_cp ≈ 0.58–0.60`, `0.69%` of residual logloss), and cold `f5` clicks with future observations are only `60 / 21,983` clicks (`0.27%`). Repeatedly rebuilding CP (`v5 → v12`, `fj9 → fj12`) chases diminishing noise past the physical ceiling.
5. **(e) Near-duplicate Stage-1 members + in-sample weight tuning:** Mean pairwise correlation across our 18 Stage-1 rankers is **`0.958`** (`min = 0.938`), so the 18-model ensemble adds only `+0.00077` over the single strongest model (`MT20 = 0.40318 → ens = 0.40395`). Adding more tweaks of the same `MuonTabR` architecture without genuinely new supervision or model families hits a hard diversity wall.
6. **(f) Analysis bugs slipping into decision tables without reproduction checks:** Even during this audit, double-subtracting `1e3·hits - 3·neg` from an already-clean `vc` fabricated a `-0.00039` drop and inverted the apparent sign of Stage-2 until P0-1's sanity check (`max|r['vc'] - (base + s2_o)| = 0`) caught it. Earlier pipelines had similar silent bugs (e.g., `FT_clean42` silent no-op, triple-normalized `g16ref`, dead `drop_raw_idx`, `prod_order_aux` cancellation on random batches — documented in `DEEP_AUDIT_AND_BREAKTHROUGHS.md`). Every probe and builder change must enforce exact reproduction and sanity assertions.

---

## 4. Stop Doing Immediately

- **STOP** building `Counter-Physics v13+` / `F5Traj v13+` — the `f5` channel is at its physical ceiling.
- **STOP** banning models or features based on single Public LB reads with `|Δ| < 1 SE` (`< 0.0004–0.0005`).
- **STOP** training more same-family `MuonTabR` variants without genuinely distinct supervision (`NI` causal next-item), architecture, or P0 bug fixes.
- **STOP** micro-tuning Stage-1/Stage-2/blend multipliers on the reused 14.4k `val` set.
- **STOP** scaling single-family residual GBDT rows to `533k` feeds (`P0-2`: saturated by 73k–146k).
- **STOP** trusting any analysis script or metric table without bit-exact reproduction sanity checks and hits-free evaluation.

---

## 5. Prioritized Research & Experimentation Roadmap (Nov 30 → Dec 8)

| ID | Initiative | Status / Tier | Expected Public Δ | Compute Cost | Risk | Supporting Evidence | Kill Criterion | Target Window |
|---|---|---|---:|---|---|---|---|---|
| **S2** | **Disciplined Submission & Selection Protocol** | **IMMEDIATE (Policy)** | Protects `+0.0002–0.0005` from selection/ban errors | Zero compute | Zero | Public paired SE = `0.0003–0.0005`; best-of-$N$ inflated `0.40306` by ~`+0.0002–0.0003`; single-read bans hurt CV-preferred models. | Submit ONLY when predicted Δ ≥ **`+0.0006`** (or planned finals). Never ban on `\|Δ\| < 1 SE`. Reserve final 2 picks = **Best Expected Public** + **Best Expected Private**. | **Nov 30 – Dec 8** |
| **S3** | **Pipeline De-noising** (shrink Stage-1 weights halfway toward CV-fitted / regularized equal; keep clean S2 `~hit_feed`, no `1e3·hits`) | **Tier S (CPU Ready)** | **`0` to `+0.0002`** (variance & Private-risk reduction) | `< 10 min` CPU | Very Low | P0-1: clean S2 `~hit_feed` matches `s2_o` (`+0.00002 ± 0.00004`, `corr=0.99997`); CV QSM weights expose `+0.00075` in-sample hand-weight optimism and favor `NI4/MT20/MT22/MT19`. | Reject shrinkage if strict `late` QSM worsens by `> +0.0003` or `poplight` share drops below `30%`. | **Nov 30 – Dec 1** |
| **A1** | **`NI`-Family Generation 2 (Bug-Fixed, Diverse Views)** — 2–3 new `NextItemCrossSetRanker` members (`full_g16`, true lag-proof `poplight + pre_fe_noid`, `edge/dcn-hybrid`) with P0 fixes from `DEEP_AUDIT_AND_BREAKTHROUGHS.md`: clean `build_pseudo_batch` (5 bugs), `TabM` no-WD `r/s`, `prod_order_aux / max_feeds`, equal-feed FT `/ max_feeds`, `fp32` `f1..f5` (`1e-5` sentinel), `log1p(ctx21)` + `et==1` up to `256` | **Tier A #1 (Primary GPU Bet)** | **`+0.0003` to `+0.0006`** | **~15 GPU-h** (~5h × 3 models on RTX 6000 Ada / A100) | Low–Med | **Only Stage-1 family LB-confirmed twice in a row** (`v049→v053a +0.00039`, `v053a→v053b +0.00025`, exact QSM→LB conversion); `NI4` already achieves all-time solo `late QSM = 3.69672` and lowest `corr(v049)=0.9652`. | **Kill** after first member if pool Δ `< +0.0002` on val `late` slice OR `late QSM` improves by `< -0.0008`. | **Dec 1 – Dec 3** |
| **B2** | **History Stitching Across Multi-Snapshot Users** (recover the 21.8% evicted events beyond `h=256` from earlier train/val snapshots of the same user, strictly causal) | **Tier B #1 (High-ROI Feature Upgrade for A1)** | **`+0.0002` to `+0.0004`** | `< 1h` CPU prep + folded into A1 GPU | Low | Earlier CPU probe measured `+0.0025` on 2,087 affected val feeds (`+0.0003` overall) from evicted older history events (`docs/results.md:182–183`); directly feeds `NI`'s causal next-item history encoder. | **Kill** if stitched history fails to improve standalone `NI` `late QSM` vs un-stitched control. | **Dec 1 – Dec 2** |
| **B1** | **Clean Function-Matching Distillation (`FM-KD`)** — uniform candidate sub-feeds (preserving positive rate!) + cropped histories, recomputing within-feed `z`/`pct` AND re-scoring each variant live with the teacher | **Tier B #2 (GPU)** | **`+0.0002` to `+0.0005`** | ~5–8 GPU-h (1–2 runs) | Medium | Hivaze's #2 un-run high-ceiling idea (`12-why-the-score-stopped.md`); previous failure used biased sub-lists (1.88 pos/list vs 1.22) and stale full-feed teacher logits. Breaks 10-epoch fixed-list memorization. | **Kill** if 1st clean FM-KD student trails standard KD control on both val `late` NDCG and `late QSM`. | **Dec 3 – Dec 4** |
| **B3** | **Lag-Matched Popularity Cooldown (Private-LB Shield)** — cooldown/finetune `poplight` + `full` students on stale popularity views (train stats cut 10–11d prior) + `st_drop` on `xp_imp_c50` | **Tier B #3 (Private Insurance)** | `0` to `+0.0002` Public; **`+0.0004` to `+0.0008` Private** | ~4–6 GPU-h | Low | Val stale-probe lost **`-0.0008`** at test lag (`docs/results.md:176`); hivaze lagged holdout lost **`-0.0033`** on full-view vs `-0.00049` on `poplight`; current `poplight` still receives un-dropped `xp_imp_c50` (`48.6%` zero on Day 4). | **Kill** if stale-val witness (`11.2d` lag replay) gains `< +0.0003` without hurting fresh val by `> -0.0003`. | **Dec 4 – Dec 5** |
| **A2** | **Cross-Fitted `R`-Feed Holdout** (train new members in 2 halves each excluding half of ~122k random train feeds → 8.5×-val OOF set, `SE ≈ 0.0001`, for clean evaluation & linear/lightweight meta-stacking) | **DEMOTED to Tier B (per P0-3)** | **`+0.0002` to `+0.0005`** *(mostly via cleaner evaluation & weight selection, not deep meta-trees)* | Doubles A1 GPU (~15 extra GPU-h) | Medium (cost/time) | P0-3 proved a tree meta-ranker on 11.5k val feeds is `-0.00217` below linear blend (`+0.00258` per doubling); cross-fitting `R`-feeds mainly gives an `SE ≈ 0.0001` unbiased evaluation & linear weight bench. | Only fund **after A1 succeeds** AND GPU budget `≥ 30 GPU-h` is approved. | **Dec 4 – Dec 5 (Optional)** |
| **A3** | **Residual Trees Scaled to `533k` Random-Like Feeds** | **CLOSED (per P0-2)** | `~0.0000` | ~4–6h CPU + RAM engineering | Low | P0-2: `R6_XGB_d6` flat from `73k → 146k → 293k` (`on_L6M6 +0.00004 ± 0.00042`, `repl_rv OOF +0.00006`). | **Closed.** Do not spend CPU/engineering time here. | — |

---

## 6. Day-by-Day Execution Calendar (Nov 30 → Dec 8)

| Date | Track | Concrete Deliverables & Gates |
|---|---|---|
| **Nov 30 (Today)** | **CPU / Strategy** | Finalize user decisions (GPU budget). Run **S3** de-noising audit locally (shrink Stage-1 weights toward CV-QSM / regularized weights including `NI4`/`MT20`/`MT22` + clean S2 `~hit_feed`; verify on `late`, `pub`, `priv`, and Private-D3 witness). Do **not** submit unless predicted Δ ≥ `+0.0006`. |
| **Dec 1** | **Prep** | (CPU): patch `DEEP_AUDIT` P0 bugs in `avito/muon_tabr_ranker.py` / `nextitem` trainer and build strictly-causal **B2** stitched-history arrays. |
| **Dec 2 – Dec 3** | **GPU Wave 1 (`A1` + `B2`)** | Train 3 bug-fixed Gen-2 **`NI`** flagships (15 GPU-h): (1) `NI6_full_g16_stitched`, (2) `NI7_poplight_prenoid_stitched` (true lag-proof with `st_drop` on `xp_imp_c50`), (3) `NI8_edge_hybrid`. Run equal-feed `/ max_feeds` L2-SP regularized 5-fold FT (`FT_reg`). Gate strictly on `late` NDCG + `late QSM` + stale-val witness. Submit **1** bundled candidate if predicted Δ ≥ `+0.0006`. |
| **Dec 4 – Dec 5** | **GPU Wave 2 (`B1`, `B3`, opt. `A2`)** | Run **B1** Clean Function-Matching Distillation (1–2 students) and **B3** Lag-Matched Popularity Cooldown (Private shield). If GPU budget permits and A1 passed, run **A2** cross-fitted R-feed halves for low-SE weight calibration. |
| **Dec 6 – Dec 7** | **Final Assembly & Stress Testing** | Assemble clean ensemble (shrunk/CV-regularized weights + clean S2 + LB-proven `LG_ENS3 + SLG_all` + `flat_v049` ItemEB  ). Run full 5-gate + stale-lag + Private-D3 stress tests. Submit **at most 2** major candidates (Public-optimized vs. Private-robust) for sanity confirmation. |
| **Dec 8 (closes 20:59 UTC)** | **Final Selection** | Lock final 2 picks during `2026-12-08 21:00 – 2026-12-09 09:00 UTC`: **(1) Best Expected Public** (full `LG/SLG` + `CP` + Gen-2 `NI`) and **(2) Best Expected Private** (≥35–40% true lag-proof `poplight` + `B3` lag-cooldown + shrunk weights + clean S2). |

---

## 7. Decisions Needed From You

1. **GPU time estimate** for A1 (three corrected Gen-2 `NI` models) and B1/B3 is 15–25 GPU hours. Allow 30–45 GPU hours in total to include the A2 cross-fitting experiment.
2. **Final 2-Submission Risk Split:** Confirm that we should optimize **Final Pick #1** for peak expected Public/overall score and **Final Pick #2** explicitly as a **Private-LB shield** (`11.23d` lag, `7.9%` `has_fut`, higher `poplight` share + `B3` lag cooldown), rather than submitting two near-copies tuned to Public.


---

## 8. Nov 30 CPU Breakthrough Campaign — Forensic Discoveries, New Models & Validated `v055` Submissions

After `v054a_ni4_clean` regressed on Public LB (**`0.40280827`**, `-0.000250` vs `v053d = 0.4030580`), we ran a systematic first-principles forensic and CPU modeling campaign (zero GPU spend, zero edits to existing `tools/`/`avito/`/`configs/`, all new scripts in scratch).

### 8.1 Root-Cause Forensics (Why `v054a` & `v051` Regressed and Why `train_292k` Residual Trees Plateaued)

1. **Future-Test `luo11` + `FT` Leakage Poisoned `val` & `v054a`:**
   - `val` contains `28,548` fresh (`st_ic == 0`) rows appearing **only in future `test` histories** (`Sep 26–29`, `CTR = 0.02039`) vs `438,746` fresh rows in no history (`CTR = 0.01174`).
   - `tools/finetune_muon_tabr.py` injects **14 columns of `luo11`** into the `10x LR` `finetune_mlp` of every FT model. Measuring the unconfounded future-test leak gap `lkGap = mean_z(fresh_only_in_test_hist) - mean_z(fresh_in_no_hist)`:
     - Non-`luo` `tr` baseline: `+0.282..+0.310`; `NI4_full_luo` jumped `+0.372 -> +0.446` (`dFT = +0.074`, worst leak of all 18 models); `MT4` (`dFT = +0.068`), `MT17` (`dFT = +0.054`), whereas `MT20_full_g16` had the lowest `dFT = +0.008` and **zero `luo`**.
   - **Smoking-gun `ft_w` decomposition on `v053d`:** Turning off `FT` (`ftw = 0.50 -> 0.15`) lost `-0.00193` on the 25.3% of val feeds whose positive is in future `test` histories (`thLk25`), yet **improved** the 74.7% clean non-leaked val feeds (`CLEAN75 = +0.00022`, `dQ_clean = -0.00074`) and raised `test_pub r(f5)` (`0.264 -> 0.268`). Turning off `FT` **strictly on the three `luo` models (`MT3/MT4/MT17`)** flipped `2.56%` of `test_pub` Top-1 predictions with **`df5 = +0.0199`, `dcp = +0.0432`, `dfr = +0.45%`**.
   - **Why `v051` (`MT20`) failed previously:** `MT20_qsm` (`tr` only) has **#1 solo val NDCG (`0.40318`)**, **#1 solo Hit@1 (`0.13083`)**, **zero `luo`**, **`r(f5) = 0.265/0.261`** (higher than `NI1`), and **`+6.19σ` orthogonal Rao score above `v053d`** (`+5.46σ` on `M>100`). It was wrongly banned after `v051` because `v051` used **`FT_MT20`** (which crashed `r(f5)` from `0.265 -> 0.247` and flipped `test_pub` at `dcp = -0.0253`) bundled with 25% weight and banned Gen-6 models. Using **`MT20_ql50` (`50% qsm + 50% last`, `ftw = 0`, zero val labels)** together with `ftw = 0` on `MT3/MT4/MT17` eliminates the `FT_MT20`/`luo` damage completely (`dcp` swings by `+0.024`, `r(f5)` rises, `lkGap` drops `-0.008`).
   - **Stage-2 anti-leak discovery:** Stage-2 `s2_o` actually **de-leaks** Stage-1 (`lkGap = -0.204`), delivering **`+0.00056 ± 0.0004` on `CLEAN75`** (masked on full `val` by `-0.00088` on `thLk25`). Keeping clean Stage-2 (`~hit_f`, no `1e3*hits`) is essential.

2. **Production-Ranker Position-Bias Contamination Inside `train_292k` (`adv >= 0.50`):**
   - Stratifying `train_292k` (`292,754` feeds) by `train_adv.npy` revealed a monotonic sign reversal on `sl_samecat_frac` (`sh28[25]`):
     - `adv ∈ [0.50, 0.75)` (`159,474` feeds): `z(L6M6) = -5.74σ` (`z(MT18) = -2.27σ`)
     - `adv ∈ [0.75, 0.90)` (`99,167` feeds): `-3.55σ` (`-1.84σ`)
     - `adv ∈ [0.90, 0.97)` (`33,319` feeds): `-1.74σ` (`-0.59σ`)
     - `adv ∈ [0.97, 1.00]` (`794` feeds): **`+2.25σ` (`+2.54σ`)** — matching true randomized `val` (`+4.00σ` / `+2.54σ`).
   - Out-of-sample `292k` check also confirmed `s * logM_c` (`+14.89σ L6M6 / +8.69σ MT18`) and `s * sd_s1_c` (`+3.10σ / +4.91σ`) as universal scaling laws, while falsifying `s * is_fresh` (`-5.63σ` on `292k` vs `+2.80σ` on `val`).

### 8.2 Completed CPU Experiments & New Models

| Experiment | Description | Outcome vs Exact `v053d` (`0.40753`) | Verdict |
|---|---|---|---|
| **Step 0 Repro** | Bit-exact `v053d` via `tools.audit_and_build_v053` | Exact SHA256 `e99dc1e7...411a`, `rank_corr=1.000000`, `top1=100.00%` | **PASSED** |
| **X1 / X2 / X5** | Ridge-anchored 19-member blend, feed-size poplight, H-gating | `+0.00009` to `+0.00023 ± 0.00021` (below threshold) | **REJECTED** |
| **X3** | 5-fold val-augmented 336-col residual XGB (`50% 292k + 4 val folds, w_val=5`) | `on_L6M6 +0.00375` vs `+0.00315` ctrl; `v053d` add-on `dALL=+0.00014±0.00027`, `dLATE=-0.00019` (`aug-ctrl=+0.00013`) | **REJECTED** |
| **R7_FOCUSED** | Brand-new 161-col zero-val-label, zero-`luo`, zero-`X170`-dilution `292k` suite (`R7_LGB_BCE`, `R7_LGB_BCE_ADVW`, `R7_LGB_LAMBDA_ADVW`, `R7_XGB_d6_ADVW`) | **`R7_XGB_d6_ADVW` (`repl tsg`)**: `ALL=+0.00027`, `PUB=+0.00039`, `PRV=+0.00040`, `LT=+0.00059`, `dQ=-0.00018`, `dQnf=-0.00054` (a **`+0.00109` swing** over diluted 336-col `R6_XGB_d6`). **`R7_LGB_BCE`**: `on_L6M6=+0.00345` (`+0.00025` > `R6`), `PUB=+0.00030`, `LT=+0.00053`. **`R7_ALL4_ORTH`**: `df5=+0.0023, dcp=+0.0071`. On `F1`, `F5 (+R7_XGB_d6_ADVW)` won **60/80 Nested CV QSM splits** (`dQ=-0.00086, dQ_noF=-0.00181`), while keeping neural `tsg_s` led on NDCG/Hit@1 (`+0.00062` vs `+0.00026`) | **VALIDATED NEW CPU PILLAR** (best QSM; keep `F1` for NDCG/Public) |
| **Untapped Archive & Probes** | `S5` standalone (`TabM/DCNv2/XGB/LGB`), BMA/Rényi pooling, McFadden Nested-Logit, `item_evtype_584m`, `SLG_v5_ALL3`, `LG_5P_ENS`, `CP v12` | `S5_nn2` diluted `C15`; `ev_log_s24` was `0.00%` cov artifact; `BMA beta=0.5` tied `fz_sd`; `CP v12` flipped `dcp=-0.0727` vs `wcp0`; `MT22`/`MT19` confirmed banned per `v053e` | **CLEANLY CLOSED** |

### 8.3 Full 5-Seed Clean-S2 + 6-Gate Verified `v055` Finalist Scorecard (vs Exact `v053d = 0.40753` val / `0.4030580` LB)

| Candidate | `ALL ± SE` | `PUB` | `PRV` | `FWD_LATE` | `d22 / d24` | `CLEAN75` | `thLk25` | `dHit@1` | `dQ / dQ_cln / dQ_noF` | `pD3` | `lkGap` (`ref +0.327`) | `test_pub` `df5 / dcp / dfr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v055a_public` (`F1_C15_ql50_cleanS2`)** | **`0.40814 (+0.00062±.0003)`** | **`+0.00082`** | **`+0.00103`** | **`+0.00133`** | **`+.00059/+.00065`** | **`+0.00082`** | `+0.00002` | **`+0.00180`** | **`-.00072 / -.00113 / -.00134`** | **`+0.00063`** | **`+0.319`** | **`+.0070 / -.0085 / -2.2%`** |
| `F3_C12_ql50_cleanS2` (`12% MT20`) | `+0.00048±.0003` | `+0.00071` | `+0.00095` | `+0.00119` | `+.00048/+.00048` | `+0.00066` | `-0.00004` | `+0.00159` | `-.00064 / -.00102 / -.00114` | `+0.00048` | `+0.319` | `+.0140 / -.0098 / -3.6%` |
| `F4_C9_ql50_cleanS2` (`9% MT20`) | `+0.00031±.0002` | `+0.00047` | `+0.00061` | `+0.00114` | `+.00042/+.00019` | `+0.00051` | `-0.00027` | `+0.00111` | `-.00052 / -.00088 / -.00091` | `+0.00028` | `+0.320` | **`+.0125 / +.0017 / -2.4%`** |
| `F5_C15_R7XGB_repltsg` (`+R7_XGB`) | `+0.00026±.0003` | `+0.00036` | `+0.00059` | `+0.00131` | `+.00032/+.00021` | `+0.00025` | `+0.00029` | `+0.00083` | **`-.00086 / -.00101 / -.00181`** | `+0.00031` | `+0.319` | `+.0088 / -.0221 / +1.7%` |
| **`v055b_private` (`F7_P40_ZEROluo_10m20`)** | **`0.40781 (+0.00028±.0003)`** | **`+0.00047`** | **`+0.00060`** | **`+0.00072`** | **`+.00021/+.00035`** | **`+0.00043`** | `-0.00016` | **`+0.00180`** | **`-.00009 / -.00088 / -.00099`** | **`+0.00032`** | **`+0.315`** | **`+.0119 / +.0069 / +7.5%`** |

- **80-Split Nested Half-Split User-Grouped CV (9 candidates vs `v053d`, zero selection optimism):**
  - Select by **QSM**: `in = +0.00033 -> OOS = +0.00038` (`optimism = -0.00005`, **`85.0%` NDCG win**, **`100.0%` QSM win**; modal = `F5` `60/80`).
  - Select by **NDCG**: `in = +0.00066 -> OOS = +0.00044` (`85.0%` NDCG win, **`97.5%` QSM win**; modal = `C15_ql50` `50/80`).

### 8.4 Validated Ready-to-Submit `v055` Artifacts (`eb_mode = "flat_v049"`, Official `validate_submission` PASSED)

1. **`runs/submissions/v055a_public.parquet`** (`configs/v055a_public.json`)
   - **SHA256:** `d4cd950793260e4eb03bd99bcdb1a42d28d92c3c891a7df980789c6c804c6190` | **Check:** `2,904,806` rows / `28,595` feeds (`passed`)
   - **vs `v053d_live_slg.parquet`:** `rank_corr = 0.998805`, `top1_agree = 94.97%`, **400-sim Click-Redraw Paired SE: `Pub = 0.00031, Priv = 0.00020`**
   - **Expected LB Δ (accounting for `±0.00031` Public click noise):** **`+0.00025` to `+0.00065` Public** (`0.4033–0.4037`), **`+0.0005` to `+0.0010` Private** (`>2.5σ` above `Priv SE = 0.00020`).
2. **`runs/submissions/v055b_private.parquet`** (`configs/v055b_private.json`)
   - **SHA256:** `9d0cc2460d384d28d5240c8a88852bd03ffe1e85c6b3cabf2f7fad5f72b0432e` | **Check:** `2,904,806` rows / `28,595` feeds (`passed`)
   - **vs `v053d_live_slg.parquet`:** `rank_corr = 0.998527`, `top1_agree = 94.08%`, **400-sim Click-Redraw Paired SE: `Pub = 0.00035, Priv = 0.00020`**
   - **Role:** Zero-`luo`, `40%` LB-proven lag-proof `MT2/6/8` poplight Private shield (`cold>=40% = +0.00107`, `no_fut = +0.00138`, `Hit@1 = +0.00180`, `lkGap = +0.315`, `df5 = +0.0119`, `dcp = +0.0069`).

### 8.5 Updated Path to `0.405+` (Dec 1 – Dec 8)

With `v055a_public` taking our CPU-only baseline to **`0.40814` val (~`0.4034–0.4037` expected LB)** with zero GPU spend, reaching **`0.405+` (Top 1)** requires **genuine new diversity and un-poisoned training**:
1. **Immediate (Today / Dec 1):** Submit `v055a_public.parquet` (and keep `v055b_private.parquet` as Private pick #2). 
2. **GPU Wave 1 (Highest-ROI New Discovery from Today's Forensics):**
   - **ZERO-`luo11` Re-FT (`--no-luo11`)** on existing Stage-1 checkpoints and all new Gen-2 `NI` models: keeps the real `gk26` + domain adaptation of FT while eliminating the `luo11` future-test leakage & `-0.018 r(f5)` crash that ruined `v051` and `v054a`.
   - **3 Bug-Fixed Gen-2 `NextItemCrossSetRanker` Flagships (`A1` + `B2` History Stitching)** with **zero `luo`**, **`adv`-purity upweighting** on randomized train feeds, and **high solo `Hit@1 >= 0.128` + `r(f5) >= 0.262` gating**.
3. **GPU Wave 2:** **B1 Clean Function-Matching Distillation (`FM-KD`)** + **B3 Lag-Matched Popularity Cooldown** (protecting `11.23d` Private lag).
