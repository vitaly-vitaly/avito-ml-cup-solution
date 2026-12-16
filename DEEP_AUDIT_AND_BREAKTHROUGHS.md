# Deep Repo Audit, Logical Bugs & Breakthrough Roadmap (Avito ML Cup 2026)

*Date: 2026-11-25 | Baseline reference: `v046c` (`0.4021327` Public LB) vs `external/hivaze-avito-personal-ranking-2026` (`0.3952606` Public LB) | Read-only audit verified against source code and on-disk `artifacts/nn` + `data/competition`.*

---

## Executive Summary & Strategic Context

`v046c` (**`0.4021327`** Public LB) leads `hivaze`’s best (**`0.3952606`**) by **`+0.00687`** by combining `MuonTabR` + `hivaze` leak-free context features with `f5` Counter-Physics, `F5Traj NN`, multi-family teachers, `g16`, and calibrated `ItemEB`.

However, deep code + data auditing revealed:
1. **8 P0 stop-the-presses bugs** actively corrupting Wave B / Wave C / `v047` / `v048` artifacts (`refresh_g16_from_val`, `MT9–MT14`, `build_pseudo_batch`, `R292v4`, `CP10_BP`/`fj10`, `TabM_mini`, `prod_order_aux_loss`, Gen-2/Gen-3 teacher scoring).
2. **9 P1 high-impact bugs** across Counter-Physics latency/density/centering, Fine-Tuning/LUPI equal-feed weighting, Stage-2 QSM gradient corruption, `ItemEB` downward Jensen bias, `same_user_repeat_neg_mask` Private over-penalty, `luo5/11` future-test leakage, and `ctx21`/`pq_*`/`f5` distortions.
3. **8 high-ceiling innovative directions** specifically engineered to push **both Public and Private LB** (70% of final score!) far past `0.40213`.

### Critical Calendar & Public-vs-Private Asymmetry (Verified on `data/competition`)
- **`train`**: Sep 6–14 & 17–19 — **45h outage on Sep 15–16** (`day 20711` has 42 feeds, `20712` has 0) → only **12.0 active days** (not 14).
- **`val`**: Tue Sep 22 (`7,542` feeds) & Thu Sep 24 (`6,880` feeds) — **24h hole on Sep 23** (`1` feed); 5.7d popularity lag; `10.81%` `has_fut`.
- **`Public test` (30%, `8,562–8,580` feeds)**: **Sat Sep 26 – Sun Sep 27 11:32 MSK** — 100% weekend, `9.34d` popularity lag, **`25.42%` `has_fut`** (`rem_h` mean `77.0h`), avg `M=103.6`.
- **`Private test` (70%, `20,015–20,033` feeds)**: **Sun Sep 27 afternoon – Tue Sep 29** — weekdays, **`11.23d` popularity lag**, **`14.72%` `has_fut` decaying to `7.88%` on Day 3 and `1.79%` in the last 2h** (`rem_h` mean `29.6h`), avg `M=100.7`.

> **Key Implication:** Features/bugs that inflate `val` or Public (e.g., future-test leakage in `luo`, unmasked `pre2 id_bias`, triple-normalized `g16ref`, `PUB_obs=0` CP centering, `-3.0` on `ord>1` repeats) **systematically hurt Private LB**.

---

## Part 1 — P0 Critical Bugs (Fix / Freeze Immediately Before Promoting Wave C)

### P0.1 Catastrophic Triple In-Place Centroid Normalization in `g16` Val-Refresh
- **Files:** `tools/build_causal_global16.cpp:221-230`, `tools/refresh_g16_from_val.py:197-203`, `tools/score_refreshed_g16_gpu.py:47-70`, `tools/run_waveC_finale.sh:17-25`
- **Root Cause:** `accum_past_stage` normalizes `u_imp`, `u_hist`, `u_htx`, `co_imp`, `co_hist`, and `cat_uhist` **in-place to unit L2 norm (`||v|| = 1.0`)** at the end of every call. `refresh_g16_from_val.py` calls it **3 consecutive times** on the same buffers:
  1. `accum(train)` → sums 3.15M train feeds, then crushes every centroid to norm `1.0`.
  2. `accum(val_fit+tune)` → adds raw unit vectors from ~10k val feeds onto norm `1.0`, normalizes to `1.0` again, scores `val_late`.
  3. `accum(val_late)` → adds raw unit vectors from ~4.3k `val_late` feeds onto norm `1.0`, normalizes to `1.0` again, scores `test`.
- **Measured Impact on Disk:**
  - **`test_g16.npy` refreshed:** **100.00% of ALL rows with `ch > 0`** have `cat_uhist` (col 3: `ic_within_cat_sh`) **completely wiped out** (Call 3 adds `92,850` `val_late` user vectors ≈ `1,786/cat` onto the unit-norm `1.0` train+vft centroid → 3.15M train feeds get **< 0.1% weight**!).
  - `7.55%` of `test` rows have `u_imp`/`co_imp` corrupted ~100× (mean 169 train impressions crushed to weight `1.0` vs ~1.3 `val_late` impressions), and `4.39%` are **double-corrupted**!
  - `score_refreshed_g16_gpu.py` gates on 2×-normalized `val_late` while deploying 3×-normalized `test`.
  - Secondary bugs: 11 `val` feeds in `~(fit|tune|late)` are never accumulated into `test`; cols 14–15 (`up_oldh_max1`, `up_oldh_exc`) are copied stale from train-only `test_g16.npy` and never refreshed with `val` histories (`refresh_g16_from_val.py:134-139`).
- **Fix:** Remove in-place normalization from `accum_past_stage`. Keep raw linear sums in `bufs` and normalize on-the-fly inside `score_stage_g14` (or into a read-only normalized copy). Also refresh cols 14–15 with `val` histories. **Block `*_g16ref` until rebuilt!**

### P0.2 `build_pseudo_batch` Has 5 Simultaneous Bugs vs Hivaze’s Pick-2 (`cd_pseudokd.py`)
- **Files:** `avito/muon_tabr_ranker.py:492, 873-963, 1196-1202` vs `external/hivaze-avito-personal-ranking-2026/lab/nn_x/w12/pseudokd/cd_pseudokd.py:83-145, 258-259`
- **Affected Models:** `MT3`, `MT8`, `MT10`, `MT11`, `MT14`
- **Bugs:**
  1. **Missing context-free `PseudoHead(128+54 -> 1)`:** Without a separate zero-init linear head on `[cand_unit, one_hot(cat)]` absorbing the past-click marginal (AUC `0.590` alone!), the main trunk/head absorbs the shortcut on pseudo rows.
  2. **`skip_set=True` is NEVER passed:** `MuonTabRRanker.forward()` defines `skip_set: bool = False`, yet line 1201 calls `model(pb, pdense)` without `skip_set=True` — letting candidate self-attention detect slot 0 as the odd-one-out from an earlier session!
  3. **Missing "NEW item" filter:** Lines 889–893 only check `hist_has_emb & (et==1) & (es==1)`, allowing the pseudo-positive to already exist in the kept older history `>= t+g` (trivial exact-item-match leak into TabR retrieval!).
  4. **Missing "NOT a candidate" & future-interacted negative exclusion:** Line 924 keeps all `target < 0.5` candidates, allowing the exact same item to be BOTH slot-0 positive AND a negative in slots `1..M`, while keeping items interacted with in `[0, t+g)` as false negatives.
  5. **Destroys real embedding norms (`new_cemb = new_cunit * 256.0`, line 932)**, does not pad `P`/`M+1` to multiples of 16, and omits `return_members=(a.tabm_k > 1)` on line 1201 (collapsing `TabM` on `MT14`!).
- **Fix:** Port `cd_pseudokd.py` faithfully: add `PseudoHead`, pass `skip_set=True`, filter `is_new_vs_older_history` & `not_in_feed_cands`, exclude `[0, t+g)` interacted negatives, preserve real norms, and apply per-member loss when `tabm_k > 1`.

### P0.3 Dead `drop_raw_idx` + Missing `pre2_hmax32` + Leaky / Unaligned `TrajectoryEncoder`
- **Files:** `avito/muon_tabr_ranker.py:54-62, 314-321, 639-666`, `tools/train_traj_encoder_gpu.py:135, 160, 248-250, 285-302, 357-390, 414-425, 507, 534-535`, `tools/build_train_pre2_gpu.py:52-72, 173-175, 476-505`
- **Bugs (directly explain `v047a` / `MT10_poplight_pre2` anti-FRESH tilt):**
  1. **`drop_raw_idx=()` is dead code & `pre2_hmax32` omitted from `ranked_idx`:** `compute_dense_block:315` keeps ALL raw `pre2` columns (whereas hivaze drops raw `pre2_fe_s`, `pre2_new_s`, `pre2_hmax32` after computing within-feed `rank` & `z` to block cross-window scale drift!). Worse, `ranked_idx` misses `pre2_hmax32` in ALL four `*_pre2` views (`full_luo_pre2` missing col `32`, `poplight_pre2` missing `25`, `full_g16_pre2` missing `28`, `full_luo_g16_pre2` missing `33`), and clips `pre2_fe_z`/`pre2_new_z` at `±10` instead of `±5`.
  2. **Direct `test` embedding leak into `no_test` `val` encoder (`train_traj_encoder_gpu.py:414`):** `for sp in ("test", "val", "train"):` loads `test` embeddings FIRST even when `include_test=False`! On disk, **24.59%** of the `219,462` items shared between `val` and `test` (`53,966` items) have drifted int8 embeddings (`cos` down to `0.393`).
  3. **`id_drop=0.3` fails to drop `id_bias` (`train_traj_encoder_gpu.py:248-250, 534-535`):** `slot` is zeroed only inside `item_rep`, while `model.bias(tables["slot"][...])` always uses the unmasked `slot` — forcing `id_bias` popularity memorization!
  4. **Zero paired affine alignment + same-period vs strictly-causal mismatch:** `val_pre.npy` (`no_test`) and `test_pre.npy` (`all`) have zero paired affine alignment on identical feeds (`hivaze` `inputs.py:73-83`), so `finetune_muon_tabr.py` standardizes `test_pre` using `val_pre` `(mu, sd)`. `train_pre2_6` aligns marginal split stats across different days with skewed windows from 42-feed spillover days `20711`/`20716`, uses 1× uniform sampling & half batch size (`65,536` vs `131,072` → 2× steps at same LR), while `val_pre`/`test_pre` use 4× oversampled same-period histories (`logQ` ignores 4× oversampling and `tgt_fe4[:, 1..3]`).
  5. **Minor bugs:** `icat[c]` is overwritten with `0` whenever `history__category_id == 0` appears later (`L135`, 54 items); `.so` cache never checks if `CPP_SRC` changed (`L160`).
- **Fix:** Implement `drop_raw_idx` for `(pre2_fe_s, pre2_new_s, pre2_hmax32)`, add `pre2_hmax32` to `ranked_idx`, restrict `tab_g` to `("val", "train")` when `include_test=False`, drop `id_bias` jointly with `id_drop` (and export `pre_fe_noid`!), score `val` with both `no_test` and `all` to fit paired `(a, b)` affine alignment, filter `full_days = udays[cnts > 1000]`, and guard `icat[c]` against `0` overwrite.

### P0.4 Pass-2 Belief Propagation Violates Cavity Rule + `skipped_self` Bug + `val_clean` Hit Leak
- **Files:** `tools/exp_counter_v6.py:115-132`, `tools/counter_physics_v6.cpp:279, 288, 310, 369`, `tools/f5_traj_extract.cpp:85-138`, `tools/train_f5_traj_v10_bp_gpu.py:126-180`, `tools/train_counter_v10_unbiased_gpu.py:330-336`
- **Root Cause & Measured Impact:**
  1. **Self-feedback in `q_prob`:** `build_split_v6(..., prob_override=p_post)` passes `p_post` (Pass-1 posterior + `hits=0.97` / `neg=0.001`) as **BOTH `q_prob` and `o_prob`**. In factor-graph BP, the message to query $i$ MUST use query $i$'s **prior** $p_i^{(0)}$, never $p_i^{(1)}$. Measured on `val`: inflates `kern_fpos_share` `0.9675 → 0.9800` on jumps, deflates `0.9496 → 0.9245` on misses, and **leaks `hits_v=0.97` into `val_clean`** (`share: 0.9967 → 0.9999`).
  2. **Cyclic competing amplification:** When two feeds $A, B$ share one upward jump, both get boosted in Pass 1 and feed each other inflated `o_prob = p_post`, **nearly doubling `kern_fpos_comp` (`0.00018 → 0.00035`)** — explaining why `V7_PASS2_BP_pure` degraded `val` NDCG by `-0.000332`.
  3. **Broken `skipped_self` (`counter_physics_v6.cpp:279, 369`):** Skips self via `fabs(o_prob[c] - qp) < 1e-6f`. Whenever `q_prob != o_prob` (already active in `v6/v7` augmented pools, AND whenever passing cavity `q_prob=p_prior, o_prob=p_post`), self is NOT skipped and `kern_fpos_comp` **explodes 20× (`0.00018 → 0.00357`)**!
  4. **Self-token leakage in `fj10` (`f5_traj_extract.cpp:85-137`):** `upper_bound` includes the query row itself (`dt_s == 0, is_future == 0`) with `srow[7] = o_prob[self]`, which is NOT masked by `drop_future_mask=all_true` — directly leaking `V9_BP` + `hits_v=0.97` + `neg_v=0.001` into `fj10` and `val_clean`!
- **Fix:** Skip self by **explicit `row_id`** (`o_row_id[c] == q_row_id[i]`) in both C++ kernels; always keep `q_prob = p_prior` (cavity rule); pass only extrinsic beliefs for competitors; remove `hits`/`neg` leakage from `val_clean` evaluations.

### P0.5 `R292v4` Severe In-Sample Memorization + Uncalibrated CatBoost QSM Baseline
- **Files:** `tools/train_r292_v4_muon_gbdt_gpu.py:86-107, 182-206, 239, 257`, `tools/score_gen2_teacher_3m.py:66-77`
- **Bug:** Uses in-sample 10-epoch `MT1..MT8` + `MR2` scores on 220k train feeds (the exact `p_rand > 0.5` pool oversampled in cooldown!) as BOTH `base_margin` AND 25 of 122 features. Just as `train_counter_v10_unbiased_gpu.py` proved for `v9`, in-sample residuals shrink on memorized features and **per-member disagreement features (`z_k - s_ens_z`) teach trees to upweight whichever member memorized train hardest** (e.g., `MR2`, `MT7`, `MT5` over `poplight`). Additionally, CatBoost QSM passes raw uncalibrated `baseline=s_tr` (`std ≈ 0.98` vs calibrated `~1.20`), and `gk26` omits `sdays` normalization.
- **Fix:** **Do NOT promote `R292v4` as currently trained.** Either switch train `base_margin` & features to an un-memorized OOF / `L6+M6` prior, or train standalone GBDT residuals without in-sample `MT1..MT8` member features; calibrate CatBoost QSM `baseline` by `w_cal[0]`.

### P0.6 `TabM_mini` (`MT14`) Weight-Decay & Ensemble-Collapse Bugs
- **Files:** `avito/muon_tabr_ranker.py:425-433, 534-538, 1164-1203`, `avito/muon_opt.py:159`
- **Bugs:**
  1. `tabm_r` and `tabm_s` (shape `[8, d]`, initialized around identity **`1.0`**) have `ndim == 2` and are not `nn.Linear`, so `build_muon_adamw` puts them in AdamW `decay` (`wd=0.02`) — decaying multiplicative adapters toward **`0.0`** (`exp(-2.4) ≈ 0.09` over 60k steps!) instead of `1.0`.
  2. Applied only to the final 1-layer head (`~2%` of params sharing 100% of `tok` + `wide`).
  3. On `pseudo-feeds` (`L1201`) and `R-Drop` (`L1166`), `model(...)` uses `return_members=False` (averaging `k=8` members before loss), causing TabM ensemble collapse.
- **Fix:** Put `tabm_r` and `tabm_s` into `no_decay` (or parameterize `1.0 + delta`), pass `return_members=(a.tabm_k > 1)` in pseudo-feed and R-Drop losses (computing mean of per-member losses), and apply `TabM` adapters earlier (e.g. inside `dense_mlp` / `set_blocks` FFN) if keeping `TabM`.

### P0.7 `prod_order_aux_loss` Cancels `1 - p_random` on Random Cooldown Batches
- **Files:** `avito/muon_tabr_ranker.py:565-573, 1139-1161`
- **Bug:** `return weight * (per_feed * feed_weight).sum() / feed_weight.sum().clamp_min(1e-6)`. On every 2% cooldown `ExplorationStream` batch, `p_rand ≈ 0.99` (`feed_weight ≈ 0.01`) across the entire batch — dividing by `feed_weight.sum()` **cancels out `1 - p_random`**, applying **100% full `pw` weight to predict pure random shuffled `pos`**!
- **Fix:** Divide by `float(max_feeds)` (or `float(len(feed_weight))`) instead of `feed_weight.sum()`.

### P0.8 Gen-2 / Gen-3 Teacher Scoring Missing `domain_mix` & Cross-Family Std Normalization
- **Files:** `tools/score_gen2_teacher_3m.py:68-91`, `tools/score_super_teacher_3m.py:75-76, 117`
- **Bug:** `score_gen2_teacher_3m.py` never calls `tr.set_domain_mix(p_rand)`, so `_domain_vec` scores all 3.15M train feeds (95% production-order!) with **`RAND_DOM = 1`** instead of `p_random` (unlike `hivaze` `teacher.py:47-63`). Both scripts also average cross-family logits without std-normalization (silently overweighting higher-std BCE models and increasing effective KD temperature each generation) and store fp16 with `tf32=True`. `score_super_teacher_3m.py:117` also silently falls back via `MegaSplit` to fp16 `f1..f5` (zeroing `f5 == 61/62`) and all-zero `g16` if paths differ.
- **Fix:** Call `tr.set_domain_mix(p_rand)` (`p_rand[M < 50] = 0`), disable TF32, std-normalize each family before blending, and calibrate scalar `T` on `val` QSM.

---

## Part 2 — P1 High-Impact Bugs Across Counter-Physics, FT, Stacking, Features & Post-Processing

### P1.1 Bucket-Batch Long-Feed Overweighting (3.24×–4.50×) in FT & LUPI
- **Files:** `tools/finetune_muon_tabr.py:133-138, 187, 234-235`, `tools/train_lupi_muon_tabr_gpu.py:52-65, 178-207`
- **Bug:** Both `mean_listwise_loss` and `listwise_ce`/`listwise_kl` divide by actual batch feed count `w.sum()`/`B` instead of `float(max_feeds)` (unlike pretraining `equal_feed_listwise_loss`). Because bucketed batching packs ~4× fewer long feeds per batch, measured per-feed gradient weights on `val` (`max_cand=8192, max_feeds=128`) are:
  - `m <= 30` (28.1% of feeds): **1.00×**
  - `30 < m <= 64` (20.8%): **1.02×**
  - `64 < m <= 128` (22.3%): **1.59×**
  - `128 < m <= 256` (20.1%): **3.24×**
  - `m > 256` (8.7%): **4.50×**
- **Fix:** Divide by `float(max_feeds)` so every feed receives equal weight matching full-list NDCG.

### P1.2 Shifted Hardcoded Latency Kernel `F(dt)` (~10 Min Too Early) + `step_v > 0` Gate + Missing $\lambda_{\text{unobs}}(i)$ + `fj10` Past/BiGRU Bugs
- **Files:** `tools/counter_physics_v6.cpp:28-48, 268, 291, 326, 403`, `tools/f5_traj_extract.cpp:34-46, 125`, `tools/train_f5_traj_transformer.py:55-61`, `tools/counter_physics_v3.cpp:107-120, 160`
- **Verified Empirical Physics (`122k` train: `25,869` warm clicks + `749` cold `1/62` clicks):**
  - **`(2, 16]` minutes (`534` warm clicks):** `P(df5 > 0 | y=1) = 7/534 = 1.31%` vs `2.1%` base (**ZERO excess jump — hard ~16-min ingestion floor!**). Jump rate spikes only at `16–20m` (`0.024 → 0.042 → 0.122`), and cold `1/62` spikes at `22–28m` (`78%`). Warm excess jump probability keeps rising up to `120–240m` (`0.115`).
  - **Yet both C++ files claim `F(15m) = 0.471` and `F(16m) = 0.51` (and disagree with each other at `600s/1800s/2400s`)!** This pushes ~50% of attribution mass into the dead zone `[2m, 16m]`, makes `cold_miss_llr` falsely penalize clicks observed unchanged at 10–15m, halves `k_self` at 20–45m, and cuts warm attribution prematurely at `3h`.
  - **`if (step_v > 0.0f)` gate (`counter_physics_v6.cpp:291`):** Drops `ev_up_excess_attr` on negative `step_v`, discarding **`+0.20` log-odds** (`0.981×` vs `0.801×` lift) from warm items with slow decay (`-0.02 < a0_d < 0`).
  - **Missing unobserved traffic $\lambda_{\text{unobs}}(i)$ (`L288, L326`):** Observed traffic is only `~3.2%` of Avito (`7.15k / 225k`), yet `share = (qp*k_self)/(qp*k_self + k_comp + 1e-4)` assumes `0` unobserved clicks (`share ≈ 0.996` even on viral items whenever `k_comp == 0`).
  - **`f5_traj_extract.cpp:125`:** For all past tokens (`dt_s <= 0`), sets `dphi_step = ph - phiq` (exact duplicate of feature `3` `dphi` instead of stepwise `phi_k - phi_{k-1}`).
  - **`train_f5_traj_transformer.py:55-61`:** `seq_in(0)` produces non-zero bias on padded/dropped slots, and bidirectional `nn.GRU` runs over all `L=32` slots without packing or masking `h`, leaking dropped-future/padding length backward into past/self tokens.
  - **`counter_physics_v3.cpp:107-120, 160`:** Ignores the `957` test rows with same-bucket (`o_ts == qt`, 128s quantization) competing feeds.

### P1.3 Observer Density (+25–48%) & Outage Mismatch + Unfixed Memorized Prior in `fj9`/`fj10`/`v9_qsm`
- **Files:** `tools/train_counter_v10_unbiased_gpu.py:10-13, 129-137`, `tools/train_f5_traj_v10_bp_gpu.py:109-118, 183-207`, `tools/train_counter_qsm_listwise_gpu.py:82-84, 140`, `tools/exp_counter_v7_gpu.py:37-66`
- **Bugs:**
  1. 5-shard `533k` divided across 12.0 active days (after 45h Day 10–11 outage + UTC-midnight split) gives **`8,686–9,440 feeds/day` (+22% to +56% denser than test `7,151/day`)**, and `win 2` `rem_h` claims ~48h remaining right into a 45h zero-observer outage. Fix: **6-shard Moscow-day windows (`~7,414/day`)** with `win 2` truncated before the outage.
  2. `fj9`, `fj10`, and `v9_qsm` STILL use in-sample memorized `prior_v9_8mt` (and in-sample `w_cal` applied directly to out-of-sample `val`/`test`), suffering the `-11%` shrinkage that `v10` fixed for GBDT. `v9_qsm` also lacks a Stage-A absorber (and `train_counter_v10_unbiased_gpu.py` docstring claims QSM which is never implemented).
  3. **`make_null_future` leaks 5 past-dependent columns into `fut_idx`:** `col[86] n_obs_total`, `col[126] comp_max_p_1h`, `col[145] neg_rate_all`, `col[146] step_scale`, `col[147] item_obs_rate_h` vary widely on `~has_fut` rows purely from past observations; replacing them with `noobs_ref` (`val_xb[first_noobs]`) breaks counterfactual cancellation and causes CatBoost's `+0.091` bias! Replace with strictly-future-only counterparts (`n_obs_fut`, `comp_max_p_fut1h`, `neg_rate_fut`, `step_scale_fut`, `item_fut_obs_rate_h`).
  4. **Exact Bayes Centering vs `PUB_obs = 0`:** Exact Bayes-optimal mean on `has_fut=1` rows is $\mu_{\text{Bayes}}(\text{rem\_h}) = \text{selection\_LLR}(\text{rem\_h}) - \frac{1}{2}\sigma^2(\text{rem\_h})$ (verified to `< 0.008` logits across `cp5`, `B1`, `V7_d6`, `F5Traj_v7`). `PRIV_obs` being `-0.03` to `-0.06` below `PUB_obs` is exact Bayes physics (shorter `rem_h` → larger $\sigma^2$, smaller `sel_LLR`), NOT drift. Moreover, `fj9`/`fj10` train ONLY on `has_fut=1` rows, so `mdl(full) - mdl(null)` subtracts out `+0.058` `sel_LLR`, and zero-centering hurts `F5Traj_v7` val NDCG by `-0.000118`!
  5. `--neg-keep 0.10/0.15` reweights `~has_fut` rows by `6.7×–10×`, distorting `min_child_weight`, `reg_lambda`, and `QuantileDMatrix` bin resolution (`82%` of bin weight spent on `NaN`-future rows).

### P1.4 `+1e3 * hits_v` Corrupts Stage-2 QSM / CatBoost QSM / SetRank Gradients
- **Files:** `tools/make_sub_v043.py:106-116`, `tools/make_sub_v046c.py:213-220`, `tools/make_sub_v047.py:172-179`, `tools/audit_v047b_gate.py:172-179`, `tools/exp_research_track2.py:272, 285`, `tools/exp_setrank_stage2_cpu.py:141, 292, 313`
- **Measured Proof:** Feed `f=5026` (`m=93`, 6 clicks, 1 hit) adds `(5/6)*1000 = +833.3` raw loss (`+0.05167` overall QSM loss blowup!) and injects a **constant, un-zeroable linear gradient** into L-BFGS, shifting Stage-2 weights `w` by **5.19% relative L2** at `reg=20000` (and causing `+8.7` mini-batch loss spikes in SetRank!).
- **Important LB Finding (`hivaze` Failure #1, `docs/02-what-the-data-told-us.md:155-161`):** Hivaze ran a clean Public A/B test moving all 108 `later_feed` hits to #1 across 57 public feeds (`+0.00454` on val) — Public LB changed from `0.392820` to `0.392819` (**zero to 6 decimals**), indicating Avito unscored or removed positives on those leaked feeds.
- **Fix:** Exclude hit-containing feeds (`~feed_has_hit`) during `fit_qsm_w` / Stage-2 training (or clamp hits to `+5.0`), and judge exclusively on `val_clean`.

### P1.5 Future-Test Leakage & Monotonic Private Collapse in `luo5`/`luo11` + Non-LUO `XQv` + Non-Lag-Proof `poplight`
- **Files:** `tools/build_hivaze_feats.py:177-247`, `tools/hivaze_feats.cpp:622-702`, `tools/build_global_signals_v3.py:249-261`, `tools/build_global_signals_v4.py:150-159`, `avito/muon_tabr_ranker.py:310-313`
- **Measured Damage:**
  - `luo5`/`luo11` pools ALL `train + val + test` future histories without deduplicating multi-feed users (up to 28×) and only subtracts same-user later snapshots. **14.84% of ALL `val` candidates** receive counts from **future `test` histories (Sep 26–29)**; fresh `val` items appearing exclusively in future `test` have **`2.068%` vs `1.262%` CTR (+64% relative lift purely from future-test leakage!)**. Meanwhile `luo` collapses monotonically toward Private Day 4 (`train d0: 90.6% / 2.90 → val: 62.1% / 1.55 → pub: 57.6% / 1.43 → priv d4: 53.3% / 1.34`).
  - `vt3_ht1_lcnt` / `vt3_htpos_lcnt` and `v4_h1_*` in `XQv` do NOT even subtract same-user later feeds (**9.3× / 8.4× leak spike on `hits_v`**!).
  - `poplight` ("TRUE Lag-Proof") receives **un-dropped train-only `xp_imp_c50`** (`34.6%` zero in val → `43.6%` pub → **`48.6%` zero on test Day 4!**), because `st_drop` in `muon_tabr_ranker.py:310` ONLY runs when `"g16" in view_name`!
- **Fix:** Strictly isolate `val` from `test` in `luo` (ideally causal expanding-day + per-user dedup); apply `st_drop` to `xp_imp_c50` in `poplight` and refresh `xp_imp_c50` with `val` impressions for `test`.

### P1.6 4 Incompatible 5-Fold CV Splits + Leaky `FWD->L` + Silent No-Op in `exp_research_track5_cp_orth.py`
- **Files:** `tools/finetune_muon_tabr.py:36-58, 287-300`, `tools/make_sub_v043.py:119-133`, `tools/audit_v045_muon_fusion.py:119-151`, `tools/exp_research_track2.py:83-89, 188, 245-286`, `tools/exp_setrank_stage2_cpu.py:29, 237-294`, `tools/exp_research_track5_cp_orth.py:134-137`
- **Bugs:**
  1. FT (`make_user_folds`), `cv_user_qsm` (`seed=42`), legacy `s1_old_v` (`feed_hash_fold(fid)` — NOT user-grouped, 36 leaked feeds, **70% val-trained `ftv_L + VS_stack`** never held out of `FWD->L`!), and Track2/SetRank (`uid*2654435761%5`) use **4 independent 5-fold splits (~19.8% overlap)**.
  2. `fw_v` (`val_fwd_scores.npy`) leaves `fit|tune` rows as train-only `tr_v`, so `wf1/wf2` fits on a 0%-FT base and predicts on a 50%-FT `late_v` base.
  3. `exp_research_track2.py:188` computes `prm_f` and **never uses it**, leaking 5-fold `ft_v` into "strict chronological `FWD->L`" (same in `exp_setrank_stage2_cpu.py`).
  4. `exp_research_track5_cp_orth.py:134-137` (Exp 5C: `FT_clean42` hedging) checks `val_oof.npy` / `val_fwd_late.npy` / `test_scores.npy` instead of `val_ft_scores.npy` / `val_fwd_scores.npy` / `test_ft_scores.npy` — **so `FT_clean42` hedging silently NEVER ran!**
- **Fix:** Standardize ALL val-trained stages onto `cv_user_qsm` (`seed=42`); remove `s1_old_v` from `FWD->L`; fix Track5 filenames and re-test `FT_clean42` hedging (`--no-gk26`) immediately!

### P1.7 `ItemEB` 5 Compounding Flaws (4.1× Downward Jensen Bias on Top-10 Contenders!)
- **Files:** `tools/make_sub_v046c.py:307-336`, `tools/make_sub_v047.py:230-255`, `tools/audit_v047b_gate.py:308-329`
- **Bugs:**
  1. Calibrates `p_val_prior` on `val_clean` **including future `cp_v`** → future `f5` jumps inflate `exp_pos` on clicked items and cancel out the intrinsic item-quality residual meant to transfer to `test`!
  2. Uses stale 40%-val-trained legacy v037 `mu_rv` instead of MuonTabR's feed mean + `log(m_v)`.
  3. Poisson ratio `log((pos + pr) / (exp_pos + pr))` ignores `(1 - p)` and incurs strict negative Jensen bias: measured `-0.0099` on `test_pub`, and **`-0.0797` vs exact Bernoulli Laplace `-0.0192` (4.1× downward distortion!)** on high-CTR top-10 contenders (`mean p > 0.15`, `2,153` test rows).
  4. Adds `alpha * eb_test` without dividing by `cal_full[0]`.
- **Fix:** Calibrate `p_val_prior` on **non-future** `val_clean - wcp_v` (+ MuonTabR feed mean + `log(m_v)`), compute exact 1-step Bernoulli Laplace / Newton-Raphson MAP update:
  $$\delta_i^{\text{EB}} = \frac{\sum_{k \in \text{val}(i)} (y_k - p_k)}{\sum_{k \in \text{val}(i)} p_k(1 - p_k) + \lambda_{\text{fresh/warm}}}$$
  and add `(alpha / cal_full[0]) * delta_i`!

### P1.8 `same_user_repeat_neg_mask` 4.4× Over-Penalty on 248 Mostly-Private Rows
- **Files:** `tools/make_sub_v036.py:39-52, 155-161`, `tools/audit_v045_muon_fusion.py:204-210`, `tools/run_waveC_finale.sh:80-83`
- **Empirical Proof:**
  - On 400k train feeds: `earlier` (`dt_next != null`, forced ~0 by Avito's seen-item filter) has **`21 / 23,896 = 0.00088` CTR** (`LLR ≈ -3.2`), while `last` (`ord > 1, dt_next == null`) has **`318 / 23,811 = 0.01336` CTR (15.2× higher!)**.
  - On 100k random train feeds (base `0.01744`): `ord == 1` has `0.00147` (`0/824` for `dt <= 24h`, `LLR = -2.5..-3.5`), while `ord > 1` has **`0.00880` (`LLR = -0.68`, 6.0× higher!)**.
  - Yet line 51 slams BOTH `ord == 1` AND `ord > 1` — plus all `76` `val→test` `vy == 0` repeats — with **`-3.0`**! In `test`, `ord > 1` hits **`172` Private rows** (vs only `44` Public rows) + `76` `val→test` rows = **248 mostly-Private rows over-penalized by ~2.3 logits!**
- **Fix:** Apply **`-3.0`** ONLY on `ord == 1` (`dt_next != null`), and **`-0.68`** on `ord > 1` and `val→test` repeats!

### P1.9 Mechanical Quick-Fix Bugs (1–5 Lines Each)
1. **`pq_*` 3.35× Double-Normalization** (`tools/nn_pop2.py:79` vs `avito/megaranker_v2.py:326-329`, `deep_interact_ranker.py`, `hiercat_ranker.py`, `533k` trees): `nn_pop2.py` already normalizes by `users_before[cut]`, then models divide by `qwin` (`3.5` train vs `14.0` val/test) a second time → `val` `3.0×` and `test` `3.35×` smaller! Remove redundant `/ qwin`.
2. **`ctx21` Hard Clipping at `10.0` + `et==1` 128-Event Truncation** (`tools/hivaze_feats.cpp:322, 359, 385, 388-394, 427`, `avito/muon_tabr_ranker.py:627`): Soft-competition cols multiply by `m` (up to `112.7`), so `clip(±10)` flat-tops **2.91% of all clicks** and **3.80% of clicks on `m >= 100`** → use `log1p(x)` for cols 15, 17, 18, 19. Also fix `et == 1` loop (`L392`) to scan beyond `nk == 128` up to `hlen` (`670 val / 1,276 test` feeds currently truncated, 79 spurious `NaN`s) and multiply by `n_ok` instead of `m`.
3. **`f1..f5` GPU Train `fp16` Quantization & `|f5 - 61/62| < 1e-3` Bug** (`avito/muon_tabr_ranker.py:245-246, 722`): GPU train casts `f1..f5` to `fp16` (collapsing 1.13M unique values to 5,941 buckets vs `fp32` val/test), AND `|f5 - 61/62| < 1e-3` merges the `61/62` boundary sentinel (CTR **`0.01275`**) with genuine ultra-high-CTR items right below it (CTR **`0.03550`** — 2.8× higher!). Keep `cand_num` in `float32` and use `< 1e-5`!
4. **`seq_cv_invd20_rk` Ordinal Tie Bug** (`tools/finetune_muon_tabr.py:71`): `np.argsort(..., kind="mergesort")` assigns arbitrary row-order ranks `0.0..0.89` to the ~89% of candidates tied at `0`. Use average-tie rank `(below + 0.5*equal) / (m - 1)`.
5. **`make_sub_v047.py:128-131` `lm_mu` Centering Bug:** Uses row-weighted `lm_mu = 4.9433` instead of feed-weighted `4.0796`, silently shrinking average feed CP weight from `0.95` to `~0.90` (`0.79` at `m=10`, `0.86` at `m=30`!).
6. **`train_lupi_muon_tabr_gpu.py:113, 190-204, 226-231`:** Averages **2 half-models on `val`** vs **1 model on `test`** (inflating val SNR vs test), never zeroes `p_rand[M < 50]`, and never updates `VAL_DOM` on real train clicks.
7. **`covis3` Tail-3000 Ordering** (`tools/build_hivaze_feats.py:264`, `tools/hivaze_feats.cpp:574`): Train feeds are unsorted by timestamp (`corr = -0.0002`), so `occ_from = max(0, n_occ - 3000)` grabs an arbitrary shard slice rather than the 3,000 most recent sequences.
8. **`build_causal_global16.cpp:149-158, 290-324`:** `user_emb == 0` drops 9× (`train 2.53% → val 1.42% → test 0.28%`), yet `c_imp`/`c_hist` increment when `!has_u` (spurious negative `ic_within_cat_sh`); `row[6]` uses `conf_hi` instead of `c_co_imp`/`c_co_hist`.
9. **`prm_slate_feats.cpp:52, 120-157`:** `cos_*` initializes to `0.0f` instead of `-1.0f`, `is_cluster_top` stays `1.0f` when `!has_e[i]`, `softmax(s)` lacks std normalization, and `cat_s*` accumulates in `float32`.
10. **`audit_v047_gen3.py:114` & `probe_v047_breakthroughs.py:142-171`:** `per_feed_qsm` omits `/ n_clicks` (overweighting multi-click feeds `K×`), and `P1` claims strict LOU but never filters `u_hs == u_c`.
11. **`fz_sd` Model-Confidence Flattening** (`tools/audit_v046c_waveA.py:71-85`): Triple within-feed z-scoring inflates cold/uncertain `MT5_g16` and stale `ft_t` back to `std = 1.0` on every Private feed, and `sdt` divides 15-model `ft_t` by 3-model `ft_v.std()`.

---

## Part 3 — Key Hivaze Lessons & Missed Ingredients

1. **Hivaze Empirical Warnings Directly Applicable to Wave C (`external/hivaze-avito-personal-ranking-2026/docs/07-what-failed.md`):**
   - **SWA / Checkpoint Averaging (`--swa-frac 0.15`):** Helped single members (`+0.00041`) but **hurt the ensemble pool by `-0.00247` val / `-0.00164` holdout** (seed correlation spiked `0.941 → 0.975`). Keep `swa_w = 0.0` in ensemble pooling!
   - **Pure Multi-Gen Self-Distillation (Gen-3/Gen-4 MuonTabR → MuonTabR):** Closed at `-0.00013 / -0.00023` due to correlation collapse (`>0.98`). Only run a new distillation generation when the teacher brings genuinely **new supervision signal** (see Breakthrough #1!).
   - **`d=256/3L`, `PLR`, `TabM-mini`, `R-Drop`:** All closed at pool level (`corr > 0.99` or overfit prod step functions). Always gate on pool diversity + Private witness, never single-member val!
2. **Hivaze Winners Not Yet Adopted:**
   - **Feed-size conditional `poplight` weight (`0.40` on `M < 50`, `0.20` on `M >= 50`):** Gained **`+0.00032` Public LB** on hivaze Pick 1 (`configs/ensembles/fd16p20_m04_02.toml`).
   - **2-Variant TrajectoryEncoder (`id64 no-bias` + `id128 with-bias`, `min_item_count=3`, `max_pos=65536`)** with paired affine alignment.
   - **Random-seed tie-breaking on exact integer float32 ranks `0..M-1`** (instead of Polars `rank("ordinal")` breaking ties by row order).

---

## Part 4 — 8 Powerful, Innovative Breakthrough Directions

### Breakthrough 1: Train-Side Privileged "God-Teacher" Distillation (`PFD-Avito`) — *Highest-Ceiling Stage-1 Lever!*
- **Why It's Huge:** Counter-Physics gave `+0.004–0.006` on Public, but as a post-processor it vanishes on `has_fut=0` (`85%` of Private, `92%` of Day 3!). Meanwhile, **`train` has 3.15M feeds (`~225k/day` — 31× denser than test!)**, where nearly every candidate has:
  1. **Dense Train Future `f5` Counter-Physics** (16–90 min future observations — super high SNR!).
  2. **14-Day Leave-One-Out Cross-Feed Item COEC / CTR** (other users' labels across all 14 days, excluding same-user later snapshots — 77% coverage at `>=5` impressions, `0.548` within-feed AUC!).
  3. **Exact Production Position `pos` & End-Truncation `M - 1 - pos`** (23.8% CTR at `M-1`!).
- **Method:** Train a Privileged Teacher on all 3.15M train feeds as:
  $$\text{logit}_{\text{obs}}(i) = f_{\text{rel}}(\mathbf{x}_i, \mathbf{z}_i^{\text{priv}}) + (1 - p_{\text{rand}}) \cdot g_{\text{bias}}(\text{pos}_i, M - 1 - \text{pos}_i, M)$$
  where $\mathbf{z}_i^{\text{priv}} = [\text{LOO\_COEC}_{14d},\; \text{dense\_train\_f5\_jump\_feats}]$. At teacher-scoring time, **set $g_{\text{bias}} = 0$** (exact randomized-order counterfactual!) while keeping $\mathbf{z}_i^{\text{priv}}$.
- **Payoff:** Distilling **`poplight`** and **`full_luo`** students from this **position-debiased, LOO-COEC + dense-`f5` God-Teacher** denoises all **246.7M train candidates** (110× larger than test LUPI!), forces `poplight` to explain true item quality purely from content embeddings + history + `f1..f5` (transferring directly to **cold Private Day-4 items!**), and injects brand-new supervision that breaks Gen-3 self-distillation correlation collapse!

### Breakthrough 2: Exact Cavity Multi-Feed Factor-Graph Counter-Physics + Continuous-Time `f4/f5` Dynamics
- **Method:**
  1. Replace shifted `F(dt)` in both C++ engines with the **true empirical 2-regime latency kernel** ($K_{\text{cold}}(\Delta t) = 0$ for $\le 16\text{m}$, sharp ramp `16–30m`; $K_{\text{warm}}(\Delta t)$ extending `30m–4h`).
  2. Estimate **item-specific effective denominator $N_{\text{eff}}(i)$ & unobserved background click rate $\lambda_{\text{unobs}}(i)$** from: (a) monotonic spline inversion of `f4` → exact physical creation timestamp $t_{\text{create}}$ & age in hours, (b) `item_obs_rate_h`, and (c) empirical step quantization `min |\Delta\phi|` across the full past+future trajectory (Kalman / Ornstein-Uhlenbeck smoother of $\phi(t)$).
  3. **Exact Analytical Cavity BP:** Fix `skipped_self` by explicit `row_id`, enforce **`q_prob = p_prior`** (never `p_post`!), pass strictly extrinsic cavity beliefs $p_{j \setminus k}$ for competing feeds (removing shared-jump double-counting and `hits_v` leakage!), remove the `if (step_v > 0)` gate so slow-decay warm items give positive evidence, and feed the exact analytical cavity LLR into `cp11`, `fj11`, and `QSM-CP`.
  4. **Rebuild all 3 CP families (`cp11`, `fj11`, `QSM-CP`) cleanly:** 6-shard Moscow-day outage-clean windows (`~7,414/day`), un-memorized `L6+M6` train prior + Stage-A absorber for ALL THREE, strictly-future-only `fut_idx` (exact `0.0000` baseline), masked BiGRU + true past `dphi_step` in `fj11`, and **horizon-aware exact Bayes centering** $\mu(\text{rem\_h}) = \text{sel\_LLR}(\text{rem\_h}) - \frac{1}{2}\alpha\sigma^2(\text{rem\_h})$.
  5. **Bridge `val` → `test` past observers (`368,962` test rows = 12.7%!)** into the trajectory extractor to recover `past_f5`, `f5(test) - f5(val_last)`, `neg_rate_past`, and `N_eff` on Test Days 0–1!

### Breakthrough 3: Within-Feed Cross-Item Posterior Coupling (`has_fut=1` → `has_fut=0` Transfer!)
- **Insight:** Every feed has `K >= 1` (`74.5%` `K=1`; `25.5%` multi-click with **`2.01×` same-category co-click correlation**). Currently Counter-Physics only updates the `18%` (`15%` Private) of rows with `has_fut=1`, ignoring that:
  - A strong positive `f5` jump on item $A$ reveals the user's **latent instantaneous session intent** → boosts same-category / high-cosine (`0.60–0.88`) peers while competing against unrelated categories for the click budget!
  - A strong negative `f5` miss on Stage-1 Top-1 (`1/62` unchanged 1h later → `y_{top1} = 0`) rules out Top-1 and shifts probability mass onto `has_fut=0` runners-up!
- **Already Verified on Disk:** Even a single un-tuned linear `WithinFeed dp_pos_diff` on `~has_fut` rows (`85.3%` coverage!) gained **`+0.00020` to `+0.00025` val NDCG** (`dLL = -0.000012`) on top of `Stage-1 + V8`!
- **Method:** Train a lightweight 1-layer Permutation-Equivariant Set/Graph Propagator (or Ridge/GBDT) on **6-shard `533k` train feeds** (zero val-label overfit!) taking `(p_prior, p_CP, has_fut, cat, cos_cc, f2_match)` to propagate CP posteriors onto all `has_fut=0` candidates.

### Breakthrough 4: Genuine Architectural Diversity — `MuonTabR-Edge` + Joint Causal Next-New-Item History Loss + Lag-Proof `pre_fe_noid`
- **Why:** Break the `0.975+` correlation ceiling of `MT1..MT12` by combining `MegaRankerV2` / `DIR` / `HierCat` inductive biases with `Muon + WSD + KD`:
  1. **`MuonTabR-Edge`**: Add a zero-init 8-channel pairwise relational bias `[cos_cc, same_cat, same_f2, same_f1, same_f3, df1, df4, df5]` to `MuonTabRRanker`'s `set_blocks` (currently `similarity_bias=False`, despite `--set-bias 1` giving `+0.003` earlier!), rich cross-attention biases (`same_cat`, `log_recency`, `et`, `is_s2`), `float32` `f1..f5` (`1e-5` flags), `hour_sin/cos`, `user_emb==0` flag, `es==2` search summaries, `log1p(ctx21)` + **`et > 1` high-intent competition features** (currently `hivaze_feats.cpp` ignores `56.1%` of history events with `et > 1` and `es == 2`!).
  2. **Joint Causal Next-New-Item History Supervision (`hivaze`'s #1 untested high-ceiling idea):** Replace leaky bidirectional `hist_aux_w` (trivially copied from consecutive repeat events) with a **2-layer causal RoPE history encoder** inside the ranker trained jointly with **next-NEW-item (and `et=1, es=1`) sampled softmax at every history step** (463.6M targets = 85× feed clicks!). Also stitch the 21.8% discarded multi-snapshot histories (`366k` users truncated at `h=256`) and condition `bos` on `user_embedding`.
  3. **True Lag-Proof `poplight + pre_fe_noid`**: `build_train_pre2_gpu.py` already computes **`pre_fe_noid`** (trajectory cosine with **ZERO `id_bias`**!) and discards it! Feeding `pre_fe_noid` (`drop_raw=True` → within-feed `rank`/`z` only!) + `st_drop=0.35` on `xp_imp_c50` builds a 100% lag-proof trajectory ranker purpose-built for Private's 11.2d lag!
  4. **Clean Function-Matching Sub-Feed Distillation (`FM-KD`)**: Sample *uniform* random sub-feeds (keeping positives at the same rate, NOT keeping all positives!) and score the sub-feed with the teacher while recomputing within-feed `z`/`pct`, breaking 10-epoch fixed-list memorization.

### Breakthrough 5: Cross-Fitted Privileged Soft-Target Val Fine-Tuning + Fixed `FT_clean42` Hedging *(Fast High-ROI GPU Win!)*
- **Method:**
  1. Fix `/ max_feeds`, paired-align `val_pre → test_pre`, average-tie `cov_rk`, unify CV folds onto `cv_user_qsm (seed=42)`, and re-run `FT_clean42` (`--no-gk26`) hedging.
  2. Inside each user-grouped fold $k$, replace noisy 1-bit `y` with a **leak-free denoised privileged soft target**:
     $$t_{\text{val}} = (1 - \alpha)\frac{y}{\sum y} + \alpha \cdot \text{softmax}\left(\frac{s_{\text{OOF-ens}}^{(-k)} + \beta \cdot \text{CP}_{\text{val}}}{T}\right)$$
     Strict out-of-fold ensemble + unlabeled future `val` Counter-Physics dramatically cuts 1-bit click variance across all 14,423 in-distribution shuffled val feeds!

### Breakthrough 6: Private Day 3–4 Rescue Signals (Strongest Exactly Where `f5` Future Obs Dies!)
- **Why:** On Private Days 3–4 (`has_fut` drops `25.4% → 7.9% → 1.8%`), signals that leverage *past* test days or *other users' histories* **peak in coverage**:
  1. **Cross-Feed Leave-One-Out Stage-1 & `f1`/`f3` Consensus (`LOO_other_s1`, `LOO_other_f1/f3`)**: Mean Stage-1 / `f1` / `f3` across *other users'* feeds (`18.9%` val coverage, `8.1%` on `~has_fut`; already proved **`+0.00013–0.00014` val NDCG** on top of `Stage-1 + V8`!). Coverage grows toward Private Days 3–4!
  2. **Fixed Val-Refreshed `g16` (post-P0.1 fix) + Refreshed `xp_imp_c50` + Strictly-Future Other-User Histories (`h_fut` / `runs/hfut-bayes-v1`)**: Cuts `test` staleness by 2–5 days and covers `~129k+` `has_fut=0` test rows via later other-user histories!
  3. **Exact Bernoulli Laplace `ItemEB` (P1.7 fix)** calibrated on non-future `val_clean - wcp_v` (`12.7%` test coverage, eliminates `-0.08` Jensen penalty on top-10 contenders).

### Breakthrough 7: Exact Expected-NDCG Bayes-Risk Reranking Over Coupled Posteriors *(Zero-Training-Cost Math!)*
- **Method:** Exact Bayes-optimal ranking for full-list NDCG sorts by $s_i^{\star} = p_i \cdot \mathbb{E}\!\left[\frac{1}{\text{IDCG}(K)} \;\middle|\; y_i = 1, \mathbf{x}\right]$. Given calibrated post-CP probabilities $p_1, \dots, p_M$ + category / near-copy (`cos > 0.92`) co-click correlation (`2.01×`), compute $\mathbb{E}[1/\text{IDCG}(K) \mid y_i = 1]$ via exact Poisson-Binomial DP or 64 vectorized Monte Carlo draws per feed. Adjusts naturally for multi-click dilution and high-confidence CP jumps with **zero fitted parameters**.

### Breakthrough 8: "Private Day-4 Lag + Thinning Simulator" Gate (Anti-Shakeup Protection)
- **Method:** Add two mandatory witnesses to `tools/audit_v047b_gate.py`:
  1. **Stale-Val (11.2d lag):** Replay `val` with `luo`/`covis`/`g16`/`xp_imp_c50` built strictly from `train <= Sep 11`.
  2. **Day-3/4 Thinned-`has_fut` Val:** Randomly thin `val` observers to Test Day-3 density (`7.9%` `has_fut`, `rem_h <= 24h`) to verify horizon-aware CP centering, `poplight` share, and Private rescue signals genuinely hold up under Private conditions.

---

## Part 5 — Prioritized Execution Checklist

### Phase 1 — Immediate CPU Guardrails & Quick Wins (Minutes, Zero Risk)
- [ ] **Block promotion** of current `*_g16ref` (P0.1), `R292v4` (P0.5), and `CP10_BP`/`fj10` self-feedback (P0.4) into `v047b`/`v048`.
- [ ] Exclude `~feed_has_hit` in `fit_qsm_w` / `cv_user_qsm` (P1.4, fixes 5.19% L2 weight distortion).
- [ ] Split `same_user_repeat_neg_mask` into `-3.0` (`ord == 1`) vs `-0.68` (`ord > 1` & `val→test`, P1.8, rescues 248 mostly-Private rows).
- [ ] Upgrade `ItemEB` to **non-future `val_clean - wcp_v` calibration + exact Bernoulli Laplace MAP / `cal[0]`** (P1.7).
- [ ] Fix `exp_research_track5_cp_orth.py:134-137` filenames and audit `FT_clean42` hedging (P1.6).
- [ ] Test **`M < 50` `poplight` weight boost** (`0.40` vs `0.20`), confidence-preserving pooling (fixing `fz_sd`), and feed-weighted `lm_mu = 4.080` (P1.9).
- [ ] Add **Private Day-4 Lag + Thinning Simulator** witness to `audit_v047b_gate.py` (Breakthrough #8).

### Phase 2 — Fast High-ROI Rebuilds (~1–2h GPU/CPU)
- [ ] Fix `build_causal_global16.cpp:221-230` (remove in-place normalization in `accum_past_stage`, refresh cols 14–15) and re-run `refresh_g16_from_val.py` cleanly (P0.1).
- [ ] Rebuild **Counter-Physics v11 + `fj11` + `QSM-CP`**: 6-shard Moscow-day outage-clean windows, un-memorized `L6+M6` + Stage-A absorber across all 3 families, true empirical latency kernel (`>16m` floor), exact `row_id` Cavity BP (`q_prob=p_prior`, `step_v>0` gate removed, $\lambda_{\text{unobs}}$), strictly-future `fut_idx`, masked BiGRU + fixed `dphi_step`, horizon-aware Bayes centering, and `val→test` past bridge (Breakthrough #2).
- [ ] Train **Within-Feed Cross-Item Posterior Coupling** on 6-shard `533k` feeds (`has_fut=1 → has_fut=0` transfer, Breakthrough #3) + add **`LOO_other_s1` + `h_fut`** (Breakthrough #6).
- [ ] Fix `finetune_muon_tabr.py` (`/ max_feeds`, paired-aligned `val_pre`, avg-tie `cov_rk`, unified `seed=42` folds, `--no-gk26`) and run **Cross-Fitted Privileged Soft-Target Val FT** (Breakthrough #5).
- [ ] Benchmark **Coupled Expected-NDCG Bayes-Risk Reranking** (Breakthrough #7).

### Phase 3 — Flagship Next-Gen Stage-1 Breakthroughs (Largest Ceiling Jump)
- [ ] Fix `avito/muon_tabr_ranker.py`: `build_pseudo_batch` (5 bugs), `drop_raw_idx` + `pre2_hmax32`, `prod_order_aux_loss / max_feeds`, `float32` `f1..f5` + `1e-5` flags, `log1p(ctx21)` + `et==1` up to 256, `st_drop` on `xp_imp_c50`, `TabM` no-WD `r`/`s` (P0.2, P0.3, P0.6, P0.7, P1.9).
- [ ] Fix `train_traj_encoder_gpu.py` & `build_train_pre2_gpu.py`: `no_test` leak, joint `id_drop` on `id_bias`, export **`pre_fe_noid`**, paired affine alignment, 2-variant (`id64 no-bias` + `id128 bias`), stitch 21.8% evicted histories (P0.3).
- [ ] Fix `score_gen2_teacher_3m.py` (`tr.set_domain_mix(p_rand)`, std-norm, `tf32=False`) and build **Train-Side Privileged "God-Teacher" (`PFD-Avito`: LOO-COEC + dense train `f5` + exact `pos`/`M-1-pos` debiasing)** (Breakthrough #1).
- [ ] Distill genuinely diverse **Next-Gen Stage-1 Flagships**: **`MuonTabR-Edge`** (8-ch pairwise set-attention + rich cross-attention + `et>1`/`es==2`), **true lag-proof `poplight + pre_fe_noid`**, and **Joint Causal Next-New-Item History Ranker** (Breakthrough #4), gated strictly at pool level (no SWA collapse!).
