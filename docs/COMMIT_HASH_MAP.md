# Commit hash map (history rewrite of 2026-12-18)

On 18 December 2026 the history of this repository was rewritten to edit commit messages.
No file content, author, committer or date changed, but every commit hash changed.

* Hashes quoted in the docs (`README.md`, `docs/CONFIRMATORY_RESULTS.md`, `docs/RESEARCH_NOTES.md`,
  `docs/v2/ROADMAP_V2_1.md`, `docs/v2/experiments/ROUND2_interpretation.md`) were updated to the new hashes.
* The `code_commit` values in `outputs/v2/*/*_results.json` were written by the runs themselves and are
  kept as recorded. They, the `v1` branch `deepsense6g-multimodal` and older versions of any file use the
  old hashes: look them up below.
* The `v1.0` tag now points to `dbf4fc9` (was `5e8b049`).

Commit order and dates are unchanged, so a pre-registration commit still predates the results it froze.

The table lists the 210 commits that were on GitHub before the rewrite, oldest first.

| Old | New | Date | Subject |
|---|---|---|---|
| `20afaf4` | `010db2c` | 2026-09-28 | Scaffold project: Hydra config system, LSTM + transformer beam predictors, metrics, training loop, synthetic smoke-test dataset |
| `06c7784` | `dbe87e1` | 2026-09-28 | Implement real DeepMIMO data pipeline: o1_60 scenario loader, DFT beam codebook labeling, first real-data training results |
| `88fb00e` | `3a4fa47` | 2026-09-28 | Scale to all 18 BS locations, fix train/val leakage, add LR schedule |
| `2eb2283` | `f54bc76` | 2026-09-30 | Add DeepSense6G Scenario 9 pipeline, multimodal fusion transformer, ITU DBA fix |
| `b4ed682` | `5dbc31c` | 2026-09-30 | Add grouped k-fold evaluation, power-ratio metric, recurrent multimodal baseline, per-fold backbone fine-tuning |
| `0915e5a` | `99a9a87` | 2026-11-04 | Fix dependency pins and DeepMIMO codebook docstring |
| `b88e482` | `741da92` | 2026-11-04 | Add 3GPP dB KPIs, kinematic baseline, overhead eval, radar modality, soft labels |
| `998fd4c` | `c180042` | 2026-11-04 | Add report figures, research notes, demo mockup, session handoffs |
| `47b652d` | `cca8b08` | 2026-11-04 | Add cross-fitted (out-of-fold) camera features |
| `06b10b5` | `1e89351` | 2026-11-04 | Add BM-Case1 spatial beam prediction (Set B subset of Set A) |
| `8f1f744` | `814794a` | 2026-11-04 | Handoff addendum: OOF queue, BM-Case1, DT31, blockers |
| `0d0d849` | `bf6169e` | 2026-11-04 | Load DeepSense6G Scenario 31: column aliases, NaN power rows |
| `4fa4572` | `b0d2e25` | 2026-11-04 | Radar extraction: read Scenario 31's .npy cubes |
| `e583b72` | `f0b5375` | 2026-11-04 | crossval: --scenario-dir/--csv-name (defaults unchanged, Scenario 9) |
| `7f8ce06` | `24bc655` | 2026-11-04 | crossval: --checkpoint-dir/--log-dir so other scenarios never overwrite Scenario 9 runs |
| `1965d7e` | `ab30f9d` | 2026-11-04 | Handoff: Scenario 31 facts, queue, checkpoint incident |
| `0df00e8` | `2d5dde9` | 2026-11-04 | docs: demo dashboard plan (multimodal viewer + prediction overlays); handoff sec 11 |
| `e5ba090` | `9866fd7` | 2026-11-05 | demo: multimodal viewer stage 1 (camera, satellite map, beam power, LiDAR 2D/3D, range-angle, range-Doppler) |
| `0beb2fb` | `f80d637` | 2026-11-05 | Handoff 11a: OOF hang (commit limit) and resume chain |
| `ea3b4ef` | `c893427` | 2026-11-05 | Handoff 11b: OOF camera embeddings fail the leakage probe; CV stopped, fix planned |
| `d22356a` | `d98bdb0` | 2026-11-05 | Camera fix: cross-fitted camera probabilities as the camera input (probe passes) |
| `7ec88ab` | `b55634a` | 2026-11-05 | Handoff 11d: Scenario 31 CV results, inf dB metric, parallel camera runs |
| `d0fdec5` | `ac0d2e5` | 2026-11-05 | Camera fix results (S9) and per-frame checkpoint rescoring with SNR strata |
| `6f3f050` | `707c242` | 2026-11-05 | Rescore: match crossval batch size; S31 per-frame rescoring results (handoff 11f) |
| `bf2a7ac` | `86df108` | 2026-11-05 | S9 camera comparison complete; S31 camera fix chain (logits-only OOF, scenario-aware probe) |
| `eeb2aac` | `0c6f727` | 2026-11-05 | Handoff 11h: paused at user request, resume instructions |
| `3793e1b` | `b32d37c` | 2026-11-05 | Handoff 11i: resumed S31 camera chain; correct the pause time in 11h |
| `594be5e` | `dc22fba` | 2026-11-05 | README: 2026-11-05 status (cross-fitted camera, radar, soft labels, Scenario 31 strata) |
| `219b593` | `767b890` | 2026-11-05 | Figures: cross-fitted camera (S9) and link-present strata (S31), linked in README |
| `0da0552` | `7814cc6` | 2026-11-05 | Handoff 11k: Scenario 9 per-frame predictions for the demo |
| `ecc8d0c` | `afa190a` | 2026-11-05 | BM-Case1: scenario-aware, floored scoring of unmeasured beams, link-present strata; S31 run started |
| `9a91e68` | `1a99c3e` | 2026-11-05 | Handoff 11m: S31 BM-Case1 results; CPU job slowed the camera fine-tunes, new ETA |
| `87ad919` | `f7f6167` | 2026-11-06 | Add 3D LiDAR as a fifth modality (S31): polar BEV residual maps |
| `aeb3fd4` | `d3a4b57` | 2026-11-06 | Handoff 11n: soft-label S31 CV, LiDAR modality, co-run limits |
| `31f8001` | `57f0259` | 2026-11-06 | Handoff 11n addendum: overnight supervisor, stray LiDAR start |
| `2a89b04` | `4d28585` | 2026-11-06 | Handoff 11o: S31 camera fix and soft-label results |
| `bbe22a5` | `f2752ec` | 2026-11-06 | S31 LiDAR CV results (raw BEV maps do not help); queue camprob + LiDAR CV |
| `8157da6` | `155dae5` | 2026-11-06 | Cross-fitted LiDAR beam log-probs (camera fix applied to LiDAR) and S31 chain |
| `74c883a` | `a87a246` | 2026-11-06 | S31: camprob + LiDAR maps results, LiDAR log-prob probe passes, parallel LiDAR CV |
| `914918d` | `5435694` | 2026-11-06 | S31: LiDAR verdict, overhead curves on S31 with link strata, README status 2026-11-06 |
| `f0d824b` | `7cd532a` | 2026-11-06 | Late fusion with leave-one-fold-out weight: LiDAR adds nothing beyond camera on S31 |
| `0664c15` | `2d83b00` | 2026-11-06 | Cross-scenario test: train S9, test S31 (zero-shot, flip check, fine-tune, reverse-pass aug) |
| `c441f7c` | `d7c39d7` | 2026-11-06 | LiDAR v2: beam-sector crop, fine azimuth bins, ground cut, two-channel maps; chain for S31 |
| `769221b` | `02641ec` | 2026-11-06 | DT31 digital twin: 64-beam powers from ray-traced paths, S31 alignment, loader; sim-to-real runner |
| `959aa20` | `147a354` | 2026-11-06 | Handoff 11t: LiDAR diagnosis, three overnight jobs |
| `b332b30` | `695fa67` | 2026-11-06 | LiDAR v2 verdict: better alone (+5 pts), still nothing over the camera; README |
| `272abfc` | `29da6f6` | 2026-11-06 | Handoff 11v: S9->S31 transfer results |
| `946dfa1` | `add6df1` | 2026-11-06 | Sim-to-real: low-data regime and GPS-from-twin arms |
| `26daa6b` | `85d914b` | 2026-11-06 | Handoff 11w: DT31 sim-to-real results, follow-ups queued |
| `ad8a54a` | `2134fb4` | 2026-11-06 | sim_to_real: predict through the loader so GPS reaches the model |
| `9759dde` | `551114d` | 2026-11-06 | late_fusion: optional per-model checkpoint dir; 60-epoch GPS control launcher |
| `f4f7069` | `4ac8719` | 2026-11-06 | sim_to_real: --scratch-only for epoch-matched controls |
| `9513382` | `c6dd71b` | 2026-11-06 | handoff 11x: DT31 low-data curve, epoch-matched controls, 30-epoch undertraining |
| `940f03d` | `32daed6` | 2026-11-06 | docs: project audit 2026-11-06 (training, data, evaluation) |
| `44bfa99` | `00de19e` | 2026-11-07 | Track launch scripts and result files (outputs/*.ps1, *.jsonl, *.json) so README numbers are traceable |
| `70500e3` | `c82ba30` | 2026-11-07 | README: mark claims undermined by the audit |
| `fcef765` | `24e24a4` | 2026-11-07 | DT31 codebook chosen per fold on training passes only (audit finding 3) |
| `274c71b` | `e0ee827` | 2026-11-07 | Protocol v2 recipe: causal geometry GPS features, pre-LN + token LayerNorm, warmup, grad clip, early stopping on an inner pass split; shared model_extras for train/rescore/fusion |
| `7e53913` | `212a472` | 2026-11-07 | sim_to_real: --recipe v2 (early stopping on inner pass splits, grad clip, geo GPS) |
| `9361299` | `37a52e7` | 2026-11-07 | BM-Case2: temporal prediction from Set B L1-RSRP history, closed-loop overhead (audit finding 8) |
| `d229213` | `5c57449` | 2026-11-07 | compare_models: pass-level bootstrap CIs and sign-flip p for paired comparisons (audit finding 7) |
| `44dade0` | `efd6505` | 2026-11-07 | handoff 11y: audit -> protocol v2 state |
| `5aadc9d` | `7b820ec` | 2026-11-07 | crossval/rescore: --arch override for recipe ablations |
| `7187e25` | `310a974` | 2026-11-07 | measure_complexity: params, FLOPs (fast-path and LSTM corrected), single-core CPU latency per config |
| `19d5a15` | `dee9f85` | 2026-11-07 | compare_models: JSON-safe fold counts |
| `8c30bd9` | `5cd713f` | 2026-11-07 | crossval --budget-grid: nested cosine epoch-budget selection on the inner pass split, refit on all training passes (camera-only lost 1.7 pts under early stopping) |
| `9cf464a` | `9521f2a` | 2026-11-07 | GPU driver reset with 8 jobs: max 3 GPU jobs, serial resume chain; launchers for v2/v2g/S9/S32-34 camera |
| `6b6eedb` | `a3339d3` | 2026-11-07 | BM-Case2 per-frame closed-loop files + pass-level compare_case2; v2g budget-grid results on S31 |
| `1f06795` | `c4c4619` | 2026-11-07 | Pre-registration: confirmatory test on untouched S32/S33/S34 (frozen recipe + analysis) |
| `ff8320a` | `a2333f6` | 2026-11-07 | README: audit section with final-recipe S31 results and the pre-registered confirmatory test; late result records |
| `2ad165b` | `f18c08c` | 2026-11-07 | S9 under the final v2g recipe: camera claim holds with pass-level CIs (+3.3 / +6.3 pts over beam history, 136 passes) |
| `6a952e0` | `4d2752d` | 2026-11-07 | Confirmatory camera parts: run each scenario as soon as its camera features exist (S34, S32, S33) |
| `be607a0` | `ecb6f54` | 2026-11-07 | Camera cross-fitting one scenario at a time (S34 -> S32 -> S33) |
| `a5f17ee` | `3591970` | 2026-11-07 | probe_image_features: skip the frozen baseline when its feature file does not exist (S32-S34) |
| `98098e1` | `8c75f8e` | 2026-11-07 | Verified literature and 3GPP notes; fix doc errors the verification confirmed |
| `2342f06` | `e1068ee` | 2026-11-07 | Exploratory post-hoc metrics on saved predictions: DBA, 3GPP Top-K/1, late fusion |
| `f733aa5` | `f35dd43` | 2026-11-08 | Confirmatory results: P1/P3/P4 confirmed on S32-S34, P2 (camera) inconclusive with harmful direction |
| `b19162b` | `81f2c93` | 2026-11-08 | Record camera-feature hashes and write times used by the confirmatory runs |
| `b757c9a` | `d669a1f` | 2026-11-08 | Opt-in split controls: random window-level folds and per-fold training-pass subsampling |
| `a6874f8` | `1e2bfec` | 2026-11-08 | BM-Case2: opt-in quantised L1-RSRP reports (--rsrp-quant abs1\|diff2); analysis scripts |
| `9ff56dc` | `3a232fb` | 2026-11-08 | Exploratory gated late fusion (gate_gps_cam): GPS and camera branches, learned per-sample gate |
| `45031cc` | `7bd302f` | 2026-11-08 | Exploratory queue supervisor: <=3 GPU jobs, one image fine-tune, auto-restart, priority start |
| `1c1bcbd` | `29b628d` | 2026-11-08 | Exploratory: random-split control on S9/S31-S34 (inflation grows as drives shrink; hides 34-67% of GPS's advantage) |
| `6e16d83` | `e31679a` | 2026-11-08 | Fix exploratory unit runner: Sc alias hang and shared-log lock |
| `90762f6` | `64ff880` | 2026-11-08 | Add exploratory quantised-RSRP analysis (P3/P4 under quantisation, per-arm cost vs exact) |
| `e133d9c` | `1a57e35` | 2026-11-08 | s9_small_data: serialise numpy float32 in the JSON output (crashed after printing) |
| `5e3c42a` | `33110e9` | 2026-11-08 | Exploratory results: quantised L1-RSRP (P3/P4 hold in all 16 cells, learned lead grows); S9 small-data preview |
| `4f23dc6` | `8062a67` | 2026-11-08 | Soft-label experiment (exploratory): --soft-mix / --label-smoothing arms, tests, CPU/GPU queue; design fixed before results |
| `f7202b0` | `3f49ce8` | 2026-11-08 | Exploratory results: gated fusion (follows the better branch; beats early fusion on S32-S34, still slightly behind GPS) and final S9 small-data (12/25/50/109 drives) |
| `05772c2` | `c69a543` | 2026-11-08 | Soft-label experiment: add S9 on the GPU (design addition before any result analysed); second runner via -Only / -NoCpuHold |
| `d6d01d5` | `2a749d7` | 2026-11-08 | Soft-label analysis script (mix-ls, mix-hard primary; ls-hard context; hard vs reference sanity), pass-level |
| `86696cd` | `6166c62` | 2026-11-08 | Exploratory results: soft labels (S9, S31-S34) - no mix-over-label-smoothing benefit (2/40 cells p<0.05, \|diff\| <= 0.02 dB) |
| `5e8b049` | `dbf4fc9` | 2026-11-08 | Research reports (2026-11-08): literature, dataset ceiling, model audit, dataset survey (DeepSense other / real / synthetic), standards and blind spots, tolerance re-score |
| `4b5fcca` | `a629d70` | 2026-11-08 | v2 charter: question, sites, protocols A/B/C, horizons in seconds, overhead-curve metrics, baselines, decision rules |
| `96e55ad` | `45e09a3` | 2026-11-08 | Engineering tooling: pyproject metadata, ruff/mypy/pytest config, CI, pre-commit, Dockerfile, docs |
| `8fdd090` | `31b5769` | 2026-11-08 | Merge v2-tooling: pyproject extras + ruff/mypy/pytest config, CI workflow, pre-commit, Dockerfile, engineering guide |
| `637c613` | `19aba98` | 2026-11-08 | v2: batched multi-replica training engine (vmap + fused per-replica AdamW) |
| `579f0f2` | `dd069b3` | 2026-11-08 | v2 data platform: scenario registry, uniform frame table, horizon-in-seconds windows, pass/site splits, data cards + manifest |
| `db4022f` | `a767540` | 2026-11-08 | Merge v2-train: batched multi-replica training engine (vmap + fused AdamW), v1-equivalence tests, GPU benchmark (8.3x per replica at M=15) |
| `9839bf9` | `a925a9c` | 2026-11-08 | Merge v2-data: scenario registry, uniform frame table, seconds-horizon windows, pass k-fold + leave-one-site-out, data cards + manifest |
| `1e7ade8` | `1f6786d` | 2026-11-08 | v2 evaluation harness: metrics, baselines, pass-level stats, report, smoke script |
| `fbfb347` | `eaaf0a9` | 2026-11-08 | Local CI gate (ruff, strict mypy on v2, full pytest incl. data tests) while GitHub Actions is blocked at account level |
| `f422354` | `f86eaa3` | 2026-11-08 | Merge v2-eval: metrics (3GPP KPIs, overhead curve, DBA), baselines (hold, local sweep, hierarchical, GPS kNN, GBM), pass-level stats (Holm, MDE, LOSO), report |
| `5eaeee0` | `214c0a6` | 2026-11-08 | E1 pre-registration: protocol-A benchmark (4 sites x 4 horizons, overhead curve, primary family tf_beam_gps vs GBM, Holm per site) |
| `2225b90` | `a8a64bf` | 2026-11-08 | v2: pass ruff and strict mypy (type annotations only) |
| `bbd4634` | `65cbda9` | 2026-11-08 | Merge v2-lint: v2 package passes ruff and strict mypy (annotation-only; 0 real bugs) |
| `d43545e` | `0b6f887` | 2026-11-08 | Note: beam index vs bearing per site (same sign everywhere, slope ~34-48 beams/unit sin, boresight not in metadata -> E2 needs zero-shot and calibrated GPS variants) |
| `27e0f89` | `4a6f0df` | 2026-11-08 | v2 E1 experiment pipeline: features, tf_beam_gps, batched budget selection + refit, baselines, contrasts (Holm per site), resumable runner |
| `f3e2893` | `eeae830` | 2026-11-08 | Merge v2-pipe: E1 pipeline (features, budget select + refit in batched trainer, baselines, contrasts), tf_beam_gps via v1 MultimodalBeamTransformer |
| `aaf7a13` | `411e572` | 2026-11-08 | E1: sanity check passes on v1's frame set; add full-vs-pass-start window split to reporting (design unchanged) |
| `9c1b006` | `3824720` | 2026-11-08 | E2 pre-registration: leave-one-site-out (4 sites now, S1-S8/S35 later), zero-shot vs calibrated GPS, primary family vs hold at equal K, transfer gap vs E1 |
| `a62a222` | `7470d13` | 2026-11-08 | E2 pipeline: site-agnostic GPS (zero-shot and first-pass calibration), LOSO folds, runner, contrast families T/G/S, tests |
| `9e86fed` | `ea91342` | 2026-11-08 | E2: implementation clarifications before any result (calibration reference = codebook-centre bearing; smoke boresights within 6 deg of the note) |
| `fd817b5` | `c85676e` | 2026-11-08 | Merge v2-e2: leave-one-site-out pipeline (site-agnostic GPS, zero-shot + calibrated, 12-replica batched training, families T/G/S) |
| `c505359` | `d48cbd7` | 2026-11-08 | v2 deployment-readiness layer: ONNX/INT8 export, confidence policy, closed-loop replay, drift monitor, FastAPI service |
| `688aa71` | `9e72c44` | 2026-11-08 | Merge v2-deploy: ONNX/INT8 export + latency, adaptive-K policy with safe fallback, closed-loop replay simulator, drift monitor, FastAPI service (engineering measurements on an untuned model) |
| `569cca5` | `95d68e3` | 2026-11-08 | E3 pre-registration (before any E1/E2 result): angle-aware beam tokens, expected-dB loss, regularisation, combined, vs E1 tf_beam_gps control; adoption rule |
| `ea5b375` | `4f0da89` | 2026-11-08 | E3 implementation: arms A1-A4 (angle-aware beam tokens, expected-dB loss, regularisation), runner, analysis, tests |
| `b539c53` | `b1ff12f` | 2026-11-08 | E3: implementation clarifications before any result |
| `ccd81df` | `196b900` | 2026-11-08 | Merge v2-e3: E3 arms (angle-aware tokens, expected-dB loss, regularisation, combined), runner + analysis; control path golden-tested bit-identical |
| `bc159c7` | `6e823a0` | 2026-11-08 | E3 driver: run each site as soon as its E1 control files exist (GPU-job limit respected) |
| `ae1ef8a` | `c256a79` | 2026-11-08 | Golden content hashes of the five existing scenarios, generated from the unchanged HEAD loader (git archive copy) |
| `cab77e6` | `4f3532f` | 2026-11-08 | Ingest DeepSense6G S1-S8 and S35: registry, additive loader layouts, data cards, site clustering and beam-orientation notes, tests |
| `7db9ef9` | `00db48e` | 2026-11-08 | Fix ingest tests (anomalies key, seconds-only spread) |
| `74b2556` | `68db795` | 2026-11-08 | Merge v2-ingest: DeepSense S1-S8, S35 in the registry (data-driven site ids from BS GPS), loaders for new layouts, data cards, orientation addendum; existing 5 scenarios golden-identical |
| `c7b0c22` | `2d2aa0f` | 2026-11-08 | E3 golden test: tolerate thread-count float32 reduction differences (atol 1e-5); was failing at OMP_NUM_THREADS=2 on unchanged code |
| `a06cb94` | `3d12afe` | 2026-11-08 | E2b site list fixed before any E2 result: 8 data-driven sites (S35 excluded: no link frames), per-scenario calibration, S3/S4/S7 flagged |
| `e34babc` | `44280bb` | 2026-11-09 | E1 complete (all 4 sites, resumed after the 20:59 registry crash) and E2 analysed against E1: results JSON + tables-only drafts |
| `f8cecb9` | `8b25421` | 2026-11-09 | E3 complete (4 sites x 4 arms x 4 horizons); analysis over all sites: no arm meets the pre-registered adoption rule, control stays default |
| `242c673` | `3ec1184` | 2026-11-09 | E2b: 8-site leave-one-site-out (per-scenario calibration and exclusion, family G on E1 sub-sites, flagged sites), tests; E2 path byte-identical |
| `22b79aa` | `5b75fea` | 2026-11-09 | Merge v2-e2b: E2b runner (8 sites) |
| `7e44c52` | `fddc39b` | 2026-11-09 | Round-1 interpretation of E1/E2/E3 against the pre-registered reading rules (no arm adopted; transfer poor) |
| `f628f81` | `47daed1` | 2026-11-09 | E2 family-G lookup: sites outside both registries keep the E2 behaviour (fixes the synthetic pipeline test); E2/E2b outputs unchanged |
| `ffbb83d` | `f7d80e8` | 2026-11-09 | Merge v2-e2b: family-G lookup fix |
| `2c08ea5` | `8b2841d` | 2026-11-09 | v2 E2b results (8-site leave-one-site-out) and interpretation |
| `c2e0a46` | `1943901` | 2026-11-09 | v2 E4 pre-registration: site adaptation with a few labelled passes (Case 2A) |
| `549f892` | `901103c` | 2026-11-09 | v2 E4 site adaptation: runner, analysis, script, tests |
| `68118ba` | `8b7e655` | 2026-11-09 | Merge v2-e4: E4 site adaptation |
| `9f975e1` | `d3e68fc` | 2026-11-09 | v2 E4 results (site adaptation) and interpretation |
| `8ad468f` | `353b1bf` | 2026-11-09 | v2 E5 pre-registration: closed-loop deployment replay with the E4 recipe |
| `7ffe158` | `804b254` | 2026-11-09 | v2 E5 deployment replay: runner, script, replay input fix, tests |
| `2d02896` | `d97ffcb` | 2026-11-09 | Merge v2-e5: E5 deployment replay |
| `16a51cb` | `590fbdc` | 2026-11-09 | v2 README overview, DeepSense licence/citation, model card |
| `3dbfef6` | `5f94239` | 2026-11-09 | v2 E5 results (closed-loop deployment replay) and interpretation |
| `d4775c1` | `ae1669a` | 2026-11-09 | Demo stage 2: E5 closed-loop predictions in the viewer |
| `4531748` | `f44db0a` | 2026-11-09 | v2 MLflow tracking: E1-E5 results logged to a local store |
| `bcddeaf` | `9e3dbd9` | 2026-11-09 | v2 E6 pre-registration: drift monitor (broken vs healthy model) |
| `7123825` | `cdaf39c` | 2026-11-09 | v2 E6 code (LossMonitor, runner, script) and experiment configs |
| `f8893d6` | `398d724` | 2026-11-09 | Demo: beam-direction cones on the map from the calibrated beam-to-bearing fit |
| `527874a` | `5b08f14` | 2026-11-09 | v2 E6 results: drift monitor not validated; service monitor off by default |
| `37e4ea2` | `82634ce` | 2026-11-09 | v2 E6b pre-registration: monitor detection of a rotated (mis-calibrated) array |
| `d85351a` | `5412675` | 2026-11-09 | v2 E6b results: loss-window monitor validated against a rotated-array fault |
| `e6abe31` | `5c5539c` | 2026-11-09 | Research: record cross-dataset access check (DataPort subscription wall, Dataverse e-FLASH is images only) |
| `4f71f2a` | `536280f` | 2026-11-09 | Docker: verify the CPU image; pin torch 2.6.0, add serve extras, document build/test/serve |
| `77d5567` | `dc44788` | 2026-11-09 | Post-review fixes: honest claims, service position frame, demo corrections |
| `f4b5d73` | `0c7757c` | 2026-11-09 | v2.1 roadmap and E7 pre-registration (baseline suite, realistic measurement) |
| `9e7ecc3` | `0b013f9` | 2026-11-09 | E7 implementation: measurement model, non-learned strategies, runner |
| `9dcad32` | `8e288a4` | 2026-11-09 | E7 results: learned predictor vs strong non-learned baselines |
| `be36955` | `4ba546d` | 2026-11-09 | E8 pre-registration: physics-anchored hybrid (tracker + learned predictor) |
| `cb98df7` | `76e64be` | 2026-11-09 | E8 implementation: fusion/union hybrids of ft_2 (or loso) with the self-calibrating tracker |
| `8054774` | `7bc60bd` | 2026-11-09 | E8 results: the pre-registered fusion hybrid fails RR1-RR3 (negative result) |
| `ecc7ee1` | `689b397` | 2026-11-09 | E8b pre-registration: confirm the union hybrid on unused passes 3-4 (pooled, C1) |
| `f5f4f12` | `c7424f0` | 2026-11-09 | E8b implementation: fresh-pass drive set (A_4 minus A_2) and pooled analysis |
| `6b34e9d` | `033d548` | 2026-11-09 | runner_e8: type annotations (mypy strict) |
| `beca07d` | `533990f` | 2026-11-09 | E8b results: union hybrid confirmed on unused passes (pooled, realistic measurement) |
| `18362aa` | `cea1c33` | 2026-11-09 | E9 pre-registration: 3GPP-timed system replay (placement, GPS budget, cost model) |
| `e97dda4` | `7f3bba9` | 2026-11-09 | E9 implementation: 3GPP cost/SE mapping, GPS degradation, grid and uplink replays |
| `af022f5` | `a39e61a` | 2026-11-09 | E9 amendment 1: exclude frames j <= d (no fix can exist yet) from both sides of grid contrasts; record per-frame sweeps |
| `b9262ce` | `93bb0b6` | 2026-11-09 | E10 pre-registration: exposure bias (gps_2 mechanism arm, noise and DAgger fixes) |
| `180c781` | `6547d5e` | 2026-11-09 | E10 implementation: gps_2 mechanism arm, noise and DAgger fine-tunes, closed-loop replays and analysis |
| `97a7115` | `b6316af` | 2026-11-09 | E9 + E10 results: system replay (amendment 2, post hoc corrected delay reference) and exposure bias |
| `e1457f3` | `740b42b` | 2026-11-09 | E11 pre-registration: conformal beam shortlist (split + audit-only ACI), calibrated on passes 3-4 |
| `8d3b995` | `92ea3f0` | 2026-11-10 | E11 implementation + amendment 1 (calibrate in the K=1 closed loop): conformal shortlist, ACI from audits, per-frame coverage in the replay |
| `bbe3fc7` | `c72cfdf` | 2026-11-10 | E11 results: conformal shortlist valid at 8/8 sites (RR1), not efficient (RR2 3/8); docs |
| `3412385` | `1040f01` | 2026-11-10 | E11 write-up: correct the overhead ratio (1.1-3.9x, from the results file) |
| `a18d835` | `de491f5` | 2026-11-10 | E12 pre-registration: spatially grouped hold-out (200 m rule) and session-split adaptation |
| `5bd564e` | `38b042d` | 2026-11-10 | E12 implementation: grouped hold-out folds, session-split fine-tune, replay and analysis (smoke ok, regression identical) |
| `118930c` | `96cf2a6` | 2026-11-10 | E13 pre-registration: BM-Case2 with a fixed Set B (8/16 beams), model value over Set B and parity with the hybrid |
| `bd80518` | `aabe05f` | 2026-11-10 | E13 implementation: fixed Set-B strategy (observed Set-B features), Set-B model training/export/parity, replay and analysis (smoke ok: feature parity exact, regression identical) |
| `375e896` | `b7c43af` | 2026-11-10 | Life-cycle management, per-UE service sessions, live demo mode, claims as tests (roadmap optional items 3-5) |
| `f4ec2f6` | `006170c` | 2026-11-10 | DEPLOYMENT: v2.1 image checked in Docker (per-UE union hybrid 1.07 ms p50; ladder refuses an out-of-site scenario) |
| `7ef3eeb` | `b5d7492` | 2026-11-10 | v2 figures from the committed results: C1 closed loop per site, exposure bias (E10), conformal coverage (E11) |
| `457a417` | `b8b2950` | 2026-11-10 | Merge v2-eng: life-cycle management, per-UE sessions, live demo, claims as tests, v2 figures |
| `389e7e2` | `9252d21` | 2026-11-10 | E12 results: union hybrid survives spatial grouping (RR2) and one-session adaptation (RR4); per-site robustness (RR1) and model-only session transfer (RR3) not met; docs + claims test |
| `7832837` | `bdab871` | 2026-11-10 | Workshop-paper draft (E1-E12; E13 pending), numbers from committed results |
| `00de7fe` | `3b647db` | 2026-11-10 | E13 results: Set-B BM-Case2 adds value over the same Set B (RR1 7/8), not at parity with the union hybrid at equal beams (RR2 4/8); exposure-bias-free verified; docs, paper, claims test |
| `8e0d4c6` | `a2ea4ee` | 2026-11-10 | Demo: fix live mode on Scenario 31 (HH:MM:SS-us times), one-command launcher, viva runbook |
| `dfe5453` | `32e2844` | 2026-11-10 | Runbook: state only the mismatch costs that were measured |
| `ffc743c` | `a6e0d17` | 2026-11-10 | Demo: clear a finished live run's status when another drive loads; runbook S31 talking point |
| `1567f02` | `a8f97db` | 2026-11-10 | Demo redesign for the viva: guided 9-step demo, per-frame tracker/model beam roles, cost-vs-loss chart |
| `2238d6e` | `cd71308` | 2026-11-10 | Demo: full screen for each panel; other sensors as a page view instead of an overlay banner |
| `0c3e9a9` | `c546063` | 2026-11-10 | Demo: say why Scenario 9's LiDAR has no 3D view (the sensor is a 2D scanner: range and angle only) |
| `e3be6d0` | `cf395df` | 2026-11-10 | Demo: full-screen panels get playback controls, the timeline and (where relevant) the strategy bar |
| `8901502` | `fef8f2b` | 2026-11-10 | Demo: hover explanations, strategy comparison strips, live latency chart |
| `2888d92` | `bf3f768` | 2026-11-27 | Project report (NBA structure): sources, figures, build scripts, Word and PDF output |
| `7fa3332` | `9aa25d0` | 2026-11-27 | Report revision after review; remove assistant working notes from the repository |
| `759279d` | `5367d87` | 2026-11-27 | Report: signature blocks with a signing line and a separate date field |
| `50ae198` | `b601670` | 2026-11-27 | Report: remove content beyond the institute's structure (keywords, formal problem statement, synopsis note, extra tables and figures, deployment metrics, Appendix C, repository URL, extra declaration items) |
| `7bde79d` | `474cd69` | 2026-11-27 | Report: JIIT front-page format (cover, certificate and declaration wording and fields, acknowledgement signature) |
| `c22c0b7` | `cc70a29` | 2026-11-27 | Report: declaration name block flush right; shorter acknowledgement |
| `041cb4c` | `6b119e8` | 2026-11-27 | Report: declaration details on the left under place and date |
| `f71e2e6` | `aff4a6f` | 2026-11-28 | Report: frame constraints, economics, ethics and sustainability around deployment |
| `4968f4d` | `497b65d` | 2026-11-28 | Report: 70 pages in total, 30 references |
| `cc999bd` | `5ba7706` | 2026-11-29 | Demo: double-click launcher that opens the demo as a Chrome tab |
| `322eded` | `f2103ce` | 2026-11-29 | Demo runbook: describe the double-click launchers; keep .cmd files CRLF |
| `dc055fa` | `28ef543` | 2026-11-30 | Demo: "Inside the model" view (inputs/output and the attention network) |
| `82c77ed` | `271960b` | 2026-11-30 | Demo: revalidate JSON data so a cached manifest cannot hide the model internals |
| `da34e26` | `7ac4df6` | 2026-11-30 | License the code under Apache-2.0; NOTICE keeps DeepSense 6G material under CC BY-NC-ND 4.0 |
| `28c573b` | `ae518c1` | 2026-11-30 | License the code under Apache-2.0; NOTICE keeps DeepSense 6G material under CC BY-NC-ND 4.0 |
| `2e769b0` | `5f57175` | 2026-11-30 | License the code under Apache-2.0; NOTICE keeps DeepSense 6G material under CC BY-NC-ND 4.0 |
