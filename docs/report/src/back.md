# APPENDICES

The code, documentation and result files are available at https://github.com/Dakksh-Git/5G-Beam-Management. The DeepSense 6G data must be obtained from the dataset's own site under its licence.

## Appendix A: Dataset Summary (Data Cards)

TAB appdata | DeepSense 6G scenarios used (from the project's data cards). Link frames: best beam at least 3 dB above the scenario noise floor.
| Scenario | Site | Testbed | Frames | Drives | Rate (Hz) | Link frames |
| S1 | S1/S2/S31 | 1 | 2,411 | 29 | 8.0 | 94% |
| S2 | S1/S2/S31 | 1 | 2,974 | 34 | 8.0 | 94% |
| S3 | S3/S4 | 1 | 1,487 | 52 | 7.0 | 72% |
| S4 | S3/S4 | 1 | 1,867 | 72 | 7.0 | 57% |
| S5 | S5 | 1 | 2,300 | 29 | 8.0 | 96% |
| S6 | S6 | 1 | 915 | 12 | 8.0 | 62% |
| S7 | S7 | 1 | 854 | 63 | 5.0 | 36% |
| S8 | S8/S9 | 1 | 4,043 | 83 | 9.0 | 78% |
| S9 | S8/S9 | 1 | 5,964 | 136 | 9.0 | 92% |
| S31 | S1/S2/S31 | 5 | 7,012 | 52 | 10.9 | 19% |
| S32 | S32/S33 | 5 | 3,235 | 15 | 10.9 | 36% |
| S33 | S32/S33 | 5 | 3,981 | 18 | 10.9 | 81% |
| S34 | S34 | 5 | 4,439 | 31 | 10.7 | 89% |
| **Total** | **8 sites** | | **41,482** | **626** | | |

## Appendix B: Key Code Listings

**B.1 Tracker offset update (src/beammgmt/v2/deploy/tracking.py, abridged).** The union ranking itself is shown in {fig:code}.

```
def feedback(self, ctx, decision, swept_power):
    served = int(decision.beams[int(np.argmax(swept_power))])
    if decision.fallback:        # full sweep: re-anchor the offset
        d, j = ctx.drive, ctx.j
        if self.anchor and d.gps_valid[j]:
            self.offset = served - self.geo.centre(d.pos[j])
        return
    if decision.beams.size < 3 or not np.isfinite(self._centre):
        return
    db = {int(b): 10.0 * np.log10(max(float(p), 1e-30))
          for b, p in zip(decision.beams, swept_power, strict=True)}
    est = float(served)
    lo, hi = served - 1, served + 1
    if lo in db and hi in db:   # parabolic sub-beam peak estimate
        den = db[lo] - 2 * db[served] + db[hi]
        if den < 0:
            est = served + 0.5 * (db[lo] - db[hi]) / den
    # (edge cases of a contiguous sweep omitted)
    self.offset = (self.offset or 0.0) + self.alpha * (est - self._centre)
```

**B.2 Model construction (src/beammgmt/v2/models/zoo.py, abridged).**

```
MODEL_MODALITIES = {"tf_gps": ("gps",), "tf_beam": ("beam",),
                    "tf_beam_gps": ("beam", "gps")}

def build_model(name, num_beams, seq_len, gps_dim, seed, arm=None):
    mods = MODEL_MODALITIES[name]
    _compat.set_seed(seed)
    kw = {"token_norm": True, "norm_first": True}
    if "gps" in mods:
        kw["gps_dim"] = gps_dim
    return _compat.MultimodalBeamTransformer(
        num_beams=num_beams, modalities=mods, max_seq_len=seq_len, **kw)
# embed 64, 4 heads, 3 layers, feed-forward 256, dropout 0.1, pre-LN
```

**B.3 Reproduction commands (README).**

```
pip install -e ".[serve,dev]"
$env:PYTHONPATH = "src;scripts"; $env:BEAMMGMT_DATA_ROOT = "<path>\data\raw"
python scripts/v2_run_e1.py --device cuda       # E1 (resumable)
python scripts/v2_run_e2.py --design e2b --device cuda
python scripts/v2_run_e4.py --device cuda
python scripts/v2_run_e5.py --device cuda
.\scripts\ci_local.ps1                          # ruff, strict mypy, tests
docker build -t beammgmt:v2 .                   # container: tests by default
python scripts/v2_serve.py --model <site>/ft_2_seed0.int8.onnx `
    --scenario S9 --policy hybu --k 3 --require-sidecar
```

## Appendix C: Repository Structure and Documents

TAB appdocs | Main documents in the repository that hold the full records behind this report.
| Path | Content |
| README.md | Overview, results history, licence and citation of the data, run commands |
| docs/PREREGISTRATION_S32_S34.md, docs/CONFIRMATORY_RESULTS.md | v1 pre-registration and confirmatory results |
| docs/V2_CHARTER.md | v2 charter and rules |
| docs/v2/experiments/E*.md | Pre-registration and results of each experiment E1–E13 |
| docs/v2/experiments/ROUND1_interpretation.md, ROUND2_interpretation.md | Reading of the results against the rules |
| docs/v2/MODEL_CARD.md, docs/v2/DEPLOYMENT.md | Model card; export, service and Docker |
| docs/v2/data_cards/ | One data card per scenario |
| docs/v2/paper/DRAFT_workshop_paper.md | Workshop paper draft |
| tests/, tests/v2/ | 296 test functions, including tests/v2/test_claims.py |

# ANNEXURES

## Annexure I: PO/PSO Mapping

The mapping uses the programme outcomes as named in the institute's report structure. JIIT's published B.Tech outcomes number them PO1–PO12 (PO8 Ethics, PO9 Individual and team work, PO10 Communication, PO11 Project management and finance, PO12 Life-long learning), while the report structure uses a shorter list in which PO8 is "Individual and Collaboration Team work" in Chapter 1 and "Ethics" in Chapter 6. The chapter boxes follow the report structure exactly; the table below shows both meanings of PO8. Strength: 3 = high, 2 = medium, 1 = low.

TAB pomap | Mapping of project tasks to programme outcomes.
| PO | Outcome | Project tasks that address it | Level |
| PO1 | Engineering knowledge | mmWave propagation, NR beam management, array codebooks, transformer models, statistics (Ch. 1, 3) | 3 |
| PO2 | Problem analysis | Literature comparison by split and loop condition; research gaps; audit of own results (Ch. 1, 2) | 3 |
| PO3 | Design / development of solutions | Architecture, model, union hybrid, closed-loop replay, service with LCM and fallback (Ch. 3, 4) | 3 |
| PO4 | Investigation of complex problems | Confirmatory test and 13 pre-registered experiments with drive-level statistics (Ch. 4, 5) | 3 |
| PO5 | Engineering tool usage | PyTorch, ONNX Runtime, FastAPI, Docker, pytest, mypy, MLflow, git (Ch. 3, 4) | 3 |
| PO6 | The engineer and the world / society | Spectrum and energy relevance, V2I connectivity, secure service, honest limits (Ch. 1, 4, 6) | 2 |
| PO7 | Environment and sustainability | Airtime and energy reduction; small models; compute limits (Ch. 5, 6) | 2 |
| PO8 | Ethics; individual and team work | Ethics: licence compliance, pre-registration, negative results reported (Declaration, Ch. 6); individual and team work: individual project under supervision (Ch. 1) | 3 |
| PO9 | Communication | Report, model card, workshop paper draft, interactive demonstration and viva presentation | 2 |
| PO10 | Project management and finance | WBS, Gantt chart, risk register, bill of materials and cost–benefit analysis (Ch. 1, 5) | 2 |
| PO11 | Life-long learning | Self-study of 3GPP Release 18/19, conformal inference, imitation learning; future-work plan (Ch. 2, 6) | 3 |

TAB psomap | Mapping to the programme specific outcomes of B.Tech Electronics and Communication Engineering (Advanced Communication Technology), JIIT.
| PSO | Statement | Project tasks that address it | Level |
| PSO1 | To understand the recent technological developments in the area of communication and signal processing, as well as to develop solutions to associated engineering problems. | 5G-Advanced / 3GPP Release 18 AI/ML beam management studied and a beam-prediction solution developed and evaluated on real 60 GHz data (Ch. 1–5) | 3 |
| PSO2 | To demonstrate proficiency in the utilization of software and hardware tools for the development of innovative applications needed at a global and societal level. | PyTorch, ONNX Runtime, FastAPI, Docker, pytest and an interactive web demonstration used to build a deployable beam-prediction service (Ch. 3–4) | 3 |

## Annexure II: Outcome of the Project

TAB outcome | Outcomes.
| Type | Outcome | Status |
| Application / product | Beam-prediction service (FastAPI, INT8 ONNX, per-UE union hybrid, LCM sidecars, fallback ladder) in a Docker image; interactive demonstration with replay and live modes | Complete, tested (374 tests) |
| Research paper | "Learned mmWave beam prediction in a closed loop: geometry, exposure bias and coverage", workshop-paper draft | Draft complete; venue to be chosen |
| Benchmark | Pre-registered closed-loop benchmark over 13 DeepSense scenarios and 8 sites, with data cards and result files | Complete |
| Patent | None filed. The union of a geometric and a learned ranking is simple and close to prior art on adaptive beam sets, so no patent claim is made | Not applicable |

## Annexure III: Sustainability Statement

**Environment.** The project's direct contribution is a reduction in reference-signal airtime per user, from 0.57% (full 64-beam sweep every 100 ms) to 0.035% (union hybrid at K = 3). This means less transmit energy for beam reference signals and fewer UE measurements and reports. At 16 users per cell the sweep airtime falls from about 9.1% to about 0.57%. The project kept its own footprint small: a 164 k-parameter model, no new hardware, replay instead of field drives, at most three concurrent GPU jobs, and an upper bound of about 39 kWh of electricity for the most intensive week.

**Society.** Efficient mmWave beam management supports high-capacity connectivity for vehicles, public transport corridors and fixed wireless access, where fibre is slow or costly to deploy. The privacy footprint is minimal: the deployed model uses beam indices and base-station-relative positions only, and no raw data are redistributed.

**Longevity.** The work stays usable after the project:

- versioned code and data cards with file hashes;
- pinned dependencies and a container image;
- a model card and per-model life-cycle sidecars;
- tests that recompute the published numbers.

## Annexure IV: Team Roles

This was an individual project, so the roles of Students B and C do not apply. All technical work listed below was carried out by the student under the guidance of the supervisor.

TAB team | Contributions.
| Member | Contribution |
| Student A: Dakksh Gupta (23119041) | Problem definition and literature survey; data pipelines (DeepMIMO, DeepSense 6G, 13 scenarios); transformer, LSTM and multimodal models; camera cross-fitting, radar and LiDAR inputs; audit and pre-registrations; experiments E1–E13; statistics; closed-loop replay and NR measurement model; ONNX/INT8 export, service, LCM and Docker; tests and documentation; demonstration; paper draft and this report |
| Students B and C | Not applicable (individual project) |
| Supervisor: Prof. Vijay Khare | Guidance, review of progress and approval of the synopsis and report |
