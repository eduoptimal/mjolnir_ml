# Refactor: functional submodule hierarchy for `mjolnir_ml`

Status: **plan for review — do not implement until the open questions are settled.**

## 1. Goal

Make the package importable through **functional entry points**, not through one
flat root namespace.

```python
# target
from mjolnir_ml.datasets import pa_cases
from mjolnir_ml.admittance import admit
from mjolnir_ml.core import DecisionModel, dsl, rule

# anti-goal (today)
from mjolnir_ml import (DecisionModel, dsl, rule, admit, pa_cases, ..., 40 more)
from mjolnir_ml import *
```

Non-goals:

- Do **not** rename public functions or classes. Symbols keep their names; only
  their import path changes.
- Do **not** change behaviour, tests, or notebook outputs beyond imports.
- Do **not** flatten ambiguous names into a package façade.

## 2. Current state (measured)

| fact | value |
|---|---|
| root `__all__` symbols | 181 |
| subpackages with real façades | `admittance`, `auditor` only |
| subpackages with empty `__init__.py` | `core`, `calibration`, `release`, `warrant`, `operations` |
| examples importing root symbols | 9 (`quickstart.py` + 8 notebooks) |
| tests importing root symbols | 35 files |
| README root-symbol imports | 3 |
| latent bug | `DiscoveryContainment` is in root `__all__` but defined nowhere |
| name collision | `Containment` in both `operations.live` and `operations.discovery`; `SCHEMA` in both |
| name collision | `VERDICTS` in `core.verdict` and `admittance.calculus`; root silently picks admittance |
| dataset location | `admittance.datasets` and `admittance.prior_auth` (domain data under the calculus) |

Spelling note: the package is **`admittance`** (a-d-m-i-t-t-a-n-c-e), as it is
today. The proposed imports use `admittance`, not `addmittance`.

## 3. Target hierarchy

```
mjolnir_ml/
  __init__.py            # __version__ only; no public symbols
  core/                  # frozen engine, policy, DSL, wire, digest
    __init__.py          # re-exports the core public API
    verdict.py
    wire.py
    dsl.py
    model.py
    policy.py
    digest.py
  calibration/           # trust and risk calibration
    __init__.py
    calibration.py
    risk.py
    regime.py
  release/               # release decision layer
    __init__.py
    costs.py
    abstention.py
    feasibility.py
    hazards.py
    readiness.py
    pair.py
    report.py
  warrant/               # certificates, signing, ledger
    __init__.py
    certificate.py
    signing.py
    issue.py
    ledger.py
    dev_replay.py
  auditor/               # independent replay (already has a façade)
    __init__.py
    bundle.py
    canonical.py
    crypto.py
    policy_ir.py
    report.py
    verify.py
  operations/            # operational loops
    __init__.py          # re-exports unambiguous names; submodules stay precise
    live.py
    discovery.py
    causal.py
  admittance/            # the admission calculus
    __init__.py
    calculus.py
    price.py
    compose.py
    clock.py
    diagnosis.py
    render.py
  datasets/              # NEW: application datasets
    __init__.py          # domain-agnostic façade
    ad_claims.py         # moved from admittance/datasets.py
    prior_auth.py        # moved from admittance/prior_auth.py
    _shared.py           # optional: shared long-form loader validation
```

Dependency direction (must stay acyclic):

```
datasets ──> admittance.calculus
admittance ──> (stdlib only)
core ──> (nothing)
calibration ──> core
release ──> core, calibration
warrant ──> core
auditor ──> core
operations.live ──> core, warrant?
operations.discovery ──> core
operations.causal ──> operations.discovery
```

`admittance` must **not** import `datasets`. Today `admittance/__init__.py`
imports the dataset modules; the refactor removes that edge.

## 4. Naming rules (proposed, for review)

1. **Packages are concepts, modules are concerns.** `core`, `calibration`,
   `release`, `warrant`, `auditor`, `operations`, `admittance`, `datasets`
   (plural = a collection of datasets).
2. **Modules are singular nouns:** `calculus`, `price`, `clock`, `compose`,
   `diagnosis`, `render`, `live`, `discovery`, `causal`.
3. **Functions are verbs:** `admit`, `acquire`, `expire`, `compose`,
   `visualize`, `fit_kappa`, `verify_bundle`. Established nouns stay
   (`digest`, `report`, `readiness`, `feasibility`).
4. **Classes are PascalCase nouns:** `State`, `DecisionModel`, `Kappa`,
   `PriorAuthCase`.
5. **Constants are UPPER_SNAKE, domain-prefixed when they cross domains:**
   `AD_SCHEMA`, `PA_SCHEMA`, `CERT_SCHEMA`, `AUDIT_SCHEMA`, `BUNDLE_SCHEMA`.
6. **Dataset functions keep their domain prefix** (`ad_*`, `pa_*`) because
   several domains share the `datasets` façade. Recommended additions for
   symmetry, with old names kept as aliases:
   - `ad_cases_from_rows = cases_from_rows`
   - `AdCase = Case` (in `datasets.ad_claims`; the façade exports `AdCase`,
     not a bare `Case`)
7. **No module may import a sibling through the root** (`from mjolnir_ml import
   X`). Use `from mjolnir_ml.<package> import X`.
8. **Every package has an `__all__`**, alphabetical; `__init__.py` is
   re-export-only, never business logic.
9. **A name with two owners is never flattened.** The submodule is the precise
   entry point; the façade exports the unambiguous name only.
10. **Heavy optional imports stay lazy** (`matplotlib`, `sklearn`); the core
    stays as dependency-light as it is today.

## 5. Target public API per package

These are the proposed `__all__` contents. Names are unchanged from today,
except the few explicitly marked *(new alias)*.

### `mjolnir_ml.core`

```
ABSTAIN, ASK, BindError, DecisionModel, DecisionPolicyBase, DENY, Disposition,
DslError, MODEL_FACTS, Policy, RANK, RELEASE, ROUTE, ESCALATE, Rule, Statement,
Verdict, VERDICTS, WIRE, dsl, evaluate, project, rule, strictest
```

Note: `core.DENY` / `core.ABSTAIN` are the **wire** values (`"deny"`,
`"abstain"`). The engine's verdict names stay in `core.verdict`
(`ROUTE`, `ESCALATE`, `DENY`, `ABSTAIN`, `VERDICTS`). This is the one place
where the façade and the submodule intentionally differ; document it in the
module docstring.

### `mjolnir_ml.calibration`

```
AdaptiveKappa, CalibrationError, Kappa, MultivariateRegimeFloor,
REGRESSOR_METHODS, RegimeError, RiskError, RiskIndex, adverse_event,
crc_threshold, crc_thresholds, fit_kappa, fit_risk_index
```

### `mjolnir_ml.release`

```
ABSTENTION_SCHEMA, AbstentionCertificate, AbstentionError, Costs, FeasibilityError,
FeasibilityReport, Gate, Hazard, HazardLedger, Pair, ReadinessError,
ReadinessReport, ReadinessThresholds, ReleaseDecision, RiskControlledReleaseGate,
RuleCheck, audit, audit_model, cost_policy, degenerate_controls, feasibility,
feasibility_from_dispositions, measure_completeness, omega_pair, readiness,
report, report_data, wilson
```

### `mjolnir_ml.warrant`

```
CERT_SCHEMA, CertificateError, WarrantLedger, certify, issue_bundle, key_id,
private_from_bytes, public_bytes, public_key_b64, replay_local, sign, verify,
verify_certificate
```

### `mjolnir_ml.auditor` (unchanged)

```
AUDIT_SCHEMA, BUNDLE_SCHEMA, REPLAY_SPEC, AuditReport, load_bundle, load_trust,
verify_bundle
```

### `mjolnir_ml.operations`

```
# causal
CausalClaim, CausalError, CausalOracle, CausalSession, Estimate, Series,
Strategy, Table, do, event_study, series_from_journal

# live
Approval, ApprovalAuthority, ChangeGate, ChangeSet, Containment,
Detection, DetectorSpec, Evaluation, Journal, LiveSession, Promotion,
Retraction, default_detectors

# discovery (Containment is aliased)
Admission, CENSUS_VERDICTS, CERTIFIED, Census, Candidate, DECLARED, DECLINED,
DiscoveryContainment, DiscoveryDetection, DiscoveryDetector, DiscoveryError,
DiscoveryEvaluation, DiscoveryGate, DiscoverySession, KnowledgeLedger,
KnowledgeRecord, REFUTED, certify_admission, default_discovery_detectors,
verify_admission_certificate
```

Collision rules here:
- `operations.Containment` = `operations.live.Containment`.
- `operations.DiscoveryContainment` = `operations.discovery.Containment`
  *(new alias; fixes the currently broken root name)*.
- `SCHEMA` stays only in the submodules, never on the façade.

### `mjolnir_ml.admittance`

```
ABS, DEN, REL, REV, Ruling, State, acquire, admit, admit_all, coarsen,
component_from_state, Component, compose, coupled_budgets, creation_source,
discrimination_edges, drift_risk, ExpiryClock, expiry_horizon, expire, explain,
extend, expired_cells, forbidden_margin, GraphView, graph_view, GrowthDecision,
heals, hitting_sets, interface_void, is_complete_multipartite, is_refuted,
majority_k, mu_inexpressible, one_sided_lower, OptionValue, option_value,
permitted_set, permitted_value, permission_is_independence, Price,
PricedBoundary, priced_set, realized_values, repeat_for_tau, restrict,
retention_refutes, separators, to_ascii, to_dot, to_figure, to_image,
to_mermaid, to_png_bytes, to_wire, total_permission, version_space, visualize,
Budget, diagnose_refutation
```

`VERDICTS` is **not** on this façade (it collides with `core.VERDICTS`); use
`admittance.calculus.VERDICTS` if needed.

### `mjolnir_ml.datasets` (new)

```
AD_SCHEMA, AD_VALUES, AdCase, FAIL, MET, NOT_MET, PASS, PA_SCHEMA, PA_VALUES,
PriorAuthCase, ad_calibration, ad_case, ad_cases, ad_cases_from_rows, ad_rows,
ad_state, cases_from_rows, pa_calibration, pa_case, pa_cases, pa_cases_from_rows,
pa_rows, pa_state
```

Submodules: `datasets.ad_claims`, `datasets.prior_auth`.
`Case` stays in `datasets.ad_claims`; the façade exposes `AdCase = Case`.

### Root `mjolnir_ml`

```python
__version__ = "0.2.0"
__all__ = ["__version__"]
```

No symbols. Subpackages import explicitly.

## 6. File moves and shims

- `git mv mjolnir_ml/admittance/datasets.py mjolnir_ml/datasets/ad_claims.py`
- `git mv mjolnir_ml/admittance/prior_auth.py mjolnir_ml/datasets/prior_auth.py`
- Add `mjolnir_ml/datasets/__init__.py` (façade) and optional `_shared.py`.
- Leave **deprecated shims** for one minor release:
  - `mjolnir_ml/admittance/datasets.py` → re-export from `..datasets.ad_claims`,
    with `DeprecationWarning`.
  - `mjolnir_ml/admittance/prior_auth.py` → re-export from `..datasets.prior_auth`,
    with `DeprecationWarning`.
- Update `admittance/__init__.py` to drop all dataset names.
- Update internal imports to subpackage paths.

## 7. Backward compatibility and deprecation

Recommended: one minor release with a warning, then a hard cut.

- **Phase A (0.2.0):** root `__init__.py` keeps `__version__` and a *lazy,
  deprecated* symbol map. `from mjolnir_ml import pa_cases` still works but
  raises `DeprecationWarning` naming `mjolnir_ml.datasets`.
- Root `__all__ = ["__version__"]`, so `from mjolnir_ml import *` no longer
  imports symbols.
- **Phase B (0.3.0):** remove the deprecated map and the `admittance` dataset
  shims. Root imports of symbols now fail.

Old → new examples:

```python
# old
from mjolnir_ml import pa_cases, admit, DecisionModel
# new
from mjolnir_ml.datasets import pa_cases
from mjolnir_ml.admittance import admit
from mjolnir_ml.core import DecisionModel
```

## 8. Phased work plan

### Phase 0 — review and freeze the naming plan
- [ ] Resolve the open questions in §10 (especially `ad_claims` vs `ads`,
      `datasets` location, the deprecation window, and `VERDICTS`).
- [ ] Approve the target `__all__` lists in §5.

### Phase 1 — subpackage façades (non-breaking)
- [ ] Write `core/__init__.py`, `calibration/__init__.py`,
      `release/__init__.py`, `warrant/__init__.py`,
      `operations/__init__.py` re-exports.
- [ ] Add the `DiscoveryContainment` alias in `operations/discovery.py`.
- [ ] Keep the root `__init__.py` unchanged for now.
- [ ] Run `pytest tests` (expect green; no behaviour change).

### Phase 2 — datasets package
- [ ] `git mv` the two dataset modules; add `datasets/__init__.py`.
- [ ] Add `AdCase` and `ad_cases_from_rows` aliases.
- [ ] Add the deprecated shims under `admittance/`.
- [ ] Remove dataset names from `admittance/__init__.py`; keep the shims.
- [ ] Run `pytest tests`; re-execute the two admittance notebooks.

### Phase 3 — root deprecation
- [ ] Replace root `__init__.py` with `__version__` + a lazy deprecated map
      generated from the old `__all__`.
- [ ] Add `tests/test_import_boundary.py` (see §9).
- [ ] Run a subprocess check: `python -c "import mjolnir_ml; print([n for n in dir(mjolnir_ml) if not n.startswith('_')])"`
      must print only `['__version__']` in a fresh interpreter.

### Phase 4 — migrate consumers
- [ ] 9 example files (see §10 matrix).
- [ ] 35 test files.
- [ ] `README.md` (3 import blocks).
- [ ] Re-execute every notebook; confirm 0 errors and unchanged outputs.
- [ ] Keep a short `MIGRATION.md` with the old → new map.

### Phase 5 — remove the deprecated layer (next minor)
- [ ] Delete the root symbol map and the `admittance` dataset shims.
- [ ] Make root `__all__ = ["__version__"]` the final state.
- [ ] Delete any tests that asserted the deprecated imports.

## 9. Enforcement tests

Add `tests/test_import_boundary.py`:

- [ ] `test_root_exposes_only_version` — fresh subprocess; no public names.
- [ ] `test_deprecated_root_import_warns` — during Phase 3 only.
- [ ] `test_every_package_all_resolves` — for each package, every `__all__`
      name is importable.
- [ ] `test_no_root_symbol_imports_inside_package` — parse the AST of every
      module; reject `from mjolnir_ml import <symbol>` (allow subpackages).
- [ ] `test_datasets_do_not_import_admittance_facade` — the only allowed edge
      is `datasets -> admittance.calculus`.
- [ ] `test_public_api_snapshot` — compare each package `__all__` to a
      checked-in snapshot, so accidental exports fail CI.

Optional: a small `scripts/migrate_imports.py` that rewrites the known mappings
in notebooks/tests, then a human review.

## 10. Import migration matrix

| file | from root | target package(s) |
|---|---|---|
| `examples/quickstart.py` | `DecisionModel`, `dsl`, `rule`, `RELEASE`, `DENY` | `core` |
| `examples/admittance_calculus.ipynb` | admittance + `ad_*` | `admittance`, `datasets` |
| `examples/prior_authorization.ipynb` | admittance + `pa_*` | `admittance`, `datasets` |
| `examples/causal_analysis.ipynb` | `Causal*`, `Strategy`, `do`, `Journal`, `ApprovalAuthority` | `operations.causal`, `operations.live` |
| `examples/discovery_example.ipynb` | `Discovery*`, `Kappa`, `DecisionModel` | `operations.discovery`, `calibration`, `core` |
| `examples/flywheel_live.ipynb` | `LiveSession`, `Journal`, `ChangeSet`, `WarrantLedger` | `operations.live`, `warrant` |
| `examples/hallucination_detection.ipynb` | release/abstention names | `release` |
| `examples/random_forest_classifier.ipynb` | `DecisionModel`, `Kappa`, `Costs` | `core`, `calibration`, `release` |
| `examples/random_forest_regressor.ipynb` | same | `core`, `calibration`, `release` |
| `README.md` | 3 blocks | `core`, `warrant` |
| `tests/*` (35 files) | mixed | mechanical per-symbol map |

## 11. Collision and ownership decisions

| name | owners | decision |
|---|---|---|
| `Containment` | `live`, `discovery` | façade `operations.Containment` = live; `operations.DiscoveryContainment` = discovery alias |
| `SCHEMA` | `live`, `discovery` | submodules only; never on `operations` |
| `VERDICTS` | `core.verdict`, `admittance.calculus` | `core.VERDICTS` on the core façade; admittance's stays in `admittance.calculus` |
| `DENY` / `ABSTAIN` | engine vs wire | `core` façade = wire values; engine names in `core.verdict` |
| `Case` | `datasets.ad_claims`, `datasets.prior_auth` | `datasets.ad_claims.Case`; façade exports `AdCase`; PA class is `PriorAuthCase` |
| `cases_from_rows` | ad only | keep; add `ad_cases_from_rows` alias |
| `report` | `release.report` module + function | `release.__init__` exports the function; module remains importable |
| `digest` | `core.digest`, `auditor.canonical` | separate packages; no façade collision |
| `verify` / `key_id` | `warrant.signing`, `auditor.crypto` | separate packages |
| `DiscoveryContainment` | root only (bug) | define as alias in `operations.discovery` |

## 12. Acceptance criteria

- [ ] `from mjolnir_ml.datasets import pa_cases` works.
- [ ] `from mjolnir_ml.admittance import admit` works.
- [ ] `from mjolnir_ml.core import DecisionModel, dsl, rule` works.
- [ ] In a fresh interpreter, `dir(mjolnir_ml)` has no public symbols beyond
      `__version__` (after Phase 5).
- [ ] `from mjolnir_ml import *` imports no domain symbols.
- [ ] No file under `mjolnir_ml/` imports a symbol from the root package.
- [ ] `datasets` never imports the `admittance` façade.
- [ ] All existing tests pass; coverage does not regress.
- [ ] All notebooks execute with 0 errors.
- [ ] `__all__` snapshot test is green.

## 13. Open questions for review

1. **`datasets` location.** Top-level `mjolnir_ml.datasets` (recommended, matches
   your example) or keep it under `admittance`? → recommend top-level.
2. **Domain module name.** `datasets.ad_claims` (recommended, explicit) or
   `datasets.ads` (shorter)? Facade names stay `ad_*` either way.
3. **`operations` namespace.** Keep `operations.live/discovery/causal`
   (recommended, minimal churn) or promote `live`, `discovery`, `causal` to
   top-level packages?
4. **Deprecation window.** One minor release with root warnings (recommended)
   or a hard cut in the next release?
5. **`AdCase` / `ad_cases_from_rows` aliases.** Add them for symmetry with
   `PriorAuthCase` / `pa_cases_from_rows` (recommended), or keep `Case` and
   `cases_from_rows` only?
6. **`VERDICTS` collision.** Omit admittance's from the façade (recommended) or
   rename it to `RULINGS`?
7. **`DENY` / `ABSTAIN`.** Core façade uses the wire values (recommended) and
   keeps engine names in `core.verdict`; accept that split?
8. **`render` placement.** Keep `admittance.render` until a second visual domain
   exists (recommended), or introduce a top-level `viz` package now?
9. **Shared loader.** Factor the duplicated long-form validation into
   `datasets/_shared.py` as part of this refactor (recommended, but optional)?
