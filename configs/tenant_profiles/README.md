# Tenant profiles and floor-derived `hybrid_mandatory`

**Post-submission (8 Dec 2026). Not part of the submitted report or paper.** Both keys are
optional. With neither set, every scenario behaves exactly as before (checked: identical
decisions, floors, masks, actions and rewards on S1/S2/S3/S4/S6 against the pre-change commit).

## Known description error (recorded, not edited in the report or paper)

The report (Table 2.1, section 5.2.7, Table 5.1, abstract "ten tenants") and the paper v3 describe a
ten-tenant NetworkX graph generating requests in all scenarios. In the code that produced the
reported numbers, S1, S2, S3 (and S5, which runs on S2) use `random_request_generator`
(`env/request_generator.py`), which draws each request's tenant from four names (`hospital`,
`fintech`, `logging`, `iot-telemetry`) and its `sensitivity_class` uniformly from S0-S3,
**independently of the tenant**. The ten-tenant graph (`build_tenant_graph` / `RequestGenerator`,
class fixed per tenant) is used only in S4, S6 and the Living System dashboard panel. The reported
numbers are correct for the code that produced them; the description is not.

## `tenant_profiles_path` (fix 2a)

```yaml
tenant_profiles_path: configs/tenant_profiles/india_sectors.yaml   # relative to the repo root
```

S1, S2, S3 (and S5) then draw requests from the named tenants in the file, with the existing
graph-based `RequestGenerator`: a tenant's class is fixed, and tenants are sampled by
`traffic_weight`. S4 and S6 raise `ValueError` (they already build their own graph). The file is
validated on load: ids exactly `tenant_0..tenant_{n-1}` and unique, class in S0-S3, weight > 0,
services from the existing vocabulary (`auth, billing, ingest, export, notify`), non-empty.

`india_sectors.yaml`: ten tenants, healthcare S3 (2), banking/fintech/insurance S2 (3), retail/
logistics/software S1 (3), IoT telemetry and logging S0 (2). Each tenant carries a `basis`
(`source` or `judgment`) with its reason.

- The **class mix** (S3 20 %, S2 30 %, S1 30 %, S0 20 %; the random stream is 25 % each) is a
  **judgment**. So is the **equal traffic weight** of 1.0. The mix sweep is planned as fix 2c.
- The sources are retention rules used as a proxy for confidentiality lifetime; they do not say
  which key tier a rule requires.
- `pqc_capable` is set `true` for all tenants. It is **reserved, not used by the environment: every
  tenant is treated as PQC-capable.** The loader accepts `true` and rejects `false` with a
  `ValueError` ("pqc_capable: false is not supported yet"), so the field cannot silently mislead.

## `hybrid_mandatory_mode` (fix 2b)

```yaml
hybrid_mandatory_mode: from_floor     # default: random
```

- `random` (default): the per-request coin flip (probability 0.2, independent of class and floor)
  is kept. The pre-screen in `env/environment.py` defers a flagged request whenever the pool cannot
  cover a hybrid draw, even if its own floor is classical or PQC.
- `from_floor`: the pre-screen is skipped. A request is deferred only by the existing empty-mask
  rule (its floor is SERVE_HYBRID, the pool cannot cover a draw, and there is no reusable key).
  Once the floor is computed, the request's `hybrid_mandatory` is set to
  `floor == SERVE_HYBRID`, so the harness's discretionary-hybrid counter uses the same definition.
  The harness is unchanged.

Results: `docs/post_submission_tenant_profiles.md`.
