# Floor tables

A floor table maps (sensitivity class S0–S3) × (threat posture CALM / ELEVATED / HIGH)
to the minimum key tier (`SERVE_CLASSICAL`, `SERVE_PQC` or `SERVE_HYBRID`). The built-in
default lives in `env/masking.py` (`_PLACEHOLDER_FLOOR_TABLE`, justified cell by cell in
`_FLOOR_TABLE_CALIBRATION`). Files in this folder let you supply a different table without
editing code.

## Files

- `report_table.yaml` — the table used in the submitted Phase-3 report and the UPCON 2026
  paper. It is **generated** from `env/masking.py` and `tests/test_floor_table_config.py`
  checks that it equals the Python dict (cells and per-cell basis).
- `mosca_parameters.yaml` / `mosca_table.yaml` — post-submission (2026-12-08) alternative
  table derived from Mosca's inequality (`x + y > z`; hybrid if `x >= H`). The parameters file
  holds every input (secrecy lifetime per class, migration time, CRQC horizon per posture, H)
  with a tag (`source`, `source_proxy`, `source_and_judgment`, `judgment`), source and reason;
  `mosca_table.yaml` is **generated** from it and is not used by any existing config. Regenerate
  with `python -m experiments.derive_mosca_floor_table --overwrite`; print the one-at-a-time
  sensitivity table with `--sensitivity`. Write-up: `docs/post_submission_mosca_floor_table.md`.

## Using a table

Add one optional top-level key to a config:

```yaml
floor_table_path: configs/floor_tables/<name>.yaml
```

Relative paths resolve against the repository root. If the key is absent (the case for every
existing config), the built-in table is used and behaviour is unchanged. The environment loads
and validates the file once at construction, and `run_scenario_under_attack` builds its
true-posture shadow table from the environment's active table, so V(π) is measured against
the same floor the agent faces.

## File format

`name`, `description`, `tiers`, `cells` (class → posture → tier name) and `basis`
(class → posture → `kind` + `reasoning`).

## Validation (a violation raises `ValueError`)

1. Exactly the 12 (class, posture) cells — none missing, none extra.
2. Every tier is `SERVE_CLASSICAL`, `SERVE_PQC` or `SERVE_HYBRID`.
3. Every class row is non-decreasing in posture (report Eq. 5.1 / paper Eq. 3, which
   Proposition 1 needs).
4. `basis` covers exactly the same 12 cells and each `kind` is `citation`, `judgment` or
   `citation_with_judgment`.

## Known differences from the Mosca-derived table

Between `report_table.yaml` (the submitted table) and `mosca_table.yaml` (derived from
Mosca's inequality, fix 1a) exactly one cell differs: **(S2, HIGH)**, which is
`SERVE_HYBRID` in the report table and `SERVE_PQC` in the Mosca-derived table.
Decision (*judgement*, project decision of 2026-12-08, post-submission): **keep the report
table's `SERVE_HYBRID`.** Under an active, detected threat the hybrid tier adds a key
component (QKD) whose security does not depend on the post-quantum algorithm, so the
stricter cell is a deliberate defence-in-depth choice. Mosca's inequality (x + y > z) only
models the harvest-now-decrypt-later timeline, i.e. how long the data must stay secret
against a future quantum computer; it says nothing about an attack that is happening now.
No YAML value or code changed because of this decision.

Boundary note: **(S1, CALM)** sits exactly on a Mosca boundary under the default inputs
(x + y = 6 + 9 = 15 = z). The strict `>` makes it `SERVE_CLASSICAL`; a non-strict rule
would make it `SERVE_PQC`. Both tables give `SERVE_CLASSICAL` there today, so the cells
agree, but the agreement depends on that tie-break.

## Dashboard wiring (T16, 2026-12-08)

`dashboard/explain.py` (and so the Explain Decision panel, the upload demo and the posture-validation
driver that call `explain_decision_from_env`) and `dashboard/render_migration_wave*.py` /
`render_national_backbone*.py` now take the floor table and the posture from the environment
(`env.floor_table`, `env.last_posture`), so a run with `floor_table_path` or `posture_rule` set shows the
floor and posture it actually used. With neither key set the output is unchanged. Panels already saved in
`dashboard/samples/` were not re-rendered.

## Limitation

Still reading instantaneous posture or the built-in table: `dashboard/render_posture_validation_demo.py`
buckets decisions by the instantaneous posture (a published validation, left as is);
`attribute_floor_change` still decides "posture confound" by comparing instantaneous postures; the
`final_text` sentence of a trace still says "at <class> + <instantaneous posture>". Where a floor is shown
next to a posture and the ratchet made the floor higher than that posture implies, the panels now add a
separate "floor set at <ratcheted posture>" label.
