**Post-submission work (8 December 2026). Not in the submitted report or paper; the submitted table and all reported numbers are unchanged.**

# A floor table derived from Mosca's inequality (fix 1a)

The submitted floor table was hand-picked; each cell is labelled `judgment` or `citation_with_judgment`. This note derives an alternative table from Mosca's inequality (report ref. [2]) with every input either taken from a cited source or labelled as our judgment. Nothing was simulated, trained or evaluated: the derived table has not been run in the environment (that is fix 1b).

## 1. The rule

Data is exposed if **x + y > z**:

- **x**: how long the data must stay secret (years), set per sensitivity class.
- **y**: migration time (years), the same for every class.
- **z**: time until a cryptographically relevant quantum computer (CRQC), set per threat posture. A higher posture plans against a nearer CRQC, so z(CALM) ≥ z(ELEVATED) ≥ z(HIGH).
- **H**: the longest secrecy lifetime for which a single post-quantum algorithm alone is trusted. Longer-lived data gets the hybrid tier, so QKD material still protects it if the post-quantum algorithm is later broken.

```
tier(c, p) = SERVE_HYBRID     if x_c >= H
           = SERVE_PQC        elif x_c + y > z_p     (strict >)
           = SERVE_CLASSICAL  otherwise
```

Because z only falls as posture rises, every class row is non-decreasing in posture (report Eq. 5.1), which Proposition 1 needs. The script rejects a z that increases with posture and any negative input, and runs the repository's `validate_floor_table` on the result.

## 2. Inputs

Reference year 2026. Full source titles, sections and URLs are in `configs/floor_tables/mosca_parameters.yaml`.

| Parameter | Value | Tag | Source / reason |
|---|---|---|---|
| x_S0 (public telemetry) | 0 | judgment | Report's class definition: no confidentiality value after use. |
| x_S1 (routine business) | 6 | source (proxy) | India CGST Act 2017 s. 36: records kept 72 months. A retention period used as a proxy for secrecy lifetime. |
| x_S2 (regulated, financial) | 8 | source (proxy) | India Companies Act 2013 s. 128(5): books of account kept at least eight financial years. Alternative not used: PML Rules 2005, 5 years after the relationship ends. |
| x_S3 (long-lived records) | 50 | source + judgment | MoHFW EHR Standards for India 2016, "Electronic Medical Records Preservation": preserve during the lifetime of the person. 50 years as "remaining lifetime" is our judgment. (Indian Medical Council Regulations 2002 reg. 1.3.1 require only 3 years for indoor-patient records; a retention minimum, not a secrecy lifetime.) |
| y (migration) | 9 | source + judgment | UK NCSC PQC migration timelines (March 2025): complete by 2035; NIST IR 8547 (final, 27 Oct 2026): quantum-vulnerable public-key algorithms deprecated after 2030, disallowed after 2035. y = 2035 − 2026. Putting y in a per-request decision is our conservative judgment. |
| z_CALM | 15 | source + judgment | GRI/evolutionQ Quantum Threat Timeline Report 2025 (26 experts): CRQC 51–70% within 15 years. CALM plans against the first horizon where both interpretations exceed 50%. |
| z_ELEVATED | 10 | source + judgment | Same report: 28–49% within 10 years. ELEVATED plans against the horizon where the optimistic interpretation is near even odds. |
| z_HIGH | 5 | source + judgment | GRI Quantum Threat Timeline Report 2024, executive summary: ~14% within 5 years (optimistic interpretation). HIGH plans against this tail risk. |
| H | 20 | judgment | No standard gives a number. Motivation: ANSSI (2023 follow-up) and BSI recommend hybridisation because confidence in standalone post-quantum algorithms is still building. With the x values above, any H in (8, 50] gives the same table. |

## 3. Derived table against the submitted table

Cells are CALM / ELEVATED / HIGH. C = `SERVE_CLASSICAL`, P = `SERVE_PQC`, H = `SERVE_HYBRID`.

| Class | Submitted | Derived (Mosca) | Differs? |
|---|---|---|---|
| S0 | C / C / P | C / C / P | no |
| S1 | C / P / P | C / P / P | no |
| S2 | P / P / H | P / P / **P** | **yes: (S2, HIGH) H → P** |
| S3 | H / H / H | H / H / H | no |

**11 of 12 cells match; 1 differs.**

- S0: x + y = 9 against z = 15 / 10 / 5 gives C, C, P.
- S1: x + y = 15 against z = 15 / 10 / 5 gives C (exactly on the boundary), P, P.
- S2: x + y = 17 exceeds every z, so P in all three postures. The rule has no reason to raise S2 to hybrid, because 8 < H = 20. The submitted table's (S2, HIGH) = H is an escalation under a confirmed HIGH signal that this rule does not produce. The rule's only route to HYBRID is x ≥ H, and S2's x is 8.
- S3: x = 50 ≥ H = 20, so H in all three postures, which matches the submitted S3 row.

The generated `mosca_table.yaml` carries a per-cell reasoning string built from these numbers and sources.

## 4. Boundary cells and sensitivity

**Boundary cells under the default inputs** (the strict `>` decides them): only **(S1, CALM)**, where x + y = 6 + 9 = 15 = z. Under strict `>` it is `SERVE_CLASSICAL`. With a non-strict rule it would be `SERVE_PQC`. No cell has x = H.

One input varied at a time (`python -m experiments.derive_mosca_floor_table --sensitivity`). Cells are S0 | S1 | S2 | S3, each CALM ELEVATED HIGH.

| Variation | Cells | Differ from submitted |
|---|---|---|
| submitted table | C C P \| C P P \| P P H \| H H H | – |
| default | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| y=0 | C C C \| C C P \| C C P \| H H H | 5 (S0/HIGH, S1/ELEVATED, S2/CALM, S2/ELEVATED, S2/HIGH) |
| y=5 | C C C \| C P P \| C P P \| H H H | 3 (S0/HIGH, S2/CALM, S2/HIGH) |
| y=9 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| y=12 | C P P \| P P P \| P P P \| H H H | 3 (S0/ELEVATED, S1/CALM, S2/HIGH) |
| H=10 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| H=20 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| H=40 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| H=60 | C C P \| C P P \| P P P \| P P P | 4 (S2/HIGH, S3/CALM, S3/ELEVATED, S3/HIGH) |
| x_S1=3 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| x_S1=6 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| x_S1=8 | C C P \| P P P \| P P P \| H H H | 2 (S1/CALM, S2/HIGH) |
| x_S2=5 | C C P \| C P P \| C P P \| H H H | 2 (S2/CALM, S2/HIGH) |
| x_S2=8 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| x_S2=10 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| x_S3=20 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| x_S3=50 | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| z=(15,10,5) default | C C P \| C P P \| P P P \| H H H | 1 (S2/HIGH) |
| z=(20,15,10) all +5 | C C C \| C C P \| C P P \| H H H | 4 (S0/HIGH, S1/ELEVATED, S2/CALM, S2/HIGH) |
| z=(12,7,2) all −3 | C P P \| P P P \| P P P \| H H H | 3 (S0/ELEVATED, S1/CALM, S2/HIGH) |

What each variation does:

- **y = 0:** drops the migration margin, so exposure needs x > z alone; S0/HIGH, S1/ELEVATED, S2/CALM and S2/ELEVATED fall from P to C, and S2/HIGH is P (5 differ).
- **y = 5:** a smaller margin; S0/HIGH and S2/CALM fall from P to C, and S2/HIGH is P (3 differ).
- **y = 9:** the default.
- **y = 12:** a larger margin; S0/ELEVATED and S1/CALM rise to PQC (3 differ).
- **H = 10, 20, 40:** no change, since H only needs to lie in (8, 50] for the table to be the same.
- **H = 60:** H exceeds x_S3 = 50, so S3 loses the hybrid tier and becomes PQC in all postures (4 differ).
- **x_S1 = 3 or 6:** no change from the default; **x_S1 = 8:** x + y = 17 > 15, so S1/CALM becomes PQC.
- **x_S2 = 5:** x + y = 14 ≤ 15, so S2/CALM falls to classical; **x_S2 = 8 or 10:** no change.
- **x_S3 = 20 or 50:** no change, since both are ≥ H = 20.
- **z all +5:** later CRQC estimates make exposure harder, so four cells fall (S0/HIGH, S1/ELEVATED, S2/CALM to classical, and S2/HIGH as before).
- **z all −3:** earlier CRQC estimates raise S0/ELEVATED and S1/CALM to PQC.

The one persistent difference is (S2, HIGH): across all variations that keep x_S2 < H it never becomes hybrid.

## 5. Limitations

- Retention periods (CGST, Companies Act) are proxies for secrecy lifetimes, not measurements of them. x_S3 = 50 years is our judgment on top of a "lifetime of the person" retention rule.
- The posture → z mapping and H are judgments. No standard gives either.
- z comes from an expert survey (GRI), not a measurement, and its numbers are probabilities over horizons that we turned into three thresholds.
- Whether y belongs in a per-request decision is debatable. y = 0 is in the sensitivity table: it changes 5 cells.
- The derived table is not evaluated in the simulator (that is fix 1b). Nothing here says it performs better or worse than the submitted table.
- The dashboards (`dashboard/explain.py`, `dashboard/render_migration_wave.py`) still read the built-in table.

## 6. Using it later

Add one top-level key to a config:

```yaml
floor_table_path: configs/floor_tables/mosca_table.yaml
```

Regenerate (after editing `configs/floor_tables/mosca_parameters.yaml`) with `python -m experiments.derive_mosca_floor_table --overwrite`. No existing config uses the key, so default behaviour is unchanged.

## 7. Addendum (8 December 2026, post-submission): decision on the (S2, HIGH) difference

**Post-submission note. Not in the submitted report or paper.**

The derived table and the submitted report table differ in exactly one cell, (S2, HIGH): `SERVE_PQC` here, `SERVE_HYBRID` in the report table (section 4 shows the difference persists in every one-at-a-time variation that keeps x_S2 < H).

**Decision (*judgement*, made by the project): keep the report table.** Under an active, detected threat the hybrid tier adds a key component (QKD) that does not depend on the post-quantum algorithm's security, so the stricter cell is a deliberate defence-in-depth choice. Mosca's inequality only covers the harvest-now-decrypt-later timeline (how long the data must stay secret against a future quantum computer); it does not cover an attack happening now.

Consequence: the derived table stays an alternative for comparison (`configs/floor_tables/mosca_table.yaml`, evaluated in `docs/post_submission_floor_table_comparison.md`) and is not adopted as the project's table. The (S1, CALM) boundary noted in section 4 is unchanged: both tables give `SERVE_CLASSICAL` there, and that depends on the strict `>`. No code or YAML value changed. The same decision is recorded in `configs/floor_tables/README.md`.
