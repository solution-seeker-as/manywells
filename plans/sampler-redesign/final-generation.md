# Sampler redesign — the final full generation (2026-12-14)

*The third full generation of the v2 datasets took the final names (D-166): `manywells-sol-2` and `manywells-nsol-2`, 10,000 wells of 200 samples each, generated on 2026-12-10 and 11 from `7314b5d` and approved by Bjarne on 2026-12-14. This file holds what was measured on them for their datasheets (D-149): the run, the checks at generation, the re-solve, the drops at the limits against D-162's thresholds, `nsol-2`'s dead dates, the redraws and the model's ranges. Every measurement is `plans/evidence/beta1_checks.py`'s (`checks`, `report`, `resolve` and `validity`), run with the generator's interpreter on the datasets as written, their logs and the run's attempt log; for this run the script added the large-pipe factor's range to `validity` and counts the lifts that a dead date started apart from those the filter started. Every number here is ManyWells' own, from synthetic wells. The layout follows `beta1-analysis.md`, sections 1 to 7.*

## Summary

- **The datasets are sound.** Both pass every check at generation, and 10,000 rows, 5000 of each dataset, solve again from their rows to the bit. 400 of them agree with the CasADi backend within the verifier's `tol_x`, 6 after a start from the core's root, where CasADi's own search missed it.
- **D-162's thresholds hold, with room.** The limits drop 0.31% (`sol-2`) and 0.72% (`nsol-2`) of the wells past the filters, at most 2%. No tenth of a drawn input loses more than 2.4% and 7.3% of its wells, and no group of 100 drawn wells or more more than 2.8% and 5.7%, at most 10%. No drawn input's distribution moves by more than a KS distance of 0.010 between the wells past the filters and the kept ones.
- **Against the second beta**, whose shares were 0.41% and 0.70%, 3.3% and 7.3%, and 4.7% and 6.7%: the same or lower, and no well crashed (D-164 fixed the beta's three crashes).
- **The filters drop more than the limits by far**: 38% of `sol-2`'s drawn wells and 26% of `nsol-2`'s, most of them below the start hurdle (SMP-102), which falls on subsea wells, whose quota fills last.
- **`sol-2` extended its tables.** Its last subsea wells needed draw indices past the 21,300 that the copied tables covered; the run built 140 more table wells with NeqSim in 2.5 minutes and carried on (SMP-116). Every old table file and entry is unchanged.
- **Dead dates** (`nsol-2`) started the lift of 2.6% of the kept wells and cut the life of 1.5%; 18 drawn wells were dropped after five.

## 1. The run

| | `sol-2` | `nsol-2` |
|---|---|---|
| Started; finished | 2026-12-10 15:40; 2026-12-11 12:44 | 2026-12-10 15:40; 2026-12-11 16:45 |
| Processes | 10 | 10, then 20 from 12:44 |
| CPU hours; per drawn well | 191; 42 s | 268; 71 s |
| Restarts, errors | none | none |
| Code; environment | `7314b5d`, clean; Python 3.14.6, numpy 2.5.3, scipy 1.18.1, Linux x86_64 | the same |
| Tables | the second beta's, built 2026-11-15 from the same draws, and 140 table wells built in the run (126 tables, 14 failed) | the second beta's |
| Seed | 2026 | 2027 |
| Wells drawn; kept | 16,238; 10,000 (61.6%) | 13,565; 10,000 (73.7%) |
| Rows: `samples`, `geometry`, `pvt` | 2,000,000; 361,744; 5,749,188 | 2,000,000; 359,121; 11,628,032 |
| Rows of the logs: `drawn_wells`, `redraws` | 16,238; 317,354 | 13,565; 512,044 |
| Size (MB): `wells`, `samples`, `geometry`, `pvt` | 6.4, 355.2, 6.4, 243.2 | 7.7, 398.3, 6.4, 489.8 |
| Size (MB): `drawn_wells`, `redraws` | 10.6, 16.4 | 12.3, 23.9 |

The two datasets ran side by side on one workstation of 24 cores, and `nsol-2` took all 20 processes once `sol-2` had finished.

## 2. The checks at generation

| Check | `sol-2` | `nsol-2` |
|---|---|---|
| 10,000 wells, `ID` dense from 0; 200 samples each, slots 0 to 199 once each | yes | yes |
| Every well's survey; every table well's table | yes; 2973 tables | yes; 2979 tables |
| SMP-28's row check: no negative rate, fractions in [0, 1], every feature finite | 0 rows fail | 0 rows fail |
| v1's relations between the rates, and $F_\text{GAS} + F_\text{OIL} + F_\text{WAT} = 1$, largest relative difference | $5.0\cdot10^{-16}$ | $5.0\cdot10^{-16}$ |
| `configurations.check(wp, 'v2.0.0')`, through `sample_case`, at each well's first sample (and `nsol-2`'s first lifted one) | 10,000 built, 0 refused | 15,586 built, 0 refused |
| The split: train; test | 8038; 1962 | 8031; 1969 |
| Every stratum with $\lfloor n/5\rfloor$ test wells (96 strata); test share in strata of 50 wells or more | yes; 18.75% to 20% | yes; 19.1% to 20% |
| No local path in the published files: every text column decoded, and `metadata.json` (D-167) | none | none |

## 3. The re-solve check

`resolve` draws 5000 rows of each dataset with a generator seeded by the dataset's seed, reads each row's well, survey and table back from the published files, and solves it again with `sample_case` and the Rust core, as a user would (D-92).

| | `sol-2` | `nsol-2` |
|---|---|---|
| Rows re-solved by the Rust core | 5000 | 5000 |
| Operating point found; every feature the same to the bit | 5000; 5000 | 5000; 5000 |
| Solve (s): median, P95, largest | 0.17, 0.51, 3.5 | 0.18, 0.50, 2.6 |
| Rows solved with the CasADi backend too | 200 | 200 |
| — its own search reaches the core's operating point | 197 | 197 |
| — from the core's root, where its own search found no operating point | 2 | 2 |
| — from the core's root, where its own search took another stable root | 1 | 1 |
| Within `tol_x`, with the same choked state and regimes | 200 | 200 |
| Largest deviation, each over its `tol_x` scale: pressure, temperature, mass rate | $2.1\cdot10^{-8}$, $2.8\cdot10^{-8}$, $1.0\cdot10^{-7}$ | $4.8\cdot10^{-8}$, $2.7\cdot10^{-8}$, $1.7\cdot10^{-7}$ |
| CasADi's solve (s): median, P95, largest | 5.2, 68, 249 | 4.5, 39, 258 |

The rows where CasADi's own search took another root are `sol-2`'s well 4573 at slot 107, a table gas condensate, and `nsol-2`'s well 5423 at slot 74, a wet gas, both annular at both ends. CasADi's search took a stable root at a bottomhole pressure of 180 and 176 bar, where the core's operating point, the lowest stable root (SOL-6), lies at 89 and 124 bar; from the core's root CasADi converges to it within `tol_x`. Its search's misses are known (`backlog.md`, 2.9); the core's operating point is the model's.

## 4. The drops at the limits (D-145, D-162)

The filters drop wells that would not be produced (SMP-101 to SMP-103: `not_producible`, `short_life`); the limits drop wells the generation could not finish (SMP-106). "Past the filters" counts the drawn wells less those the filters dropped.

| Outcome | `sol-2` | `nsol-2` |
|---|---|---|
| Accepted | 10,000 | 10,000 |
| `not_producible`; `short_life` | 6207; – | 3428; 64 |
| — below the start hurdle; no operating point at the best rate; no fluid of its class; below the floor | 3816; 1978; 264; 149 | 3061; 121; 169; 77 |
| `redraw_limit` | 15 | 19 |
| `table_failed` | 12 | 26 |
| `solver_failure_limit` | 2 | 10 |
| `slot_limit` | 1 | – |
| `best_rate_solver_failure` | 1 | 0 |
| `dead_date` | – | 18 |
| `crash` | 0 | 0 |
| At the limits, of the drawn wells; of those past the filters | 0.19%; 0.31% | 0.54%; 0.72% |

**By group.** The share dropped at the limits of the wells past the filters, with the group's drawn wells:

| Group | `sol-2` | `nsol-2` |
|---|---|---|
| Black oil | 0.27% (7867) | 0.71% (6796) |
| Volatile oil | 0.52% (2117) | 1.79% (1701), 21 of the 25 a failed table |
| Gas condensate | 0.55% (2819) | 0.50% (2304) |
| Wet gas | 0% (2998) | 0.13% (2432) |
| Dry gas | 0% (437) | 0% (332) |
| Platform | 0.34% (7053) | 0.74% (6078) |
| Subsea | 0.21% (7001) | 0.57% (5777) |
| Onshore | 0.42% (2184) | 1.03% (1710) |
| Core | 0.23% (13,043) | 0.62% (11,218) |
| Tail | 0.73% (3195) | 1.32% (2347) |
| Natural | 0.12% (10,138) | 0.16% (4485) |
| Lift from the start | 0.67% (2843) | 1.36% (2185) |
| Lift at a drawn time | 0.59% (1633) | 0.27% (2782) |
| Lift by the static check | 0.84% (1130) | 5.75% (473) |
| Lift at the end of natural flow | – | 1.05% (1529) |
| Lift where the well cannot flow naturally (`no_natural_flow`) | 0.29% (494) | 2.76% (402) |

**Thresholds** (SMP-106, D-162), of the wells past the filters:

| Threshold | `sol-2` | `nsol-2` | The second beta | Bound |
|---|---|---|---|---|
| Dropped at the limits | 0.31% | 0.72% | 0.41%; 0.70% | 2% |
| The largest share in a tenth of a drawn input | 2.4% (`M_c7p`, its ninth tenth) | 7.3% (`n_gors`, the lowest tenth) | 3.3%; 7.3% | 10% |
| The largest share in a group of 100 drawn wells or more | 2.8% (gas condensates lifted from the start, 226) | 5.7% (lift by the static check, 473) | 4.7%; 6.7% | 10% |

**The shift.** Between the wells past the filters and the kept wells, the largest KS distance of an input is 0.003 (`sol-2`) and 0.010 (`nsol-2`), and no label's share moves by more than 0.13 and 0.30 percentage points: the limits select no input. The filters select by design: between the drawn and the kept wells, the design rate's KS distance is 0.16 and 0.14, and the subsea wells' share falls by 10 and 9 points.

## 5. Dead dates (`nsol-2`, D-142)

| | Wells |
|---|---|
| Dead dates handled (in all drawn wells): lift starts; life ends | 284; 311 |
| Drawn wells with a dead date | 411 (3.03%) |
| Kept wells with a dead date: one, two, three, four, five | 389 (3.89%): 325, 34, 15, 12, 3 |
| Kept wells whose lift a dead date started (`no_natural_flow`, with a dead date) | 262 (2.62%) |
| Kept wells lifted from the start by the filter (`no_natural_flow`, without one) | 91 |
| Kept wells whose life a dead date cut ($T_\text{end} < T_\text{scan}$) | 146 (1.46%) |
| The share of the scan's life cut: median, P95, largest | 13%, 59%, 79% |
| Dropped as `dead_date` after five | 18 |

The kept lives end at 1.2, 3.9, 7.2, 14.0 and 25.5 years (P5, P25, P50, P75, P95), of drawn lives of 3 to 30 years.

## 6. The redraws and the samples' conditioning

| | `sol-2` | `nsol-2` |
|---|---|---|
| Redraws of the kept wells | 265,912 | 425,146 |
| Per sample; share of the attempts redrawn | 0.133; 11.7% | 0.213; 17.5% |
| By outcome and reason | 265,878 without an operating point (no root), 34 solver failures | 425,068 without an operating point (no root), 78 solver failures |
| Kept wells with no redraw | 66% | 49% |
| Redraws per sample by well: P90, P99, largest | 0.23, 3.0, 13.1 | 0.52, 3.6, 10.2 |
| Rows of the redraw log; of dropped wells | 317,354; 51,442 | 512,044; 86,898 |

**The shift between the draws and the samples.** The KS distance between every attempt of the kept wells (samples and redraws) and the samples, by input, and where the samples' median lies in the attempts' distribution:

| Input | `sol-2` | `nsol-2` |
|---|---|---|
| `PRES` | 0.046 (0.54) | 0.075 (0.57) |
| `WGL`, where gas is injected | 0.045 (0.54) | 0.077 (0.57) |
| `CHK` | 0.023 (0.52) | 0.045 (0.54) |
| `GOR` | 0.018 (0.48) | 0.024 (0.50) |
| `WLR` | 0.010 (0.50) | 0.030 (0.53) |
| `PDC` | 0.012 (0.49) | 0.010 (0.49) |
| `WLMAX` (Vogel wells) | – | 0.079 (0.57) |
| `KL` | – | 0.035 (0.53) |
| `HTC`, `ROUGH`, `FORCHA`, `FORCHB` | – | at most 0.019 |

The samples lean to a higher reservoir pressure, more lift gas and a more open choke than the draws. In `sol-2` a redraw draws the slot again from scratch. In `nsol-2` it keeps the date and redraws the controls and the separator pressure, so the reservoir's inputs shift because a date at which the well struggles to flow takes more attempts.

## 7. The model's ranges, the tables' grid and several roots

**Correlations outside their ranges** (`specs/model/validity.md`), on the 5000 re-solved samples of each dataset: the share of the samples whose input, or a grid point of whose operating point, lies outside the published range. The black oil's correlations count the black-oil wells only (black oils, wet and dry gases); Forchheimer's range the wells with that inflow; the large-pipe factor's the slug and churn points (validity.md, note 14).

| Correlation | Input | Published range | `sol-2` | `nsol-2` |
|---|---|---|---|---|
| Beggs and Robinson (samples of black-oil wells: 3479; 3524) | API gravity | 16 to 58 | 0% | 0% |
| | $p$ | up to 5250 psig | 14.5% | 12.7% |
| | $T$ | 70 to 295 °F | 20.9% | 21.7% |
| | $R_{so}$ | 20 to 2070 scf/STB | 9.8% | 7.9% |
| Abdul-Majeed, dead oil | $T$ | 15.6 to 54.4 °C | 88.9% | 88.1% |
| | API gravity | 15 to 50 | 12.7% | 15.3% |
| Abdul-Majeed, live oil | $R_{so}$ | 3 to 208 Sm³/Sm³ | 27.0% | 23.4% |
| Sutton | $\gamma_g$ | 0.571 to 1.679 | 0% | 0% |
| Dranchuk and Abou-Kassem | $p_{pr}$; $T_{pr}$ | 0.2 to 30; 1.0 to 3.0 | 6.2%; 0% | 5.2%; 0% |
| Lee, Gonzalez and Eakin | $p$; $T$ | 100 to 8000 psia; 100 to 340 °F | 5.8%; 35.2% | 4.6%; 38.5% |
| Hasan et al. (every well) | gas–liquid ratio, lift gas included | 104 to 5615 scf/STB | 33.1% | 39.3% |
| | liquid rate | 100 to 27,760 STB/d | 20.2% | 24.5% |
| | water cut | 0 to 98% | 4.4% | 3.1% |
| | bottomhole pressure; measured depth | 108 to 13,755 psig; 498 to 9342 m | 0%; 0% | 0%; 0% |
| Large-pipe factor, Bhagwat and Ghajar (every well) | $D^\ast$ at a slug or churn point | up to 101, where SLIP-22's floor holds | 8.9% | 8.6% |
| Chen | Reynolds number | 4000 to $4\cdot10^{8}$ | 8.8% | 9.2% |
| | $\varepsilon/D$ | $5\cdot10^{-7}$ to 0.05 | 0% | 0% |
| Forchheimer, $p^2$ form (samples: 1507; 1660) | $p_r$ | below about 138 bar | 86.0% | 84.8% |

- Every rule here is *extrapolate* (`validity.md`); none refuses or clamps. The shares are near the first beta's (`beta1-analysis.md`, section 7).
- $D^\ast$ at the slug and churn points has a median of 47 and 46, and exceeds 101 at some point of 8.9% and 8.6% of the samples, where SLIP-22's floor holds the Taylor velocity at the bubble's.

**Points off a table's grid** (PVT-TAB-2, D-147), from the attempt log: in `sol-2`, 1995 samples (0.10% of all, 0.34% of the table wells'), in 26 wells, 1820 of them volatile oils' and 175 condensates'; in `nsol-2`, 1047 samples (0.05%, 0.18%), in 54 wells, 1027 of them volatile oils' and 20 condensates'.

**Several stable roots**: 7109 samples of `sol-2` (0.36%) and 10,983 of `nsol-2` (0.55%) have more than one stable root; the operating point is the one with the lowest bottomhole pressure (SOL-6).
