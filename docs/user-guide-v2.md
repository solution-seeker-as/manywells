# ManyWells v2 datasets: user guide

This guide is for the ManyWells v2 datasets: synthetic production data from simulated oil and gas wells, made for machine-learning work such as virtual flow metering, surrogate models of a well, and learning across wells.

| Dataset | Kind | Wells | Samples | What a well's 200 samples show |
|---|---|---|---|---|
| `manywells-sol-2` | stationary | 10,000 | 2,000,000 | the well at one date of its life, at varied choke openings, lift-gas rates and downstream pressures |
| `manywells-nsol-2` | non-stationary | 10,000 | 2,000,000 | the well over its whole life, in date order, with eight test periods |

Two things to know before you use them:

- **Every sample is a simulated steady state.** A sample is an *operating point* of a well: the steady flow from the bottomhole to the choke at a given choke opening, lift-gas rate, downstream pressure and reservoir state. The values have no measurement noise, and nothing is simulated between two samples.
- **The wells are synthetic.** They are drawn from designed distributions and stand for no real wells. The mix of wells is a design, not a count of real wells (Section 4).

The datasets were generated on 10 and 11 December 2026 with ManyWells (<https://github.com/solution-seeker-as/manywells>) at commit `7314b5d`, whose model and sampler are those of release v2.0.0; `metadata.json` records the code as `2.0.0.dev0` with that commit. The data are licensed under CC BY-NC 4.0, and the code under the PolyForm Noncommercial License 1.0.0.

**Contents**

1. [Quick start](#1-quick-start)
2. [Names](#2-names)
3. [Files and file types](#3-files-and-file-types)
4. [What the datasets contain](#4-what-the-datasets-contain)
5. [Units and conventions](#5-units-and-conventions)
6. [Tables and columns](#6-tables-and-columns)
7. [Working with the data](#7-working-with-the-data)
8. [Solving a sample again with ManyWells](#8-solving-a-sample-again-with-manywells)
9. [Limitations](#9-limitations)
10. [More information](#10-more-information)

## 1. Quick start

The datasets are published on [Hugging Face](https://huggingface.co/datasets/solution-seeker-as/manywells), next to the v1 datasets. The examples of this guide read a dataset's files from a local copy of its folder (Section 3), with pandas, which keeps every column's type (Section 5). You need Python with `pandas` and `pyarrow`.

```python
import pandas as pd

folder = 'manywells-sol-2'  # the dataset's folder, or 'manywells-nsol-2'
samples = pd.read_parquet(f'{folder}/samples.parquet')  # one row per sample
wells = pd.read_parquet(f'{folder}/wells.parquet')      # one row per well

# Each sample with some of its well's labels
labels = ['ID', 'split', 'coverage_tail', 'well_type', 'fluid_class', 'lift']
df = samples.merge(wells[labels], on='ID')

train = df[df['split'] == 'train']  # the samples of 80% of the wells
test = df[df['split'] == 'test']    # the samples of the other 20%
```

The examples of this guide use `folder` as set here.

`samples` takes about half a gigabyte of memory. The columns you will use most are the choke position `CHK`, the pressures `PBH`, `PWH` and `PDC` (bottomhole, wellhead, downstream of the choke; bar), the wellhead temperature `TWH` (K), the lift-gas rate `WGL` (kg/s) or `QGL` (Sm³/h), and the oil, gas and water rates `QOIL`, `QGAS` and `QWAT` (Sm³/h) or `WOIL`, `WGAS` and `WWAT` (kg/s). Section 6 describes every column.

## 2. Names

**Datasets.** A dataset's name is `manywells-<kind>-<generation>`:

- `<kind>` is `sol` for **s**tationary, **o**pen **l**oop, or `nsol` for **n**on-**s**tationary, **o**pen **l**oop. Open loop means that the choke and the lift gas are set by a drawn plan and never respond to the well.
- `<generation>` is `2`: the datasets made with ManyWells v2. The published v1 datasets are `manywells-sol-1`, `manywells-nsol-1` and `manywells-nscl-1`.

This guide writes sol-2 and nsol-2 for short.

**Folders and tables.** A dataset is a folder with the dataset's name. Its logs are in a folder with the same name and `-logs` added. A dataset has four tables, `samples`, `wells`, `geometry` and `pvt`, and two logs, `drawn_wells` and `redraws`; each is one file, `<table>.parquet`.

**Columns.**

- The columns of `samples` have short upper-case names, the same as in the v1 datasets where the quantity is the same. The first letters give the quantity: `P` pressure, `T` temperature, `W` mass rate, `Q` volume rate at standard conditions, `F` mass fraction, `FR` flow regime. The rest gives the place or the phase: `BH` bottomhole, `WH` wellhead, `DC` downstream of the choke, `GL` gas lift, `OIL`, `GAS`, `WAT` (water), `LIQ` (oil and water) and `TOT` (total).
- The columns of `wells` have lower-case names. A value that is an input to the simulator has the name it has in ManyWells' code, such as `rho_w`, `K_c` or `injection_md`. Other values have short descriptive names, such as `water_depth`.

**Keys.**

| Key | Tables | Meaning |
|---|---|---|
| `ID` | all but `pvt` | The well, 0 to 9,999. An ID is unique within one dataset only: well 17 of sol-2 and well 17 of nsol-2 are different wells. |
| `slot` | `samples`, `redraws` | The sample's number within its well, 0 to 199. |
| `draw_index` | `wells`, `drawn_wells`, `redraws` | The well's number in the sequence of all drawn wells, kept or dropped. It joins the wells to the logs. |
| `pvt_table_id` | `wells`, `pvt` | The ID of a well's PVT tables: `k` and the draw index in six digits, such as `k000003`. |
| `station` | `geometry` | The number of a survey station, 0 at the wellhead. |

## 3. Files and file types

A dataset is a folder of four tables and its records, with a folder of its two logs next to it:

```
manywells-sol-2/              the dataset
├── samples.parquet
├── wells.parquet
├── geometry.parquet
├── pvt.parquet
└── metadata.json
manywells-sol-2-logs/         its logs
├── drawn_wells.parquet
├── redraws.parquet
└── metadata.json
```

`manywells-nsol-2/` and `manywells-nsol-2-logs/` hold the same files.

The dataset's folder is all you need to use it: 583 MB for sol-2 and 861 MB for nsol-2. The logs, 26 MB and 35 MB, are for studying what the generation dropped.

| File | sol-2: rows × columns, size | nsol-2: rows × columns, size | One row per |
|---|---|---|---|
| `samples.parquet` | 2,000,000 × 30, 355 MB | 2,000,000 × 41, 398 MB | sample |
| `wells.parquet` | 10,000 × 142, 6.4 MB | 10,000 × 149, 7.7 MB | well |
| `geometry.parquet` | 361,744 × 4, 6.4 MB | 359,121 × 4, 6.4 MB | survey station of a well |
| `pvt.parquet` | 5,749,188 × 15, 243 MB | 11,628,032 × 15, 490 MB | node of a PVT table |
| `metadata.json` | | | (the dataset's records) |
| `drawn_wells.parquet` (logs) | 16,238 × 151, 11 MB | 13,565 × 160, 12 MB | drawn well, kept or dropped |
| `redraws.parquet` (logs) | 317,354 × 14, 16 MB | 512,044 × 25, 24 MB | draw of a sample that gave no operating point |

**File types.**

- **`.parquet`** files are Apache Parquet tables with Snappy compression, written by pandas with pyarrow. Parquet keeps each column's type, so labels come back as categories, flags as booleans and whole numbers as integers (Section 5). pandas, pyarrow, polars, DuckDB, Spark and R's `arrow` all read them.
- **`metadata.json`** holds the dataset's records: its name, release, seed, settings, code version and counts, and under `files` each table's number of rows and SHA-256 checksum. To check a copy, compare `sha256sum samples.parquet` with the checksum in `metadata.json`.

## 4. What the datasets contain

### 4.1 The wells

Both datasets draw their wells by the same rules but from different seeds, so the wells of sol-2 and nsol-2 are different wells. Each well has a trajectory, a fluid, a reservoir, a completion, a choke and, for some, gas lift.

- **Core and tail.** 8,500 wells (85%) are the *core*: realistic wells, weighted towards offshore production wells. 1,500 wells (15%) are the *coverage tail*: wells drawn evenly over the whole range that the simulator's model is valid for, so that the data also covers unusual wells. The column `coverage_tail` says which a well is.
- **Well type.** The core holds 4,675 platform wells, 2,975 subsea wells and 850 onshore wells (55%, 35% and 10%). The tail holds all three types too (in sol-2: 613 platform, 330 subsea and 557 onshore wells).
- **Fluid.** Five classes, set by the initial gas–oil ratio:

  | `fluid_class` | Initial GOR (Sm³/Sm³) | Wells in sol-2 | Wells in nsol-2 |
  |---|---|---|---|
  | `black_oil` | up to 356 | 5,521 | 5,313 |
  | `volatile_oil` | 356 to 588 | 1,525 | 1,373 |
  | `gas_condensate` | 588 to 8,900 | 1,448 | 1,606 |
  | `wet_gas` | above 8,900 | 1,344 | 1,528 |
  | `dry_gas` | a condensate yield below 2.8 Sm³ per 10⁶ Sm³ of gas | 162 | 180 |

  Every well produces some oil or condensate: a dry-gas well has a trace of it, so `QOIL` is never zero. Volatile oils and gas condensates are over-represented on purpose.
- **Gas lift.** A well flows naturally or on gas lift. In sol-2, 3,597 wells are gas-lifted at their date. In nsol-2, 5,586 wells are gas-lifted at some date of their life, and lift is installed in 39% of the samples.
- **Trajectory.** About a quarter of the wells each are vertical, slightly deviated, deviated and highly deviated. No part of a well is more than 75° from vertical.

These shares are design choices made for coverage. Do not read statistics of real wells from them. Use the labels in `wells` to select or reweight wells for your task.

### 4.2 The samples of sol-2

A sol-2 well stands at one date of its life (`life_date`), with a nominal reservoir state (`p_r_nom`, `gor_nom`, `wlr_nom`) and a nominal pressure downstream of the choke (`p_s_nom`). Its 200 samples are independent draws around that state:

- **Choke** `CHK`: even between 0.05 and 1, with 5% of the samples at exactly 1 (fully open).
- **Lift gas** `WGL`: for a gas-lifted well, even between 0 and the well's capacity `w_lg_max`, with no lift gas in 20% of the samples. A lifted well that cannot flow without lift gas has lift gas in every sample (the flag `lift_gas_always_on`). A natural well has `WGL` = 0.
- **Downstream pressure** `PDC`: within ±10% of `p_s_nom`.
- **Reservoir**: `PRES` within ±2% of `p_r_nom`, and `GOR` and the water within ±5% of their nominal values.

The slots have no order in time.

### 4.3 The samples of nsol-2

An nsol-2 well has a life from its first production to the date at which it is no longer worth producing, `T_end` years later (from 0.11 to 30 years, with a median of 7.2). Over the life the reservoir pressure falls, the GOR and the water cut change, the tubing roughens, the heat transfer and the inflow change, the separator pressure steps down, and gas lift may start. Its 200 samples are in date order:

- **160 operating samples** at evenly spaced dates from the start to the end of the life. The choke and the lift gas follow set points that stay constant between changes.
- **8 test periods of 5 samples.** The five samples of a test share one date and one reservoir state. A test sweeps one control from the top of its range downwards while the other stays at its operating value: the choke from fully open, or the lift gas from the well's capacity. A natural well sweeps its choke in every test. A well with lift installed sweeps its choke in tests 1, 3, 5 and 7 and its lift gas in tests 2, 4, 6 and 8.

The column `WEEKS` is a sample's date, `TEST` and `SWEEP` mark the test samples, and `LIFT` says whether lift is installed at the date. Because the lives differ in length, the time between two samples differs from well to well.

### 4.4 Redraws and dropped wells

A well does not flow at every drawn setting: with a small choke opening or without lift gas, some wells have no stable operating point. Such a draw is drawn again until the slot has an operating point, and the column `attempt` counts the redraws that a sample needed (0 for about 94% of the samples). The samples therefore show the wells at the settings where they flow. The `redraws` log holds the draws that failed.

A drawn well that would not be produced, such as one whose best rate is too low to be worth producing, is dropped, and so are a few wells that reach the generator's limits. sol-2 kept 10,000 of 16,238 drawn wells, and nsol-2 10,000 of 13,565. The `drawn_wells` log holds every drawn well with its outcome.

## 5. Units and conventions

| Quantity | Unit | Notes |
|---|---|---|
| Pressure | bar | absolute |
| Temperature | K | subtract 273.15 for °C |
| Mass rate | kg/s | |
| Volume rate at standard conditions, in `samples` | Sm³/h | |
| Volume rate at standard conditions, in `wells` | Sm³/d | `design_rate`, `design_rate_oe`, `floor`, `best_rate` |
| Gas–oil ratio (GOR) | Sm³/Sm³ | |
| Water–liquid ratio (WLR), mass fractions, choke position | – | fractions from 0 to 1, not percent |
| Depth, length, diameter, roughness | m | |
| Inclination | ° | from vertical |
| Density | kg/m³ | |
| Heat capacity | J/(kg K) | |
| Heat-transfer coefficient | W/(m² K) | |
| Viscosity, surface tension (in `pvt`) | Pa s, N/m | |
| Time, in `samples` | weeks | `WEEKS`; one year is 52.1775 weeks |
| Time, in `wells` | years | except `well_age`, in days |

- **Standard conditions** are 1.01325 bar and 288.15 K (15 °C). Sm³ is a volume at these conditions.
- **Oil equivalent.** The rates `design_rate_oe`, `floor` and `best_rate` in `wells` are in Sm³ of oil equivalent per day: the oil rate plus the gas rate divided by 1000.
- **Types.** Continuous values are 64-bit floats. `ID` is a 32-bit integer; `slot`, `attempt`, `station` and `n_cells` are 16-bit integers; counts are 32-bit integers. `CHOKED` and `LIFT` are booleans. Labels are pandas categories, whose integer codes follow the order of the values listed in Section 6.
- **Missing values.** A value that does not apply to a row is null (NaN in pandas), never a placeholder number: for example the injection depth of a well without gas lift. The operating point's columns of `samples` are never null.
- **(s)** marks a column that only sol-2 has, and **(n)** one that only nsol-2 has.

## 6. Tables and columns

### 6.1 `samples`

One row per sample, sorted by `ID` and `slot`.

**Keys and date**

| Column | Unit | Type | Meaning |
|---|---|---|---|
| `ID` | – | int32 | The well. Joins to `wells` and `geometry`. |
| `slot` | – | int16 | The sample's number within its well, 0 to 199. In nsol-2 the slots are in date order; in sol-2 the order means nothing. |
| `attempt` | – | int16 | 0 if the slot's first draw gave the operating point, else the number of the redraw that did (Section 4.4). |
| `WEEKS` (n) | weeks | float64 | The sample's date: the time since the well's first production. Multiply by 7 for days, or divide by 52.1775 for years. |
| `STAGE` (n) | – | category | The life stage at the date: `initial` (the first year), `mid_life`, or `late` (from half of the planned life span `T_life`). |
| `TEST` (n) | – | Int8 | The test period, 1 to 8; null for an operating sample. |
| `SWEEP` (n) | – | category | What the test sweeps, `choke` or `lift`; null for an operating sample. |

**Inputs of the simulation that vary from sample to sample**

| Column | Unit | Type | Meaning |
|---|---|---|---|
| `CHK` | – | float64 | Choke position, from 0.05 to 1 (fully open). |
| `PDC` | bar | float64 | Pressure downstream of the choke. |
| `WGL` | kg/s | float64 | Lift-gas mass rate; 0 without lift gas. |
| `PRES` | bar | float64 | Reservoir pressure. |
| `GOR` | Sm³/Sm³ | float64 | Producing gas–oil ratio, equal to `QGAS`/`QOIL`. |
| `WLR` | – | float64 | Water–liquid ratio at standard conditions (the water cut), equal to `QWAT`/`QLIQ`. |
| `LIFT` (n) | – | bool | Whether gas lift is installed at the date. |
| `HTC` (n) | W/(m² K) | float64 | The well's heat-transfer coefficient at the date. |
| `ROUGH` (n) | m | float64 | The tubing's roughness at the date. |
| `KL` (n) | kg/(s bar) | float64 | The productivity index at the date; null unless the well's `inflow` is `productivity_index`. |
| `WLMAX` (n) | kg/s | float64 | Vogel's maximum liquid rate at the date; null unless `inflow` is `vogel`. |
| `FORCHA`, `FORCHB` (n) | bar² s/kg, bar² s²/kg² | float64 | Forchheimer's coefficients at the date; null unless `inflow` is `forchheimer`. |

In sol-2 the values of `HTC` to `FORCHB` are constant for a well and are columns of `wells`: `h`, `roughness`, `k_l`, `w_l_max`, `forchheimer_a` and `forchheimer_b`. Whether a sol-2 well has lift is its label `lift`.

**The operating point** (the simulation's results)

| Column | Unit | Type | Meaning |
|---|---|---|---|
| `PBH` | bar | float64 | Pressure at the bottomhole. |
| `PWH` | bar | float64 | Pressure at the wellhead, upstream of the choke. |
| `TBH` | K | float64 | Temperature at the bottomhole. It equals the well's reservoir temperature `T_r`, so it is constant for a well. |
| `TWH` | K | float64 | Temperature at the wellhead. |
| `WGAS` | kg/s | float64 | Mass rate of gas from the reservoir, without the lift gas. |
| `WLIQ` | kg/s | float64 | Mass rate of liquid: `WOIL` + `WWAT`. |
| `WOIL` | kg/s | float64 | Mass rate of oil. |
| `WWAT` | kg/s | float64 | Mass rate of water. |
| `WTOT` | kg/s | float64 | Total mass rate through the choke: `WLIQ` + `WGAS` + `WGL`. |
| `QGL` | Sm³/h | float64 | Lift-gas rate at standard conditions. |
| `QGAS` | Sm³/h | float64 | Gas rate at standard conditions, without the lift gas. |
| `QLIQ` | Sm³/h | float64 | Liquid rate at standard conditions: `QOIL` + `QWAT`. |
| `QOIL` | Sm³/h | float64 | Oil rate at standard conditions. |
| `QWAT` | Sm³/h | float64 | Water rate at standard conditions. |
| `QTOT` | Sm³/h | float64 | `QLIQ` + `QGAS` + `QGL`: a sum of gas and liquid volumes, which the gas dominates. |
| `FGAS`, `FOIL`, `FWAT` | – | float64 | Mass fractions of gas, oil and water in the stream from the reservoir (without lift gas): `WGAS`, `WOIL` and `WWAT` divided by `WGAS` + `WLIQ`. They sum to 1. |
| `CHOKED` | – | bool | Whether the flow through the choke is critical (choked): `PDC` is below 0.5445 × `PWH`. The rate then does not depend on `PDC`. |
| `FRBH`, `FRWH` | – | category | Flow regime at the bottomhole and at the wellhead: `bubbly`, `dispersed-bubbly`, `slug`, `churn` or `annular`. |

How to read the rates:

- **Oil and gas are counted at standard conditions.** `QOIL` and `WOIL` are stock-tank oil. `QGAS` and `WGAS` are all the gas that the reservoir's stream gives at standard conditions, including the gas that is dissolved in the oil in the well.
- **Mass and volume rates are tied by the well's densities** at standard conditions, the columns `rho_o`, `rho_g` and `rho_w` of `wells`: `WOIL` = `QOIL` × `rho_o` / 3600, and the same for gas and water. The lift gas has the density of the well's gas, `rho_g`. The densities differ from well to well: `rho_o` from 720 to 960, `rho_g` from 0.70 to 1.44 and `rho_w` from 1000 to 1190 kg/m³.
- **In every sample** `PBH` ≥ `PWH` ≥ `PDC`, and the gas and oil rates are above zero. The water rate is zero in a tenth of the samples (wells without water).

Typical values (1st percentile / median / 99th percentile) and the full range over both datasets:

| Column | Unit | sol-2 | nsol-2 | Smallest to largest |
|---|---|---|---|---|
| `CHK` | – | 0.063 / 0.57 / 1 | 0.064 / 0.58 / 1 | 0.05 to 1 |
| `PDC` | bar | 1.8 / 37 / 204 | 1.6 / 37 / 201 | 1.5 to 275 |
| `WGL` | kg/s | 0 / 0 / 2.2 | 0 / 0 / 2.3 | 0 to 3.5 |
| `PRES` | bar | 59 / 302 / 820 | 65 / 288 / 809 | 19 to 965 |
| `GOR` | Sm³/Sm³ | 46 / 429 / 690,000 | 49 / 488 / 699,000 | 4.6 to 2,080,000 |
| `WLR` | – | 0 / 0.35 / 0.998 | 0 / 0.29 / 0.997 | 0 to 0.99995 |
| `PBH` | bar | 25 / 213 / 647 | 25 / 205 / 647 | 6.7 to 954 |
| `PWH` | bar | 3.8 / 53 / 328 | 3.6 / 55 / 312 | 1.5 to 753 |
| `TBH` | K | 301 / 363 / 445 | 301 / 362 / 444 | 274 to 450 |
| `TWH` | K | 275 / 326 / 421 | 273 / 322 / 418 | 236 to 452 |
| `WTOT` | kg/s | 0.044 / 4.3 / 117 | 0.027 / 3.6 / 102 | 0.0000018 to 382 |
| `QOIL` | Sm³/h | 0.0048 / 3.0 / 245 | 0.0029 / 2.2 / 219 | 0.0000000016 to 564 |
| `QGAS` | Sm³/h | 3.7 / 3,327 / 227,000 | 2.8 / 2,776 / 206,000 | 0.00000011 to 898,000 |
| `QWAT` | Sm³/h | 0 / 1.4 / 248 | 0 / 0.92 / 199 | 0 to 1,205 |
| `QGL` | Sm³/h | 0 / 0 / 8,879 | 0 / 0 / 9,089 | 0 to 17,196 |

### 6.2 `wells`

One row per well, sorted by `ID`: every input of the simulation that is constant for the well, the well's labels, and the values that the generator drew on the way. sol-2 has 142 columns and nsol-2 has 149. Most users need only a few of them:

- `split`, to separate training and test wells;
- the labels `coverage_tail`, `well_type`, `fluid_class`, `lift` and `geometry_class`, to select or group wells;
- the densities `rho_o`, `rho_g` and `rho_w`, which tie the mass rates to the volume rates;
- a few descriptors, such as the depth `L`, the tubing's diameter `D`, the reservoir temperature `T_r` and the initial pressure `p_i`.

The rest of this section lists every column. The columns are 64-bit floats unless their row says otherwise.

**Identity and split**

| Column | Unit | Meaning |
|---|---|---|
| `ID` | – | The well's ID, 0 to 9,999 (int32). The last IDs are mostly subsea wells, because their quota fills last. |
| `draw_index` | – | The well's number in the sequence of drawn wells (int64). |
| `split` | – | `train` (80% of the wells) or `test` (20%); a category. |
| `configuration` | – | The simulator's model configuration, `v2.0.0` for every well (string). |
| `n_cells` | – | The number of grid cells along the well, 100 for every well (int16). |

**Labels** (categories; the values are listed in the order of their codes, from 0)

| Column | Values | Meaning |
|---|---|---|
| `coverage_tail` | `core`, `tail` | A realistic well, or a well of the coverage tail (Section 4.1). |
| `well_type` | `platform`, `subsea`, `onshore` | A platform well is an offshore well with its wellhead on the platform. |
| `fluid_type` | `black_oil`, `volatile_oil`, `gas_condensate`, `gas` | The fluid. |
| `fluid_class` | `black_oil`, `volatile_oil`, `gas_condensate`, `wet_gas`, `dry_gas` | The fluid, with gas split into wet and dry gas (Section 4.1). |
| `class_rule` | `mccain_1990` | The rule that sets the classes' GOR limits. One value. |
| `drive` | `depletion`, `pressure_support` | The reservoir's drive; pressure support is a water drive or injection. |
| `life_stage` (s) | `initial`, `mid_life`, `late` | The stage of the well's life in which its date lies. |
| `life_state` (s) | `initial`, `mid_life`, `depleted`, `watered_out` | The stage, with `late` split by the drive: `depleted` with depletion, `watered_out` with pressure support. |
| `pressure_class` | `under`, `normal`, `over` | The initial reservoir pressure against the hydrostatic pressure. |
| `saturation` | `undersaturated`, `saturated`, `single_phase_gas` | Whether the reservoir pressure is above its saturation pressure (`undersaturated`) or not; wet and dry gas are `single_phase_gas`. In sol-2 at the well's date, in nsol-2 at the start of its life. |
| `geometry_class` | `vertical`, `slightly_deviated`, `deviated`, `highly_deviated` | The trajectory by its inclination from vertical: none, 5° to 20°, 20° to 60°, and 60° to 75°. |
| `geometry_family` | `vertical`, `build_and_hold`, `s_shaped`, `high_angle` | The shape of the trajectory. A `high_angle` well leads to a horizontal drain, which is modelled up to its heel. |
| `pvt_model` | `black_oil`, `table` | How the fluid's properties are computed: by black-oil correlations, or from PVT tables (all volatile oils and gas condensates). |
| `fluid_source` | `synthetic`, `wb2000_gas_condensate`, `pedersen2015_t1_3`, `pedersen2015_t3_8`, `wb2000_near_critical_oil`, `wb2000_volatile_oil`, `pedersen2015_t1_4` | Where a table fluid's composition comes from: drawn (`synthetic`), or a published example fluid. Null for a black-oil model. |
| `saturation_kind` | `bubble`, `dew`, `none` | A table fluid's saturation point at the reservoir temperature. Null for a black-oil model. |
| `saturation_rule` | `matched`, `gor_moved`, `equilibrium_phase` | How a table fluid was made one phase at the initial pressure. Null for a black-oil model. |
| `inflow` | `vogel`, `productivity_index`, `forchheimer` | The inflow model: Vogel's for an oil near or below its bubble point with a water cut below 0.6, a constant productivity index for other oils, and Forchheimer's for gas and condensate wells. |
| `tubing` | `2-7/8`, `3-1/2`, `4-1/2`, `5-1/2`, `7`, `9-5/8` | The tubing's nominal size in inches. |
| `choke_model` | `simpson` | The choke model. One value. |
| `chk_profile` | `linear`, `sigmoid`, `convex`, `concave` | How the choke's relative opening follows its position `CHK` (below). |
| `lift` | `natural`, `gas_lift` | In sol-2: the well at its date. In nsol-2: `gas_lift` if lift is installed at some date of the life. |
| `lift_start_rule` | `from_start`, `static_check`, `end_of_natural_flow`, `drawn_time`, `no_natural_flow` | Why the well has gas lift: from the start of its life; from the date its reservoir pressure can no longer lift a static column to the surface; from the date natural flow would end (n); from a drawn date; or because the well does not flow without lift. Null for a natural well. |

The choke's relative opening is `CHK` for a `linear` choke, `CHK`^1.5 / (`CHK`^1.5 + (1 − `CHK`)^1.5) for `sigmoid`, 0.25 `CHK` + 0.75 `CHK`² for `convex`, and `CHK`^0.75 for `concave`. The same position therefore gives different openings in wells with different profiles.

**Depth and trajectory** (the trajectory itself is in `geometry`)

| Column | Unit | Meaning |
|---|---|---|
| `z` | m | The reservoir's true vertical depth below the mudline (the seabed, or the ground onshore). |
| `water_depth` | m | The water depth; 0 onshore. |
| `L` | m | The true vertical depth of the bottom of the well below the wellhead. |
| `md_bottom` | m | The measured depth (the length along the well) of the bottom. |
| `max_inclination` | ° | The largest inclination from vertical along the well. |
| `kickoff_tvd` | m | The true vertical depth where the well leaves vertical; null for a vertical well. |
| `build_rate`, `build_rate_2` | °/30 m | The rate at which the inclination builds, and a `high_angle` well's second build. |
| `hold_inclination` | ° | The inclination of the straight section after the build. |
| `drop_rate`, `end_inclination`, `end_section_tvd` | °/30 m, °, m | An `s_shaped` well's drop rate, last inclination, and the vertical extent of its last section. |
| `heel_inclination`, `tangent_md` | °, m | A `high_angle` well's inclination at the heel, and the length of its straight section there. |
| `drain_length` | m | The length of a `high_angle` well's horizontal drain. The drain is not part of the simulated flow path; it enters through the inflow only. |

**Water, pressure and temperature**

| Column | Unit | Meaning |
|---|---|---|
| `salinity` | – | The formation water's dissolved solids, as a mass fraction. |
| `rho_w` | kg/m³ | The water's density at standard conditions. |
| `p_h` | bar | The hydrostatic pressure at the reservoir. |
| `overpressure_ratio` | – | Where the initial pressure lies between the hydrostatic pressure (0) and the lithostatic pressure (1); negative for an underpressured reservoir. |
| `p_i` | bar | The initial reservoir pressure. |
| `T_s` | K | The temperature of the surroundings at the surface. |
| `geothermal_gradient` | K/km | The temperature gradient below the mudline. |
| `T_r` | K | The reservoir temperature. |

**Separator and fluid**

| Column | Unit | Meaning |
|---|---|---|
| `p_sep`, `T_sep` | bar, K | The pressure and temperature of the first-stage separator. |
| `p_s_nom` (s) | bar | The nominal pressure downstream of the choke at the well's date. `PDC` is drawn within ±10% of it. |
| `r_s` (s) | – | The factor by which the separator pressure has been stepped down at the well's date; 1 if it has not. |
| `dp_flowline` | bar | A subsea well's pressure loss in the flowline and riser after the choke; 0 for other wells. |
| `api` | °API | The stock-tank oil's API gravity. |
| `sg_gas` | – | The gas's specific gravity (air = 1). |
| `rho_o` | kg/m³ | The stock-tank oil's density. |
| `rho_g` | kg/m³ | The gas's density at standard conditions. |
| `p_sat` | bar | The saturation pressure (bubble or dew point) at the reservoir temperature; null for wet and dry gas. |
| `R_si` | Sm³/Sm³ | The initial producing GOR. |
| `pvt_table_id` | – | The ID of the well's tables in `pvt` (string); null for a black-oil model. |

**Table fluids.** These columns record how a table fluid (`pvt_model` = `table`) was built from a composition by an equation of state. They are null for a black-oil model, and the composition's columns are null for a published example fluid. Most users can ignore them.

| Column | Unit | Meaning |
|---|---|---|
| `comp_w1`, `comp_w2`, `comp_w3` | – | The weights of three published example fluids in the composition's light components. |
| `z_c7p`, `M_c7p` | –, g/mol | The mole fraction of the heptanes-plus before the GOR is set, and its molar mass. |
| `alpha_c7p` | – | The shape of the distribution that splits the heptanes-plus into fractions. |
| `C_f`, `f_int` | – | Two factors tuned so that the fluid has the drawn oil and gas gravities. |
| `c7_mol` | – | The reservoir fluid's mole fraction of heptanes-plus. |
| `gor_moved` | – | The factor by which the GOR was moved to make the fluid one phase at the initial pressure; null where it was not moved. |
| `fluid_redraws` | – | The number of fluid draws rejected before the kept one because their fluid was not of the well's class. |
| `api_drawn`, `sg_gas_drawn`, `R_si_drawn`, `p_sat_drawn` | °API, –, Sm³/Sm³, bar | The values first drawn for the fluid, which the built fluid's own values replace in `api`, `sg_gas`, `R_si` and `p_sat`. |
| `offset_api`, `offset_sg_gas`, `offset_gor` | °API, –, – | The difference between the fluid as reported through the well's separator and as flashed in one stage at standard conditions: differences of the gravities, and the ratio of the GORs. |
| `field_api`, `field_sg_gas`, `field_gor` | °API, –, Sm³/Sm³ | The fluid as it would be reported through the well's separator and a stock tank. |
| `n_gors`, `table_nodes` | – | The number of GORs that the well's tables cover, and the number of rows of its tables in `pvt`. |

**Reservoir state.** In sol-2: the nominal state at the well's date, around which the samples vary. In nsol-2: the parameters of the well's life.

| Column | Unit | Meaning |
|---|---|---|
| `life_date` (s) | years | The well's date, counted from its first production. |
| `p_r_nom` (s) | bar | The nominal reservoir pressure at the date. `PRES` is drawn within ±2% of it. |
| `gor_nom`, `wlr_nom` (s) | Sm³/Sm³, – | The nominal GOR and WLR at the date. |
| `wgr_nom` (s) | Sm³ per 10⁶ Sm³ | A gas well's nominal water–gas ratio; null for oils. |
| `kgko_weight` | – | A parameter of an oil's GOR curve below the bubble point; 0 in the core, null for gas classes. |
| `gor_factor_cond` | – | A parameter of a condensate's GOR curve; null for other fluids. |
| `T_life`, `T_end`, `T_scan` (n) | years | The planned life span, the end of the life (the date of the last sample), and the end that the generator's scan of the life first gave. |
| `t_plateau`, `decline_D`, `decline_b` (n) | years, 1/year, – | The length of the production plateau, and the decline's rate and exponent after it. |
| `gamma_p`, `r_p_start`, `r_p_end` (n) | – | The exponent of the pressure's trend, and the reservoir pressure as a fraction of `p_i` at the start and at the end of the life. |
| `F_bt`, `wlr_bt` (n) | – | The fraction of the recovery at which water breaks through, and an oil's WLR after it. |
| `water_start`, `water_end` (n) | – or Sm³ per 10⁶ Sm³ | The water at the start and at the end of the life: an oil's WLR, or a gas well's water–gas ratio. |
| `t_sep_1`, `t_sep_2`, `r_s_mid`, `r_s_late` (n) | years, years, –, – | The dates at which the separator pressure steps down, and the factors on it after each step. |
| `p_change` (n) | – | The probability that a set point changes from one operating sample to the next. |
| `lift_start` (n) | years | The date at which gas lift starts; null for a natural well. |

**Productivity and inflow**

| Column | Unit | Meaning |
|---|---|---|
| `permeability` | mD | The reservoir's permeability. |
| `net_pay`, `skin`, `ln_re_rw` | m, –, – | The net pay, the skin factor, and the logarithm of the ratio of the drainage radius to the well's radius. |
| `drawdown_design` | – | The design drawdown as a fraction of the reservoir pressure. |
| `anisotropy` | – | The permeability anisotropy used for a deviated well; null for a vertical one. |
| `productivity_factor` | – | The factor by which the trajectory raises the productivity of a vertical well. |
| `J` | Sm³/(d bar) | An oil well's productivity index at the start of its life; null for gas classes. |
| `non_darcy_D` | d/Sm³ | A gas or condensate well's non-Darcy coefficient; null for oils. |
| `k_l` (s) | kg/(s bar) | The productivity index at the date; null unless `inflow` is `productivity_index`. |
| `w_l_max` (s) | kg/s | Vogel's maximum liquid rate at the date; null unless `inflow` is `vogel`. |
| `forchheimer_a`, `forchheimer_b` (s) | bar² s/kg, bar² s²/kg² | Forchheimer's coefficients at the date; null unless `inflow` is `forchheimer`. |
| `design_rate` | Sm³/d | The liquid rate that the tubing was sized for. |
| `design_rate_oe` | Sm³/d | The design rate in oil equivalent. |
| `floor` | Sm³/d | The economic floor in oil equivalent: a well that cannot produce half of it was dropped. |
| `best_rate`, `best_rate_w_lg` | Sm³/d, kg/s | The well's best rate in oil equivalent, with a fully open choke, and the lift-gas rate that gives it. In sol-2 at the well's date, in nsol-2 at the start of its life. |

**Completion, choke, gas lift and heat**

| Column | Unit | Meaning |
|---|---|---|
| `D` | m | The tubing's inner diameter. |
| `roughness` (s) | m | The tubing's roughness at the well's date. |
| `roughness_start`, `roughness_end` (n) | m | The tubing's roughness at the start and at the end of the life. |
| `choke_dp_share` | – | The share of the upstream pressure that the fully open choke takes at the rate it was sized for. |
| `bean_ratio`, `C_D` | – | The fully open choke's diameter as a share of the tubing's, and its discharge coefficient. |
| `K_c` | m² | The choke coefficient of the simulator's choke model: the effective flow area of the fully open choke. |
| `injection_md`, `injection_tvd` | m | The measured and the true vertical depth at which the lift gas is injected. |
| `T_lg` | K | The lift gas's temperature at the injection point. |
| `w_lg_max` | kg/s | The lift-gas capacity: the largest lift-gas rate of the well. |
| `glr_cap`, `p_inj`, `dp_valve`, `packer_offset`, `psi_lg` | Sm³/Sm³, bar, bar, m, – | Values behind the lift design: the injected gas–liquid ratio at capacity, the injection pressure, the pressure drop over the valve, the packer's height above the bottom, and a factor that sets the lift gas's temperature. |
| `h` (s) | W/(m² K) | The well's heat-transfer coefficient at its date. |
| `U_t`, `k_e`, `well_age` | W/(m² K), W/(m K), d | Values behind the heat-transfer coefficient: the completion's coefficient, the conductivity of the surrounding rock, and the time on production. |
| `cp_o`, `cp_w`, `cp_g` | J/(kg K) | The heat capacities of oil, water and gas. |
| `flags` | – | Notes on how the well was drawn, joined by `;` (string; empty for a well without notes). Examples: `choke_at_erosional_rate` (the choke was made smaller so that the well flows no faster at the wellhead than API RP 14E's erosional velocity with C = 250), `design_rate_above_tubing_capacity`, `injection_at_packer`, `lift_gas_always_on` (s). |

The columns of the lift design, `injection_md` to `psi_lg`, are null for a well with `lift` = `natural`.

**Counts from the generation** (int32)

| Column | Meaning |
|---|---|
| `n_redraws` | The number of redraws that the well's 200 slots needed in all. |
| `n_redraws_no_op`, `n_redraws_solver` | The redraws by cause: the well had no operating point at the draw, or the solver failed. |
| `n_redraws_p_r_le_p_s`, `n_redraws_no_root`, `n_redraws_exception`, `n_redraws_invalid_row`, `n_redraws_incomplete_scan`, `n_redraws_unstable_only` | The same in more detail: the first two are draws without an operating point (a reservoir pressure not above `PDC`, or no solution), the other four are solver failures. |
| `n_dead_dates` (n) | How many times the generator changed the well's life because the well could not flow at a date: by starting gas lift there, or by ending the life before it. |

### 6.3 `geometry`

One row per survey station of a well, sorted by `ID` and `station`. A vertical well has two stations; a deviated well has up to 119, one per degree where its inclination changes.

| Column | Unit | Type | Meaning |
|---|---|---|---|
| `ID` | – | int32 | The well. |
| `station` | – | int16 | The station's number, 0 at the wellhead. |
| `md` | m | float64 | Measured depth: the length along the well from the wellhead. |
| `tvd` | m | float64 | True vertical depth below the wellhead. |

### 6.4 `pvt`

The PVT tables of the wells with `pvt_model` = `table`: 2,973 wells in sol-2 and 2,979 in nsol-2, all the volatile oils and gas condensates. The tables give the fluid's properties on a grid of pressures and temperatures, and the simulator interpolates in them. They were computed with the equation-of-state library NeqSim 3.4.0. You need them only to solve a sample again (Section 8) or to study the fluids.

One row per node of a table. A well's table set has one table per GOR (two or more), and each table has one row per pair of pressure and temperature.

| Column | Unit | Type | Meaning |
|---|---|---|---|
| `pvt_table_id` | – | string | The table set, as in `wells`. |
| `gor` | Sm³/Sm³ | float64 | The GOR of the node's table. |
| `p`, `T` | bar, K | float64 | The node's pressure and temperature. |
| `R_so` | Sm³/Sm³ | float64 | The gas dissolved in the oil. |
| `B_o` | – | float64 | The oil's formation volume factor. |
| `Z` | – | float64 | The gas's compressibility factor. |
| `mu_o`, `mu_g` | Pa s | float64 | The viscosities of oil and gas. |
| `sigma` | N/m | float64 | The surface tension between gas and oil. The simulator weights it with the gas–water tension, 0.055 N/m, by the water's in-situ share of the liquid. |
| `rho_o`, `rho_g` | kg/m³ | float64 | The oil's and the gas's density at standard conditions, the same in every row of a table set. |
| `name`, `source`, `separation` | – | string | Text on the table: its name, how it was built, and the separation that defines its standard volumes. |

### 6.5 The logs: `drawn_wells` and `redraws`

The logs are for studying what the generation dropped. You do not need them to train a model.

- **`drawn_wells`** has one row per drawn well, kept or dropped, with every column of `wells` and these: `outcome` (`accepted`, or why the well was dropped, such as `not_producible`), `not_producible_reason`, `error`, `n_attempts`, `n_several_stable`, `best_rate_outcomes`, in nsol-2 `scan_best_rate` and `scan_outcome`, and the times `seconds`, `cpu_seconds` and `table_seconds`. `ID` and `split` are null for a dropped well.
- **`redraws`** has one row per draw of a sample that gave no operating point, and every draw of the dropped wells: the keys `draw_index`, `ID`, `slot` and `attempt`, the inputs as in `samples` (`CHK` to `WLR`; in nsol-2 also the date's columns and `LIFT` to `FORCHB`), the `outcome` (`operating_point`, `no_operating_point` or `solver_failure`), the `reason`, and the numbers of solutions found, `n_roots` and `n_stable`.

Together, `samples` and `redraws` hold every draw of the kept wells, so you can compare the drawn settings with the ones at which the wells flow.

### 6.6 `metadata.json`

| Key | Meaning |
|---|---|
| `dataset`, `release`, `kind`, `seed` | The dataset's name, its release label (null), `sol` or `nsol`, and the seed of its draws (2026 for sol-2, 2027 for nsol-2). |
| `n_wells`, `quotas`, `n_slots` | 10,000 wells, the number of wells by group (`tail`, `platform`, `subsea`, `onshore`), and 200 samples per well. |
| `configuration`, `n_cells`, `backend` | The simulator's settings: `v2.0.0`, 100 cells, and the `rust` solver. |
| `limits`, `producibility`, `split` | The generator's limits, the settings of the filter that drops wells that would not be produced, and the settings of the train–test split. |
| `code`, `assembled_by`, `lock_sha256`, `environment`, `python`, `platform`, `machine`, `created` | The code version and commit, the software environment, and the time the files were written. |
| `tables`, `table_build`, `chunk_size` | Records of the PVT tables' build and of the run. |
| `counts` | Wells drawn and kept, wells by outcome, draws by outcome, and CPU time. |
| `files` | Each table's number of rows and SHA-256 checksum. |

## 7. Working with the data

**Split by well.** `wells['split']` puts 80% of the wells in `train` and 20% in `test`, balanced over fluid type, well type, trajectory class and core or tail. Use it when you test how a model does on wells it has not seen. A random split of the rows would put samples of the same well on both sides and would measure something else. For a task within one well, such as forecasting in nsol-2, split that well's samples by `WEEKS`.

**Select wells by label.** For example, the realistic gas-lifted oil wells:

```python
keep = wells[(wells['coverage_tail'] == 'core')
             & wells['fluid_class'].isin(['black_oil', 'volatile_oil'])
             & (wells['lift'] == 'gas_lift')]
subset = samples[samples['ID'].isin(keep['ID'])]
```

**Read only what you need.** Parquet reads single columns and filtered rows quickly:

```python
few = pd.read_parquet(f'{folder}/samples.parquet', columns=['ID', 'slot', 'CHK', 'PWH', 'PDC', 'QOIL'])
one_well = pd.read_parquet(f'{folder}/samples.parquet', filters=[('ID', '==', 42)])
one_table = pd.read_parquet(f'{folder}/pvt.parquet', filters=[('pvt_table_id', '==', 'k000003')])
```

Do not read the whole `pvt` table unless you need it: nsol-2's has 11.6 million rows and takes several gigabytes of memory, most of it for its three text columns.

**Labels as numbers.** A label is a pandas category. `wells['fluid_class'].cat.codes` gives its integer codes, in the order of the values listed in Section 6.2.

**The operating samples and the tests of nsol-2.**

```python
nsol = pd.read_parquet('manywells-nsol-2/samples.parquet')
operating = nsol[nsol['TEST'].isna()]              # 160 per well, evenly spaced in time
tests = nsol[nsol['TEST'].notna()]                 # 40 per well: 8 tests of 5 samples
choke_tests = nsol[nsol['SWEEP'] == 'choke']
days = 7 * nsol['WEEKS']                           # days since the well's first production
```

**Which columns are inputs?** That depends on the task:

- *For the simulator*, the inputs are `CHK`, `PDC`, `WGL`, `PRES`, `GOR` and `WLR` (in nsol-2 also `LIFT` to `FORCHB`) and the well's columns in `wells`. The pressures `PBH` and `PWH`, the temperature `TWH`, the rates, `CHOKED` and the flow regimes are results. `TBH` and the fractions `FGAS`, `FOIL` and `FWAT` follow directly from the inputs.
- *For virtual flow metering*, the inputs are what a real well measures, typically `CHK`, `PWH`, `PDC`, `TWH`, `PBH` and the lift-gas rate, and the targets are the rates.

**Things that are easy to get wrong**

- **IDs repeat across datasets.** Both datasets number their wells from 0 to 9,999. Before you combine them, or add other wells, give the wells new IDs, for example by adding 10,000 to nsol-2's.
- **`QTOT` is a volume, `WTOT` is a mass.** `QTOT` adds the gas volume to the liquid volume and is nearly the gas rate in most wells. Use `WTOT` for a total mass rate.
- **`TBH` carries no information within a well.** It equals the reservoir temperature.
- **The rates span many orders of magnitude.** A well that barely flows at a draw stays in the data: `WTOT` is below 0.1 kg/s in 3% of sol-2's samples and 4% of nsol-2's. Think about this before you use relative errors or logarithms.
- **A fifth to a quarter of the samples are choked** (`CHOKED`: 21% in sol-2, 24% in nsol-2). In those, the rate does not respond to `PDC`.
- **The wellhead can be cold or hot.** `TWH` is below 0 °C in up to 1% of the samples, where the surroundings are cold or the gas cools as it expands, and above 100 °C in 11% to 12%.
- **A test's five samples share their `WEEKS`.** If your code needs one sample per well and date, treat the tests apart.
- **Two column names clash with pandas attributes.** Write `wells['flags']` and `pvt['T']`: `wells.flags` and `pvt.T` are pandas' own attributes, not the columns.
- **The data has no noise.** Add your own if your model should see measurement noise.

## 8. Solving a sample again with ManyWells

A sample's row, its well's row, the well's survey and, for a table fluid, its PVT tables hold every input of the simulation. With ManyWells installed you can solve a sample again, look at the flow along the well, or change an input and see what the well does.

Install ManyWells v2.0.0, whose model and sampler made the data (you need a Rust toolchain to build it):

```console
pip install git+https://github.com/solution-seeker-as/manywells.git@v2.0.0
```

Then run the example below, with `folder` as in Section 1:

```python
import dataclasses

import pandas as pd
from manywells.datasets.v2 import resolve_sample, sample_case
from manywells.simulator import SSDFSimulator

ID, slot = 3, 17
well = pd.read_parquet(f'{folder}/wells.parquet', filters=[('ID', '==', ID)]).iloc[0]
sample = pd.read_parquet(f'{folder}/samples.parquet', filters=[('ID', '==', ID), ('slot', '==', slot)]).iloc[0]
survey = pd.read_parquet(f'{folder}/geometry.parquet', filters=[('ID', '==', ID)]).sort_values('station')
pvt = None
if well['pvt_model'] == 'table':
    pvt = pd.read_parquet(f'{folder}/pvt.parquet', filters=[('pvt_table_id', '==', well['pvt_table_id'])])

features = resolve_sample(well, sample, survey, pvt)  # The operating point again: PBH, PWH, ..., FRWH
assert abs(features['PWH'] - sample['PWH']) < 1e-6 * sample['PWH']

wp, bc = sample_case(well, sample, survey, pvt)       # The simulator's inputs for this sample
sim = SSDFSimulator(wp, backend='rust')
profile = sim.solution_as_df(sim.simulate(bc))        # Pressure, temperature, velocities, ... along the well

fully_open = sim.simulate(dataclasses.replace(bc, u=1.0))  # The same well with a fully open choke
print('PWH:', sample['PWH'], '->', fully_open.state[-1, 0])
```

With the same code version on the same kind of machine, `resolve_sample` returns the stored values exactly; elsewhere they agree to the solver's tolerance. `simulate` raises `NoOperatingPoint` if the well does not flow at the inputs you give it. [`docs/simulate.md`](https://github.com/solution-seeker-as/manywells/blob/v2.0.0/docs/simulate.md) explains the simulator.

## 9. Limitations

- **Steady state only.** There are no transients: no start-ups, no slugging in time, no response between two dates.
- **No noise** and no faulty or missing measurements, unlike field data.
- **A design, not a census.** The shares of well types, fluids, trajectories and life stages are chosen. The lives in nsol-2 follow rules with drawn parameters; they are not fitted to real wells.
- **Only settings at which the well flows.** Draws without an operating point were drawn again (Section 4.4).
- **The model's limits.** Oil and water flow as one mixed liquid. There is no stratified or horizontal flow: no cell is more than 75° from vertical, and a horizontal drain enters through the inflow only. The tubing has one diameter. Nothing downstream of the choke is simulated: `PDC` is an input.
- **Fluids.** The PVT tables of the volatile oils and gas condensates come from an equation of state that is not tuned to laboratory data.
- **Not for predicting a real well** without calibrating the simulator to that well.

## 10. More information

In the ManyWells repository, at release v2.0.0:

| File | Content |
|---|---|
| [`docs/datasets.md`](https://github.com/solution-seeker-as/manywells/blob/v2.0.0/docs/datasets.md) | The reference for every column, with the rule behind each. |
| [`docs/datasheet-sol-2.md`](https://github.com/solution-seeker-as/manywells/blob/v2.0.0/docs/datasheet-sol-2.md), [`docs/datasheet-nsol-2.md`](https://github.com/solution-seeker-as/manywells/blob/v2.0.0/docs/datasheet-nsol-2.md) | Datasheets: why and how the datasets were made, the checks of the generation, and what the datasets should and should not be used for. |
| [`specs/sampling.md`](https://github.com/solution-seeker-as/manywells/blob/v2.0.0/specs/sampling.md) | The rules that draw the wells and the samples (SMP-50 to SMP-117). |
| [`docs/simulate.md`](https://github.com/solution-seeker-as/manywells/blob/v2.0.0/docs/simulate.md) | How to set up and solve a well with the simulator. |
| [`specs/model/`](https://github.com/solution-seeker-as/manywells/tree/v2.0.0/specs/model) | The simulator's equations. |
