# 024 · Hasan et al.'s blends, and a large-pipe Taylor-bubble velocity

*Feature spec, draft of 2026-12-09. Status: a draft for Bjarne's approval; nothing is implemented. It changes the model spec (new SLIP-19 to SLIP-22), adds a validity row and may change `develop`'s default and the `v2.0.0` configuration: all need his sign-off (For approval). Two of its sources are not in hand, and the large-pipe factor's form is to be checked against them before approval (Open questions). The measurements use `plans/evidence/slip_blends.py`, on a synthetic well and on 992 re-solved samples of the beta2 `sol-2` dataset; no real-well data is used (Measurements).*

## For approval

Each item gives the proposal first; the sections below give the alternatives and the evidence.

1. **The blends.** The five regimes take all of Hasan et al.'s (2010) blends within the regimes, (A-13) and (A-20) to (A-22), which feature 019 left out (its design choice 3), and rule $A_2$ tests annular flow's own void fraction with the blended $C_0$ (SLIP-19 to SLIP-21). In the limit of crisp rules, the five regimes are then Hasan et al.'s model at a point: the void fraction is theirs to within 0.005 on feature 019's closure grid, where it differs by up to 0.28 today (Measurements). The alternative is (A-22) alone (design choice 1).
2. **The large-pipe factor.** The Taylor-bubble rise velocity is multiplied by $\min\big(1, (40/D^\ast)^{0.9}\big)$, with $D^\ast$ the pipe's diameter in Laplace lengths (SLIP-22): Taylor bubbles do not survive in pipes wider than about 40 Laplace lengths (Kataoka and Ishii 1987), and the factor is Bhagwat and Ghajar's (2014). Both sources are to be checked before approval (Open questions). The factor is applied alone, without the $(1 - \alpha)^{0.5}$ of Bhagwat and Ghajar's drift velocity, so that the void fraction stays explicit (design choice 6).
3. **The names:** `SlipModel.blends` and `SlipModel.large_pipe`, two switches (design choice 8).
4. **The default and `v2.0.0`.** Proposed: both become `develop`'s default and part of `v2.0.0` before the final datasets are generated, after a pilot of the generator, the pilot that also measures feature 023's surface tension, `develop`'s default and `v2.0.0`'s since 2026-12-09 (023, Rulings, item 4, and Sign-off). The large-pipe factor needs that tension: with the gas–oil tension alone it cuts the drift in water-rich flow as if the pipe were about twice as wide (design choice 7), so it follows 023's default if that is ever reverted. The alternatives are the blends alone as defaults, with the factor an option, or two options and no change to the datasets.

## Motivation

`develop`'s five regimes take Table 1 of Hasan, Kabir and Sayarpour (2010) as constants for each regime, and smooth the hierarchy's criteria with narrow logistic steps (SLIP-12 to SLIP-15). Hasan et al. do not stop there. After Table 1 they state that "the actual values of $C_0$ used with Eq. (A-7) are modified along the line of Eq. (A-13) to account for smooth transition from one flow regime to another" (p. 47), and give the blends (A-13) and (A-20) to (A-22) (p. 48). Feature 019 left them out, and measured the cost: the void fraction differs from theirs by 0.004 to 0.006 on average and by 0.13 to 0.28 at the annular boundary (`019-five-flow-regimes.md`, design choice 3).

**The annular boundary.** Without (A-22), annular flow's $C_0$ falls from churn or slug flow's 1.15 to 1.2 to 1.0, and its drift velocity from a Taylor bubble's to 0, within a few per cent of $v_{gc}$ (SLIP-13's width). A tubing whose upper part crosses the boundary loses most of its slip there at once. On a synthetic well at a fixed wellhead pressure, the bottomhole pressure falls from 90.9 bar at a liquid rate of 5 kg/s to 45.8 bar at 6.5 kg/s, as the annular share of the tubing grows from 1% to 99%, and rises again past 7 kg/s (Measurements). Hasan et al.'s (A-22) takes annular flow's $C_0$ from 1.15 at $v_{gc}$ to 1.0 over about one $v_{gc}$, and spreads that fall: with the blends it is at most 19 bar per kg/s, against 45, and the curve's lowest point is 51.3 bar, against 44.9. An abrupt change of the holdup with rate is the kind of artefact that a model trained on the datasets would learn as physics.

**The model's own source.** With every blend, the five regimes need not be described as "after Hasan et al., without their blends" but as Hasan et al.'s model, evaluated at a point with smooth rules. Two differences remain, and both are stated: the top-down assignment of regimes (out of scope, as in feature 019) and the friction factor 0.02 in (A-17) (019's design choice 5).

**Wide tubing.** SLIP-5 is the rise velocity of a Taylor bubble, $0.35\sqrt{gD\thinspace(1 - \rho_g/\rho_l)}$, which grows without bound with the diameter. Taylor bubbles are not stable in pipes wider than about 40 Laplace lengths, $D^\ast = D/\sqrt{\sigma/(g\Delta\rho)} > 40$, where the gas rises as cap bubbles and churns instead (Kataoka and Ishii 1987; to be checked, Open questions). On the beta2 `sol-2` wells, 98% of the grid points in slug and churn flow lie above $D^\ast = 40$ with the gas–oil surface tension of PVT-MIX-7, the beta's (median 127), and 59% with feature 023's tension, `develop`'s default since 2026-12-09 (median 47) (Measurements). There the model's drift velocity, and with it the holdup of slow slug flow, is a small pipe's. Bhagwat and Ghajar's (2014) correlation cuts the drift velocity by $(40/D^\ast)^{0.9}$ above that limit (to be checked, Open questions).

## The physics

### Hasan et al.'s blends

Hasan, Kabir and Sayarpour (2010), Appendix (pp. 47–48), for cocurrent upward flow, with $v_{sg}$ the superficial gas velocity:

- **(A-13)**, the rise velocity of slug flow, an average of the small bubbles' (A-8) and the Taylor bubble's (A-9): $\bar v_\infty = v_{\infty b}\big(1 - e^{-0.1 v_{gb}/(v_{sg} - v_{gb})}\big) + v_{\infty T}\thinspace e^{-0.1 v_{gb}/(v_{sg} - v_{gb})}$, with $v_{gb}$ of (A-14). "We use Eq. (A-13) for rise velocity in churn flow as well. Note that Eq. (A-13) is completely empirical in nature."
- **(A-20)**, slug flow's $C_0$ from bubbly flow's $C_{0b}$ to slug flow's $C_{0s}$ with the same weight: "For cocurrent upflow, the parameter values are the same for bubbly and fully developed slug flow; that is, $C_0$ equals 1.2 for cocurrent slug flow." In upward flow it is the identity.
- **(A-21)**, churn flow: $C_0 = 1.2\big(1 - e^{-0.1 v_{ms}/(v_m - v_{ms})}\big) + 1.15\thinspace e^{-0.1 v_{ms}/(v_m - v_{ms})}$.
- **(A-22)**, annular flow: $C_0 = 1.15\big(1 - e^{-0.1 v_{gc}/(v_{sg} - v_{gc})}\big) + 1.0\thinspace e^{-0.1 v_{gc}/(v_{sg} - v_{gc})}$.

Each weight is 0 at its transition and tends to 1 far past it: $e^{-0.1/z}$ with $z = v/v_x - 1$ is 0.37 at $z = 0.1$, 0.61 at 0.2 and 0.90 at 1. The weights are defined only past their transition. Hasan and Kabir (2018, §5.1.4, Eqs. 5.7 to 5.9) give the same three for $C_0$ and state that they "express values of $C_0$ for the entire slug, churn, or annular flow regime, respectively, not just near the transition boundary"; their Eq. 3.28 is (A-13).

**The annular criterion.** Hasan et al. require $v_{sg} > v_{gc}$ (A-19) and, "arbitrarily", "a minimum $f_g$ of 0.7 as an additional requirement for the existence of annular flow" (p. 47). They do not say with which parameters $f_g$ is computed. Feature 019 read it as annular flow's own (its design choice 2), and with annular flow's $C_0 = 1$ and $v_\infty = 0$ that is the no-slip gas fraction, SLIP-13's $\lambda_g > 0.7$. With (A-22), annular flow's $C_0$ is the blend, so the same reading gives $\lambda_g/C_{0a} > 0.7$ (SLIP-21). `plans/evidence/slip_models.py`'s point-wise model, the reference of feature 019's measurements, already evaluates it so.

**The top-down assignment.** Hasan et al. assign the regimes from the wellhead down, so that annular flow cannot exist below a cell where its criteria fail (p. 48, "Computational algorithm"). A closure at a point cannot hold that, as feature 019 found; it stays out of scope.

### The large-pipe factor

TBD after the sources are in hand (Open questions): the form and equation of Bhagwat and Ghajar's factor, $C_3 = \min\big(1, (La/0.025)^{0.9}\big)$ with $La = \sqrt{\sigma/(g\Delta\rho)}/D = 1/D^\ast$, as this draft takes it; the text that justifies it; their database's ranges of diameter and pressure; and Kataoka and Ishii's limit and their drift velocity above it.

- **What the factor does.** It is 1 up to $D^\ast = 40$ and $(40/D^\ast)^{0.9}$ above: 0.54 at $D^\ast = 80$, 0.29 at 160. SLIP-5 grows as $\sqrt D$, so the product falls as $D^{-0.4}$ above the limit.
- **What it does not do.** It does not touch the bubble rise velocity of bubbly and dispersed bubbly flow (SLIP-4), $C_0$, or the rules. It enters wherever SLIP-5 does: the drift velocity of slug and churn flow, and through (A-13) their blend.
- **The surface tension.** $D^\ast \propto \sigma^{-1/2}$, so the factor goes as $\sigma^{0.45}$. The gas–oil tension at any water cut (PVT-MIX-7), `develop`'s default until feature 023, is a few mN/m where the gas–water tension is 30 to 70. With water most of the liquid, the factor would then be evaluated in a pipe that looks about twice as wide in Laplace lengths as it is (Measurements). `develop`'s default is now feature 023's PVT-MIX-11, which takes the water.

## Design choices

1. **All four blends.** *Proposed:* (A-13), (A-21) and (A-22), with (A-20) recorded as the identity in upward flow, so that the closure is the paper's. *Alternatives:*
   - **(A-22) alone**, one expression where the measured effect is: on the closure grid it leaves 0.0001 to 0.0020 in $\alpha$ on average in the crisp limit, and up to 0.095, where all four leave 0.0000 on average and at most 0.005 (Measurements). It is the smaller change, but the five regimes would remain a selection from the paper.
   - **None**, as today.
2. **Rule $A_2$ on annular flow's own void fraction.** *Proposed:* $z_{A2} = \lambda_g/C_{0a} - 0.7$ with the blended $C_{0a}$ (SLIP-21), the reading of feature 019's design choice 2 carried over. Without it, all four blends leave a gap of up to 0.10 to 0.20 in $\alpha$ at the annular boundary in the crisp limit, the gap that design choice 3 measured. $C_{0a}$ depends on $v_{gs}/v_{gc}$ alone, so the rule still depends on the superficial velocities and the fluid only, and the void fraction stays explicit. It changes the rule only below about $1.5\thinspace v_{gc}$, where $C_{0a}$ is above 1.03. *Alternative:* $\lambda_g > 0.7$ as today.
3. **The weights below their transition.** The paper defines $e^{-0.1 v_x/(v - v_x)}$ above $v_x$ only. SLIP-19 floors $v - v_x$ with the smooth max of SMO-1 at $10^{-3} v_x$, where the weight is $e^{-100}$, so that it is 0 below the transition to machine precision, continuous, and defined where $v_x = 0$ (in a horizontal cell $v_{gb} = 0$ and the weight is 1). On the closure grid the floor moves $\alpha$ by at most 0.005 from the crisp point-wise model (Measurements).
4. **(A-13) as printed.** Hasan and Kabir's Field Example 3.1 (2018, §3.4) evaluates the weight of their Eq. 3.28 as $e^{-v_t/v_{sg}}$, $e^{-0.93/2.845}$, not as the printed $e^{-0.1 v_t/(v_{sg} - v_t)}$, and prints $\bar v_\infty$ = 0.89 ft/s and $f_g$ = 0.457. The paper and the book print the same equation, so the spec follows the print: at the example's point it gives 0.957 ft/s and 0.452. The independent check states the difference (Acceptance).
5. **The scale $\kappa_0$ after the blends.** SLIP-18 scales the blended $C_0$, as it scales Table 1's, and the rules use the unscaled $C_{0a}$, so a calibration of $\kappa_0$ does not move the regime map. Every blend lies between two of Table 1's values and every drift velocity between two rise velocities, so $1 \le C_0 \le 1.2$ and $v_\infty \ge 0$ still hold, and with them SLIP-18's bound and the slip law's root in $[0, 1]$. One thing changes: annular flow's $C_0$ is above 1 near $v_{gc}$, so $\kappa_0$ has a lever there, where it has none today (SLIP-18, "Between them").
6. **The factor alone.** *Proposed:* the factor times SLIP-5's Taylor velocity, after SLIP-10's deviation factor. Bhagwat and Ghajar apply it inside their own drift velocity, which also has $(1 - \alpha)^{0.5}$ and their own inclination and viscosity terms (to be checked, Open questions); taking those along would make the drift velocity depend on $\alpha$, and the void fraction implicit, as feature 019 avoided (019, design choice 5). Taking the factor alone is this spec's adaptation, not the source's model. *Alternatives:*
   - **Kataoka and Ishii's drift velocity** for wide pipes, which as this draft understands it levels off above the limit and needs the liquid's viscosity, through a viscosity number, as a new input of the slip law (to be checked, Open questions). Not measured.
   - **No factor.**
7. **The factor and the surface tension.** The factor is evaluated with the model's $\sigma$, whatever PVT-MIX option gives it. With PVT-MIX-7 alone, the factor over-cuts where water is most of the liquid: on the beta2 wells, the median factor at slug and churn points is 0.35 with PVT-MIX-7's tension and 0.86 with feature 023's (Measurements). Hence item 4 of For approval ties the factor's default to 023's, `develop`'s default since 2026-12-09.
8. **Two switches, fields of `SlipModel`.** *Proposed:* `blends: bool` and `large_pipe: bool`, validated as booleans in `__post_init__`, as the classifier's constants are fields (§2.7). `blends` acts on the five regimes only; the fitted classifier has no blends and ignores it, as it ignores `f_ms`. `large_pipe` acts on SLIP-5 in either classifier. *Alternative:* a third value of `regime_model`, `'hasan-blended'`, which would mix the classifier with its parameters, and could not carry the factor.

## Delta

### `specs/model/slip.md`

The next free number is SLIP-19 (SLIP-1 to SLIP-18 are defined; none is retired; no branch or worktree defines more, checked on 2026-12-09).

- **SLIP-19 · Weight of a transition.** Hasan et al.'s (2010) weight of the regime past a transition at the velocity $v_x$:

  $$E(v; v_x) = \exp\left(-\frac{0.1\thinspace v_x}{\mathop{\mathrm{smax}}(v - v_x,\ 10^{-3} v_x)}\right),$$

  with the smooth max of SMO-1. It is $e^{-100}$ or less below $v_x$ and tends to 1 far past it, and it is 1 where $v_x = 0$. Used by SLIP-20.
- **SLIP-20 · Blended parameters of the five regimes.** With `blends`, annular and churn flow's $C_0$ and the drift velocity of slug and churn flow are

  $$C_{0a} = 1.15\thinspace\big(1 - E_a\big) + 1.0\thinspace E_a, \qquad C_{0c} = 1.2\thinspace\big(1 - E_c\big) + 1.15\thinspace E_c, \qquad \bar v_{\infty T} = v_{\infty b}\big(1 - E_s\big) + v_{\infty T} E_s,$$

  with $E_a = E(v_{gs}; v_{gc})$ (A-22), $E_c = E(v_m; v_{ms})$ (A-21) and $E_s = E(v_{gs}; v_{gb})$, $v_{gb} = (1.2 v_{ls} + v_{\infty b})\cos\theta/2.8$ (A-13), with $v_{gc}$ and $v_{ms}$ from SLIP-12, $v_{\infty b}$ from SLIP-4 and $v_{\infty T}$ from SLIP-5 times SLIP-10's factor (and SLIP-22's). SLIP-15 then reads

  $$C_0 = C_{0a}\thinspace p_a + C_{0c}\thinspace p_c + 1.2\thinspace(p_d + p_s + p_b), \qquad v_\infty = v_{\infty b}\thinspace(p_b + p_d) + \bar v_{\infty T}\thinspace(p_s + p_c).$$

  (A-20) gives slug flow 1.2 at both ends in upward flow, so slug flow's 1.2 stands. Without `blends`, $C_{0a} = 1$, $C_{0c} = 1.15$ and $\bar v_{\infty T} = v_{\infty T}$, which is SLIP-15.
- **SLIP-21 · Rule $A_2$ with annular flow's own void fraction.** With `blends`, SLIP-13's margin of $A_2$ is $z_{A2} = \lambda_g/C_{0a} - 0.7$, Hasan et al.'s $f_g > 0.7$ with annular flow's parameters (design choice 2); without, $C_{0a} = 1$ and it is SLIP-13's. SLIP-17's reference hierarchy takes $v_{gs}/(C_{0a} v_m) > 0.7$ in place of $v_{gs}/v_m > 0.7$.
- **SLIP-22 · Large-pipe factor of the Taylor-bubble rise velocity.** With `large_pipe`, SLIP-5's $v_{\infty T}$, times SLIP-10's factor, is multiplied by

  $$F_{LP} = \mathop{\mathrm{smin}}\Big(\big(40/D^\ast\big)^{0.9},\ 1\Big), \qquad D^\ast = D\sqrt{\frac{g\thinspace(\rho_l - \rho_g)}{\sigma}},$$

  with the smooth min of SMO-2, in SLIP-3 and SLIP-15 (SLIP-20). Bhagwat and Ghajar (2014), Eq. TBD; the limit 40 after Kataoka and Ishii (1987).
- **SLIP-15:** its last sentence, "Hasan et al.'s blends within a regime, (A-13) and (A-20) to (A-22), are left out", becomes "With `blends`, SLIP-20 replaces the constants by Hasan et al.'s blends."
- **SLIP-18:** "annular flow, with $C_0 = 1$ in both classifiers, does not move" gains "without `blends`".
- **Interface:** the fields `blends` and `large_pipe` in the paragraph on `develop`'s fields.
- **Options:** two rows, "Hasan et al.'s blends, with rule $A_2$ on annular flow's own void fraction: `blends` | SLIP-19 to SLIP-21, with the five regimes | `develop`'s default and `v2.0.0`, if ruled" and "Large-pipe factor: `large_pipe` | SLIP-22, with either classifier | `develop`'s default and `v2.0.0`, if ruled, with PVT-MIX-11's tension (feature 023)".
- **Open question, the five regimes:** the sentence that the probabilities, $C_0$ and $v_\infty$ depend on the state only through $j_g$, $j_l$ and the fluid gains "with or without the blends and the large-pipe factor".
- **Sources:** Hasan et al. (2010), pp. 47–48, (A-13) and (A-20) to (A-22), "Transition smoothing" and "Computational algorithm", for SLIP-19 to SLIP-21; Hasan and Kabir (2018), §5.1.4 (Eqs. 5.7 to 5.9) and Eq. 3.28; Bhagwat and Ghajar (2014) and Kataoka and Ishii (1987) for SLIP-22.
- **Test vectors:** develop tables for SLIP-19 ($v$, $v_x$ → $E$, with $v$ below, at and past $v_x$, and $v_x = 0$), SLIP-20 and SLIP-21 (the inputs of SLIP-15's table → $C_{0a}$, $C_{0c}$, $\bar v_{\infty T}$, the five probabilities, $C_0$, $v_\infty$, the label), and SLIP-22 ($\rho_g$, $\rho_l$, $\sigma$, $D$ → $D^\ast$, $F_{LP}$, and $v_\infty$ in slug flow, with $D^\ast$ below and above 40). If a default changes, the tables of SLIP-12 to SLIP-18 pin `blends=False, large_pipe=False`, and their values do not change. **Independent checks:** Hasan and Kabir's Field Example 3.1 (§3.4) with `blends`: SLIP-20's $\bar v_{\infty T}$ at the example's point, 0.957 ft/s by the printed equation where the example prints 0.89 (design choice 4); the examples' void fractions compared again, and reported.
- **Coverage:** "SLIP-19 | — | — | vectors", "SLIP-20 | — | — | vectors; property: tests/test_slip.py", "SLIP-21 | — | — | vectors; property: tests/test_slip.py", "SLIP-22 | — | — | vectors; property: tests/test_slip.py".

### `specs/model/validity.md`

The Hasan et al. row's IDs become "SLIP-12 to SLIP-16, SLIP-19 to SLIP-21". A new row, with the v2 sampler's range from the measurement (the table's Sampler column is `develop`'s old sampler's; the row says so):

| Correlation | IDs | Input | Published range | Sampler | Outside | Rule |
|---|---|---|---|---|---|---|
| Large-pipe factor, Bhagwat and Ghajar (2014) | SLIP-22 | $D$, $p$, the fluids | TBD from their database (Open questions) | the v2 sampler (beta2 `sol-2`, 992 samples), at slug and churn points: $D^\ast$ 44 / 127 / 596 (5th / 50th / 95th) with PVT-MIX-7's tension, 25 / 47 / 174 with feature 023's | TBD | Extrapolate |

### Other files

- `specs/model/README.md`: the configuration table's Slip row names SLIP-19 to SLIP-21 under `v2.0.0` if ruled, and SLIP-22 under "Other options in `develop`" or under `v2.0.0`; the independent-checks row of SLIP-12 to SLIP-16 gains SLIP-20 and Field Example 3.1's drift velocity.
- `specs/model/nomenclature.md`: $E$, $C_{0a}$, $C_{0c}$, $\bar v_{\infty T}$, $v_{gb}$ (SLIP-19, SLIP-20); $D^\ast$ and $F_{LP}$ (SLIP-22); the fields `blends` and `large_pipe`.
- `specs/architecture.md`: the `SlipModel` row's options gain "Hasan et al.'s blends (SLIP-19 to SLIP-21)" and "the large-pipe factor (SLIP-22)"; the feature map gains "Hasan et al.'s blends and the large-pipe factor (024) | `slip`".
- `specs/sampling.md`, if `v2.0.0` changes: the mapping table's `slip` row (`V2_SLIP`) and SMP-40's `develop` default name the blends, and the factor if ruled.
- `specs/goals.md`: none. The five regimes stay Hasan et al.'s; the factor is a model option, which needs this spec and Bjarne's approval (Direction for v2).
- `CHANGELOG.md`: two model options (MINOR), and the changed defaults if ruled.

### Code

| Part | Python | Rust |
|---|---|---|
| the weight and the factor | `slip.py`: `hasan_weight(v, v_x)` (`# spec: SLIP-19`) and `large_pipe_factor(rho_g, rho_l, sigma, D)` (`# spec: SLIP-22`), CasADi-symbolic with `ca_max_approx` and `ca_min_approx` | `slip.rs`: the same functions, `// spec:` tags; in `_component` for the vectors |
| the rules | `hasan_probabilities` takes $C_{0a}$ for $z_{A2}$ (SLIP-21) | `hasan_probabilities` the same |
| the parameters | `SlipModel.blends` and `SlipModel.large_pipe`, checked in `__post_init__`; `identify_parameters` applies SLIP-20 and SLIP-22 | `Slip { blends, large_pipe }`; `SlipTerms::new` computes $C_{0a}$, $C_{0c}$ and $\bar v_{\infty T}$ once, as they do not depend on $\alpha$, and `parameters(alpha)` blends them |
| the input | `solvers/rust.py` passes both fields | `lib.rs`: `Well::new` takes both |
| configurations | `configurations.py`: `v1_well` writes `blends=False, large_pipe=False` out, and `check` compares `v1.0.0`'s slip with that model, not with `SlipModel(regime_model='fitted')`, whose defaults may change; `V2_SLIP` as ruled (For approval, item 4) | – |
| tests | `tests/test_slip.py`, `tests/test_configurations.py`, `tests/backend_cases.py`, `tests/test_spec_vectors.py` (Acceptance) | a test well with `blends` and `large_pipe` in `input.rs`'s `all()` |

No smoothing beyond SMO-1 and SMO-2, no new solver machinery, and no new input: every new term depends on $v_{gs}$, $v_{ls}$, the fluid's $\rho_g$, $\rho_l$ and $\sigma$, $D$ and $\cos\theta$.

## Off in the `v1.0.0` configuration

`v1_well` uses the fitted classifier, which has no blends, and writes `blends=False, large_pipe=False` out, so that a changed default cannot reach it; `configurations.check(wp, 'v1.0.0')` compares with that model, so it flags either switch on. Nothing changes there: the row vectors of `vectors/v1_rows.json`, both verifier reports and every develop vector of the existing IDs stay as they are, the latter pinned if a default changes.

## Measurements

`plans/evidence/slip_blends.py`, on `develop` at `8bf5203` (the Rust core current with it), 2026-12-09, before feature 023 was merged; run again on `develop` after the merge, at `b6a69a9`, with the same results (`plans/evidence/README.md`). No model code is changed: `Blended`, a subclass of `SlipModel` in the script, is the prototype of SLIP-19 to SLIP-22 for the CasADi backend, with a switch per change; its defaults reproduce `develop`'s void fraction at the re-solved states to $1.4\cdot10^{-15}$.

**The closure grid** (`grid`; feature 019's grid: 60 × 60 superficial velocities, $v_{gs}$ 0.02 to 30 m/s and $v_{ls}$ 0.01 to 5 m/s, two fluid states, three inclinations). $\lvert\Delta\alpha\rvert$ from Hasan et al.'s model evaluated point by point (`slip_models.hasan_alpha`, $f = 0.02$ in (A-17)), as mean / max over the 3600 points, ranges over the six cases; "crisp" is $w = 10^{-5}$ with no floor on $\lambda_g$:

| Closure | $w = 0.02$: mean | max | crisp: mean | max |
|---|---|---|---|---|
| `develop` | 0.0045 to 0.0071 | 0.105 to 0.215 | 0.0042 to 0.0064 | 0.129 to 0.283 |
| (A-22), with SLIP-21 | 0.0011 to 0.0044 | 0.055 to 0.133 | 0.0001 to 0.0020 | 0.020 to 0.095 |
| all four blends, $A_2$ on $\lambda_g$ | 0.0009 to 0.0021 | 0.056 to 0.145 | 0.0002 to 0.0006 | 0.101 to 0.198 |
| **all four blends, with SLIP-21 (proposed)** | **0.0009 to 0.0021** | **0.055 to 0.133** | **0.0000** | **0.000 to 0.005** |
| the proposal with the large-pipe factor, vertical and 45° | 0.0175 to 0.0246 | 0.101 to 0.121 | 0.0163 to 0.0238 | 0.101 to 0.121 |

The proposal's crisp limit is Hasan et al.'s model; at $w = 0.02$ what remains is the rules' smoothing, which feature 019 measured at 0.001 to 0.004 on average against the crisp tree (its design choice 7). With the factor, the void fraction is no longer theirs: $D^\ast$ is 78 and 71 at the grid's two states (factor 0.55 and 0.59). In a horizontal cell SLIP-10 makes the Taylor velocity 0, and the factor changes nothing.

**A synthetic well** (`tpr`; `WellProperties`' defaults: vertical, 2000 m of 155.4 mm tubing at 45 µm, a 34.8 °API black oil with a gas–oil ratio of 200 Sm³/Sm³ and no water; `FixedFlowRate`; the bottomhole pressure whose march gives a wellhead pressure of 20 bar, by bisection to 0.01 bar, on the CasADi backend; 24 rates from 0.25 to 25 kg/s, a selection here). Bottomhole pressure in bar, and in brackets the share of the grid points labelled annular (SLIP-16):

| Liquid rate (kg/s) | 1 | 4 | 5 | 5.5 | 6 | 6.5 | 7 | 8 | 10 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|
| `develop` | 132.3 (0) | 96.0 (0) | 90.9 (0.01) | 72.3 (0.35) | 55.0 (0.71) | 45.8 (0.99) | 44.9 (1) | 45.7 (1) | 47.6 (1) | 53.7 (1) |
| the blends | 130.0 (0) | 95.7 (0) | 91.4 (0.01) | 85.1 (0.17) | 75.6 (0.40) | 66.6 (0.63) | 59.4 (0.82) | 52.4 (1) | 51.3 (1) | 55.7 (1) |
| the large-pipe factor | 112.3 | 83.9 | 80.8 | 65.9 | 52.5 | 45.5 | 44.9 | 45.7 | 47.6 | 53.7 |
| both | 112.3 | 83.9 | 81.6 | 77.5 | 70.6 | 63.8 | 58.1 | 52.3 | 51.3 | 55.7 |

- **The dip.** With `develop` the annular boundary sweeps the tubing between 5 and 6.5 kg/s, and the bottomhole pressure falls 45 bar, at most 45.4 bar per kg/s (5.25 to 5.5 kg/s); the curve's lowest point, 44.9 bar at 7 kg/s, lies below the friction branch it then rises along. With the blends the boundary sweeps the tubing over 5 to 8 kg/s, the steepest fall is 19.4 bar per kg/s, and the curve has a smooth minimum of 51.3 bar at 9 to 10 kg/s. With the factor as well, 14.2 bar per kg/s.
- **Slow slug flow.** The large-pipe factor lowers the bottomhole pressure by 3.3 to 20 bar below 5 kg/s, where the tubing is in bubbly and slug flow; it changes nothing in annular flow, above 7 kg/s.
- **Annular flow.** Where the whole tubing is annular, from 8 kg/s, the blends leave 6.7 bar more at 8 kg/s, falling to 1.4 bar at 25 kg/s: (A-22)'s $C_{0a}$ is above 1 where $v_{gs}$ is within about one $v_{gc}$ of the boundary.

**The beta2 wells** (`run`, `report`; 200 wells of each fluid class of the beta2 `sol-2` dataset and its 192 dry-gas wells, one random slot each (seed 0): the 992 samples of feature 023's measurement, re-solved on the Rust core with `develop`'s model and the beta's tension, PVT-MIX-7, in 48 s on four processes, every one to its stored PBH exactly). The shares weighted by the dataset's classes (54.5% black oil, 15.0% volatile oil, 14.5% condensate, 14.1% wet gas, 1.9% dry gas):

- **Regimes along the wells:** annular 42.7% of the grid points, slug 24.9%, bubbly 21.8%, dispersed bubbly 9.3%, churn 1.3%.
- **Slug and churn flow** (19,294 points): $D^\ast$ above 40 at 97.5%, with PVT-MIX-7's tension. By class, the median $D^\ast$ is 71 in the black oils and 154 to 183 in the other classes, and the median factor 0.60 and 0.25 to 0.30. With feature 023's tension (0.055 N/m weighted by the in-situ water fraction): 57.5% above 40, median $D^\ast$ 47, median factor 0.86, and 1.00 in the wet and dry gases.

**At the operating points' states.** Each variant evaluated at the same superficial velocities as `develop`'s operating point, and the change of each sample's gravity loss in the tubing ($g\cos\theta\thinspace\Delta\text{MD}$ times the cell's mean mixture density). This is a first-order estimate: no sample is solved again with a variant (Acceptance, item 7). The tubing's gravity loss is 3.7 / 65.6 / 310.5 bar (5th / 50th / 95th). Change from `develop` with PVT-MIX-7's tension, per sample, in bar; the rows with feature 023's tension are the changes from the beta's samples to `develop`'s default since 2026-12-09, and with the proposal:

| Variant | tension | 5th / 50th / 95th, unweighted | mean, weighted | beyond 1 bar, weighted |
|---|---|---|---|---|
| the blends (proposed) | PVT-MIX-7 | −0.96 / +0.37 / +6.49 | +0.92 | 32% |
| the large-pipe factor | PVT-MIX-7 | −10.07 / 0.00 / 0.00 | −2.40 | 37% |
| both | PVT-MIX-7 | −9.51 / +0.19 / +5.97 | −1.26 | 48% |
| `develop` | feature 023's | 0.00 / 0.00 / +13.19 | +1.67 | 16% |
| the blends | feature 023's | −0.48 / +0.89 / +25.09 | +2.97 | 44% |
| the large-pipe factor | feature 023's | −3.40 / 0.00 / +12.40 | +0.81 | 31% |
| both | feature 023's | −2.96 / +0.71 / +21.09 | +2.17 | 50% |

- **The blends make the tubing heavier,** most in gas wells (mean +1.6 to +1.8 bar in the wet and dry gases with PVT-MIX-7's tension), mainly because (A-22) gives annular flow up to 1.15 in $C_0$ near $v_{gc}$, and SLIP-21 moves the annular boundary a little up in gas fraction. A water-producing gas well near loading may then lose its operating point, as with feature 023 (Acceptance, item 7).
- **The large-pipe factor makes slow slug flow lighter**, by 10 bar or more in one sample in twenty; with feature 023's tension its mean effect falls from −2.4 to about −0.9 bar.
- **Together with feature 023**, the two changes add +0.5 bar on average to 023's +1.7.

## Acceptance

1. **The `v1.0.0` configuration** is unchanged: the row vectors, and both verifier candidates pass (`AGENTS.md`, The verifier).
2. **Vectors.** Develop tables for SLIP-19 to SLIP-22 from `specs/tools/make_develop_vectors.py`, checked in both backends by `tests/test_spec_vectors.py` (`RUST_ADAPTERS`). If a default changes, the tables of SLIP-12 to SLIP-18 pin the old options, and their values do not change; `vectors/v2_rows.json` is regenerated if `v2.0.0` changes.
3. **`tests/test_slip.py`.** $E$ is in $[0, 1]$, at most $e^{-100}$ below $v_x$ and 1 at $v_x = 0$; with `blends`, $1 \le C_0 \le 1.2$ and $v_\infty \ge 0$ for every input; the parameters do not depend on $\alpha$ at fixed superficial velocities, with either switch; without `blends` and `large_pipe` the closure equals today's exactly; with `blends` and $w \to 0$ the void fraction equals Hasan et al.'s point-wise model on the closure grid within 0.005 (the evidence script's `grid`); $F_{LP}$ is 1 within SMO-2's offset below $D^\ast = 40$, and $(40/D^\ast)^{0.9}$ above; every function evaluates on CasADi symbols to its float value.
4. **`tests/test_worked_examples.py`.** Field Example 3.1 with `blends`: SLIP-20's $\bar v_{\infty T}$ by the printed (A-13), with the example's 0.89 ft/s recorded as its own (design choice 4).
5. **`tests/test_configurations.py`.** Either switch on fails `v1.0.0`, and `v1_well` passes whatever the defaults; `v2.0.0` and `develop` as ruled.
6. **The backend comparison** (`tests/backend_cases.py`): feature `024` in `FEATURES` and `features()`; overlays `blends` and `large pipe`; matrix entries; comparison-set groups. The rows agree at the same states in every configuration. `cargo test --no-default-features`, with a test well with both switches in `input.rs`'s `all()`.
7. **The measurement again, through the options.** `slip_blends.py` gains a `resolve` that solves the 992 samples with `blends`, with `large_pipe`, and with both, on both backends, with the beta's tension, `'oil'` (PVT-MIX-7), and with `'mixed'` (PVT-MIX-11), `develop`'s default since feature 023: the operating points found and lost, the change of PBH and of the rates, and the median solve time. The synthetic well's curve again on the Rust core.
8. **If a default changes:** a pilot of the generator (`sol-2` and `nsol-2`) against D-162's thresholds, before the final run.
9. **The suites and lint:** the full test suite, `uv run ruff check`, `uv run ruff format --check`.

No solver routine or path is added, so principle 7 asks for no timing beyond the median solve time of item 7.

## Out of scope

- **The top-down assignment of regimes** (Hasan et al. 2010, p. 48), as in feature 019.
- **Countercurrent and downward flow,** where (A-20) is not the identity and Table 1's other columns apply.
- **Bhagwat and Ghajar's closure as a whole,** with its $C_0$ and the $(1 - \alpha)^{0.5}$ of its drift velocity, and Shi et al.'s (2005): closures without a regime map, a feature of their own if ever.
- **Kataoka and Ishii's wide-pipe drift velocity** (design choice 6).
- **Blends in the fitted classifier,** which has no rules to blend at.
- **A calibration parameter on the drift velocity,** beside $\kappa_0$.
- **Oil–water slip,** (A-23) to (A-27): a non-goal (`specs/goals.md`).

## Open questions

- **The large-pipe factor's sources.** Bhagwat and Ghajar (2014) and Kataoka and Ishii (1987) are not in hand: the form and equation number of the factor, its justification, the database's ranges of diameter and pressure (validity), and the limit of 40 are to be checked against them before approval. Bjarne obtains them. Without them, SLIP-22 rests on a form not checked against its source.
- **Feature 023.** Resolved on 2026-12-09: merged into `develop` (PR #64), with `'mixed'` `develop`'s default and `v2.0.0`'s. This draft's measurements take 023's tension from its rule, at the states re-solved with PVT-MIX-7, the beta's tension; `slip_blends.py`'s `run` sets the fluid back to `'oil'` since the merge, and reproduces them (Measurements). The re-solve of Acceptance, item 7, runs on `develop` with 023 merged.
- **The blends' cost in gas wells.** The first-order estimate makes gas wells heavier near the annular boundary, and 023's tension does too (it loses 2.9% of the beta2 samples, weighted by class). The re-solve of Acceptance, item 7, measures how many more operating points the blends cost, before the defaults are ruled.

## Sources

- Hasan, A. R., Kabir, C. S. and Sayarpour, M. (2010), "Simplified two-phase flow modeling in wellbores", *Journal of Petroleum Science and Engineering* 72, 42–49: pp. 47–48, Eqs. (A-13), (A-14), (A-19) to (A-22), "Transition smoothing" and "Computational algorithm".
- Hasan, A. R. and Kabir, C. S. (2018), *Fluid flow and heat transfer in wellbores*, 2nd ed., Society of Petroleum Engineers: §5.1.4, Eqs. 5.7 to 5.9; Eq. 3.28 and Field Example 3.1 (§3.4).
- Bhagwat, S. M. and Ghajar, A. J. (2014), "A flow pattern independent drift flux model based void fraction correlation for a wide range of gas–liquid two phase flow", *International Journal of Multiphase Flow* 59, 186–205: not in hand (Open questions).
- Kataoka, I. and Ishii, M. (1987), "Drift flux model for large diameter pipe and new correlation for pool void fraction", *International Journal of Heat and Mass Transfer* 30(9), 1927–1939: not in hand (Open questions).
- Feature specs `019-five-flow-regimes.md` (design choices 2, 3, 5 and 7), `020-profile-scale.md` and `023-water-surface-tension.md` (approved, implemented and signed off on 2026-12-09; merged in PR #64).
