# 024 · Hasan et al.'s blends, and a large-pipe Taylor-bubble velocity

*Feature spec, draft of 2026-12-09. Status: on 2026-12-09, after this draft's update with Bhagwat and Ghajar's paper, Bjarne asked for the feature to be implemented and the generator's pilot run before his approval; the proposals were implemented as drafted, and the pilot was run the same day, against a run from `develop` with the same seeds: D-162's thresholds hold (Measurements). Approved and signed off by Bjarne on 2026-12-10, as drafted and implemented: all four blends, (A-22) as printed, and the large-pipe factor with its floor and the limit 40, both `develop`'s default and `v2.0.0`'s (Rulings, Sign-off). Bhagwat and Ghajar (2014) is in hand: the large-pipe factor is their Eq. (18), and this spec floors it so that a Taylor bubble does not rise slower than a small bubble (design choice 9). Kataoka and Ishii (1987) is not in hand (Open questions). The measurements use `plans/evidence/slip_blends.py`, on a synthetic well, on 992 re-solved samples of the beta2 `sol-2` dataset and on the generator's pilot; no real-well data is used (Measurements).*

## Rulings

Bjarne ruled on 2026-12-10, after the implementation and the generator's pilot, choosing the proposal on each item; the sections below give the alternatives and the evidence.

1. **The blends.** The five regimes take all of Hasan et al.'s (2010) blends within the regimes, (A-13) and (A-20) to (A-22), as printed, which feature 019 left out (its design choice 3), and rule $A_2$ tests annular flow's own void fraction with the blended $C_0$ (SLIP-19 to SLIP-21). With them come design choices 2 to 5: rule $A_2$ on the blended $C_{0a}$, the weights' floor below their transition, (A-13) as printed where Hasan and Kabir's Field Example 3.1 evaluates it otherwise, and $\kappa_0$ scaling the blended $C_0$. In the limit of crisp rules, the five regimes are then Hasan et al.'s model at a point: the void fraction is theirs to within 0.005 on feature 019's closure grid, where it differed by up to 0.28 (Measurements). The ruling takes (A-22)'s cost in gas wells near loading, measured through the options and in the generator's pilot (Open questions). Not chosen: the blends without (A-22), which keeps most of the annular boundary's dip; (A-22) with $C_{0a}$ taken to 1 as the liquid vanishes, which would need a source, a design of its own and another pilot; no blends (design choice 1).
2. **The large-pipe factor.** The Taylor-bubble rise velocity is multiplied by Bhagwat and Ghajar's (2014) $\min\big(1, (40/D^\ast)^{0.9}\big)$, their Eq. (18), with $D^\ast$ the pipe's diameter in Laplace lengths, floored so that the Taylor velocity does not fall below the bubble rise velocity, as it would above $D^\ast \approx 101$ (SLIP-22, design choice 9). A Taylor bubble cannot exist in a pipe wider than about 40 Laplace lengths (Bhagwat and Ghajar, after Kataoka and Ishii 1987). The limit is Bhagwat and Ghajar's 40, at which their equation was fitted and checked, not the 30 of Ishii et al.'s (2007) restatement of Kataoka and Ishii (Open questions). The factor is applied alone, without the $(1 - \alpha)^{0.5}$ of Bhagwat and Ghajar's drift velocity, so that the void fraction stays explicit (design choice 6). Not chosen: the factor as printed, without the floor; the exponent 0.5, with which the drift velocity stays constant above the limit; no factor (design choice 9).
3. **The names:** `SlipModel.blends` and `SlipModel.large_pipe`, two switches (design choice 8). Not chosen: a third value of `regime_model`, which could not carry the factor.
4. **The default and `v2.0.0`.** Both are `develop`'s default and part of `v2.0.0`, with `vectors/v2_rows.json` regenerated, and the final datasets are generated with them: the generator's pilot holds D-162's thresholds (Measurements). `v1.0.0` has both off (`configurations.V1_SLIP`). The large-pipe factor needs feature 023's surface tension, `develop`'s default and `v2.0.0`'s since 2026-12-09: with the gas–oil tension alone it cuts the drift in water-rich flow as if the pipe were about twice as wide (design choice 7), so it follows 023's default if that is ever reverted. Not chosen: the blends alone as defaults, with the factor an option; two options and no change to the datasets.

## Motivation

`develop`'s five regimes take Table 1 of Hasan, Kabir and Sayarpour (2010) as constants for each regime, and smooth the hierarchy's criteria with narrow logistic steps (SLIP-12 to SLIP-15). Hasan et al. do not stop there. After Table 1 they state that "the actual values of $C_0$ used with Eq. (A-7) are modified along the line of Eq. (A-13) to account for smooth transition from one flow regime to another" (p. 47), and give the blends (A-13) and (A-20) to (A-22) (p. 48). Feature 019 left them out, and measured the cost: the void fraction differs from theirs by 0.004 to 0.006 on average and by 0.13 to 0.28 at the annular boundary (`019-five-flow-regimes.md`, design choice 3).

**The annular boundary.** Without (A-22), annular flow's $C_0$ falls from churn or slug flow's 1.15 to 1.2 to 1.0, and its drift velocity from a Taylor bubble's to 0, within a few per cent of $v_{gc}$ (SLIP-13's width). A tubing whose upper part crosses the boundary loses most of its slip there at once. On a synthetic well at a fixed wellhead pressure, the bottomhole pressure falls from 90.9 bar at a liquid rate of 5 kg/s to 45.8 bar at 6.5 kg/s, as the annular share of the tubing grows from 1% to 99%, and rises again past 7 kg/s (Measurements). Hasan et al.'s (A-22) takes annular flow's $C_0$ from 1.15 at $v_{gc}$ to 1.0 over about one $v_{gc}$, and spreads that fall: with the blends it is at most 19 bar per kg/s, against 45, and the curve's lowest point is 51.3 bar, against 44.9. An abrupt change of the holdup with rate is the kind of artefact that a model trained on the datasets would learn as physics.

**The model's own source.** With every blend, the five regimes need not be described as "after Hasan et al., without their blends" but as Hasan et al.'s model, evaluated at a point with smooth rules. Two differences remain, and both are stated: the top-down assignment of regimes (out of scope, as in feature 019) and the friction factor 0.02 in (A-17) (019's design choice 5).

**Wide tubing.** SLIP-5 is the rise velocity of a Taylor bubble, $0.35\sqrt{gD\thinspace(1 - \rho_g/\rho_l)}$, which grows without bound with the diameter. Taylor bubbles are not stable in pipes wider than about 40 Laplace lengths, $D^\ast = D/\sqrt{\sigma/(g\Delta\rho)} > 40$, where the gas rises as cap bubbles and churns instead (Bhagwat and Ghajar 2014, p. 195, after Kataoka and Ishii 1987). On the beta2 `sol-2` wells, 98% of the grid points in slug and churn flow lie above $D^\ast = 40$ with the gas–oil surface tension of PVT-MIX-7, the beta's (median 127), and 59% with feature 023's tension, `develop`'s default since 2026-12-09 (median 47) (Measurements). There the model's drift velocity, and with it the holdup of slow slug flow, is a small pipe's. Bhagwat and Ghajar's (2014) correlation cuts the drift velocity by $(40/D^\ast)^{0.9}$ above that limit, their Eq. (18).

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

Bhagwat and Ghajar (2014, p. 195) give the drift velocity of their flow-pattern-independent closure as

$$U_{gm} = (0.35\sin\theta + 0.45\cos\theta)\sqrt{\frac{gD_h(\rho_l - \rho_g)}{\rho_l}}\thinspace(1 - \alpha)^{0.5}\thinspace C_2 C_3 C_4 \qquad \text{(16)},$$

with $\theta$ from the horizontal, $C_2$ a factor for liquids more viscous than 10 mPa s (17), $C_4 = -1$ in some downward flow and 1 otherwise (19, 20), and the large-pipe factor

$$C_3 = (La/0.025)^{0.9} \text{ for } La < 0.025, \qquad C_3 = 1 \text{ otherwise} \qquad \text{(18)},$$

with $La = \sqrt{\sigma/(g\Delta\rho)}/D_h$, "essentially the inverse of the non-dimensional hydraulic pipe diameter defined by Kataoka and Ishii (1987)". So $C_3 = \min\big(1, (40/D^\ast)^{0.9}\big)$, the form this draft took.

- **Their reason** (p. 195): Kataoka and Ishii (1987) "argued that when the pipe diameter is too large there is negligible effect of pipe wall induced drag on the motion of the gas phase (bubbles) and hence the drift velocity", and found that for $D_h^\ast$ "larger than 40, a typical gas slug cannot exist since for such a large pipe diameter, the gas bubbles tend to grow in a lateral direction"; "consequently, the drift velocity remains virtually independent of the pipe diameter when $D_h^\ast \ge 40$." The exponent 0.9 is not derived: $C_3$ is introduced as "a correction factor" (p. 196).
- **The exponent and the reason differ.** A drift velocity independent of the diameter above the limit is $(40/D^\ast)^{0.5}$ times SLIP-5, which grows as $\sqrt D$; with 0.9 it falls as $D^{-0.4}$. In a vertical pipe SLIP-5 is $0.229\sqrt{D^\ast}$ times the bubble rise velocity of SLIP-4, so with the factor it is $6.33\thinspace D^{\ast\thinspace -0.4}$ times it, and below it above $D^\ast = 101$: there slug and churn flow drift slower than bubbly flow.
- **Kataoka and Ishii's limit** is 30 in their correlation as Ishii et al. (2007, p. 40, Eqs. 3-7 to 3-9) restate it: the drift velocity grows as $D_H^{\ast\thinspace 0.809}$ up to $D_H^\ast = 30$ and does not depend on the diameter above it, where it is $0.92(\rho_g/\rho_l)^{-0.157}(g\sigma\Delta\rho/\rho_l^2)^{1/4}$ for a viscosity number above $2.25\cdot10^{-3}$: 1.2 to 1.3 times $(g\sigma\Delta\rho/\rho_l^2)^{1/4}$ at $\rho_g/\rho_l$ of 0.1 to 0.2, where SLIP-4 is 1.53 times it. Hibiki and Ishii (2003) take churn flow's drift velocity in large pipes as a bubble's, $\sqrt 2\thinspace(g\sigma\Delta\rho/\rho_l^2)^{1/4}$ (Ishii et al. 2007, Table 3.1, p. 44). The 1987 paper is not in hand (Open questions).
- **Their data** (p. 187; p. 204): 8255 void fractions from more than 60 sources, air–water, natural gas–water and argon–water (4277), refrigerants (1110), steam–water (570), air–oil with liquid viscosities of 0.005 to 0.6 Pa s (567) and others (1731); inclinations from −90° to 90°, hydraulic diameters from 0.5 to 305 mm and pressures from 0.1 to 18.1 MPa, with few data at very high pressure. The factor was checked on its own (pp. 203–204, Fig. 12) on the data with $La < 0.025$: pipes of 0.067 to 0.305 m, vertical upward flow, air–water and one air–oil set ($La = 0.022$, $D^\ast = 45$), within ±20%. For air–water near atmospheric pressure, 0.305 m is $D^\ast \approx 110$.

- **What the factor does.** It is 1 up to $D^\ast = 40$ and $(40/D^\ast)^{0.9}$ above: 0.54 at $D^\ast = 80$, 0.29 at 160. SLIP-5 grows as $\sqrt D$, so the product falls as $D^{-0.4}$ above the limit. With the floor of design choice 9 it is $1.53/(0.35\sqrt{D^\ast})$ above $D^\ast = 101$, 0.35 at 160, and the Taylor velocity in a vertical pipe stays at SLIP-4's.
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
6. **The factor alone.** *Proposed:* the factor times SLIP-5's Taylor velocity, after SLIP-10's deviation factor. Bhagwat and Ghajar apply it inside their own drift velocity, which also has $(1 - \alpha)^{0.5}$, their own inclination term $0.35\sin\theta + 0.45\cos\theta$ and a viscosity factor (their Eq. 16, The physics); taking those along would make the drift velocity depend on $\alpha$, and the void fraction implicit, as feature 019 avoided (019, design choice 5). Taking the factor alone is this spec's adaptation, not the source's model. *Alternatives:*
   - **Kataoka and Ishii's drift velocity** for wide pipes, which levels off above $D_H^\ast = 30$ and needs the liquid's viscosity, through a viscosity number, as a new input of the slip law (Ishii et al. 2007, Eqs. 3-8 and 3-9). Not measured.
   - **No factor.**
7. **The factor and the surface tension.** The factor is evaluated with the model's $\sigma$, whatever PVT-MIX option gives it. With PVT-MIX-7 alone, the factor over-cuts where water is most of the liquid: on the beta2 wells, the median factor at slug and churn points is 0.35 with PVT-MIX-7's tension and 0.86 with feature 023's, 0.39 and 0.86 with the floor of design choice 9 (Measurements). Hence item 4 of the Rulings ties the factor's default to 023's, `develop`'s default since 2026-12-09.
8. **Two switches, fields of `SlipModel`.** *Proposed:* `blends: bool` and `large_pipe: bool`, validated as booleans in `__post_init__`, as the classifier's constants are fields (§2.7). `blends` acts on the five regimes only; the fitted classifier has no blends and ignores it, as it ignores `f_ms`. `large_pipe` acts on SLIP-5 in either classifier. *Alternative:* a third value of `regime_model`, `'hasan-blended'`, which would mix the classifier with its parameters, and could not carry the factor.
9. **Above $D^\ast \approx 101$.** With the exponent 0.9, the factored Taylor velocity is $6.33\thinspace D^{\ast\thinspace -0.4}$ times the bubble rise velocity of SLIP-4 in a vertical pipe, and below it above $D^\ast = 101$: slug and churn flow would drift slower than bubbly flow, and the slower the wider the pipe. Bhagwat and Ghajar checked the factor up to about $D^\ast = 110$, and their own reason for it has the drift velocity level off, not fall (The physics). *Proposed:* the factor floored at $1.53/(0.35\sqrt{D^\ast})$, the ratio of SLIP-4 to SLIP-5 in a vertical pipe, so that the Taylor velocity is never below the bubble's. Above the limit, Kataoka and Ishii's and Hibiki and Ishii's drift velocities are of the bubble's size (The physics). The floor leaves the factor as printed up to $D^\ast = 101$, so nothing changes where Bhagwat and Ghajar checked it, and with feature 023's tension it acts at 13.9% of the slug and churn points (Measurements). It is this spec's addition, not the source's. *Alternatives:*
   - **The factor as printed.** It differs from the proposal only above $D^\ast = 101$: in the mean change of the gravity loss, by 0.02 bar with feature 023's tension and 0.22 bar with PVT-MIX-7's (Measurements).
   - **The exponent 0.5,** $(40/D^\ast)^{0.5}$: the drift velocity constant above the limit, as the source's reason has it, at $2.21\thinspace(g\sigma\Delta\rho/\rho_l^2)^{1/4}$, 1.45 times SLIP-4's and above Kataoka and Ishii's 1.2 to 1.3 at the wells' density ratios. It cuts less than the factor at every $D^\ast$ above the limit: with feature 023's tension, the mean gravity loss falls by 0.53 bar in place of 0.84 (Measurements).

## Delta

### `specs/model/slip.md`

The next free number is SLIP-19 (SLIP-1 to SLIP-18 are defined; none is retired; no branch or worktree defines more, checked on 2026-12-09).

- **SLIP-19 · Weight of a transition.** Hasan et al.'s (2010) weight of the regime past a transition at the velocity $v_x$:

  $$E(v; v_x) = \exp\left(-\frac{0.1\thinspace v_x}{\mathop{\mathrm{smax}}(v - v_x,\ 10^{-3} v_x)}\right),$$

  with the smooth max of SMO-1. It is close to 0 below $v_x$, at most $\exp\big(-0.1 v_x/(10^{-3} v_x + \sqrt\epsilon/2)\big)$ with SMO-1's offset, tends to 1 far past it, and is 1 where $v_x = 0$. Used by SLIP-20. (As implemented: the draft said $e^{-100}$ or less below $v_x$, which SMO-1's offset does not give within about 1 mm/s of $v_x$.)
- **SLIP-20 · Blended parameters of the five regimes.** With `blends`, annular and churn flow's $C_0$ and the drift velocity of slug and churn flow are

  $$C_{0a} = 1.15\thinspace\big(1 - E_a\big) + 1.0\thinspace E_a, \qquad C_{0c} = 1.2\thinspace\big(1 - E_c\big) + 1.15\thinspace E_c, \qquad \bar v_{\infty T} = v_{\infty b}\big(1 - E_s\big) + v_{\infty T} E_s,$$

  with $E_a = E(v_{gs}; v_{gc})$ (A-22), $E_c = E(v_m; v_{ms})$ (A-21) and $E_s = E(v_{gs}; v_{gb})$, $v_{gb} = (1.2 v_{ls} + v_{\infty b})\cos\theta/2.8$ (A-13), with $v_{gc}$ and $v_{ms}$ from SLIP-12, $v_{\infty b}$ from SLIP-4 and $v_{\infty T}$ from SLIP-5 times SLIP-10's factor (and SLIP-22's). SLIP-15 then reads

  $$C_0 = C_{0a}\thinspace p_a + C_{0c}\thinspace p_c + 1.2\thinspace(p_d + p_s + p_b), \qquad v_\infty = v_{\infty b}\thinspace(p_b + p_d) + \bar v_{\infty T}\thinspace(p_s + p_c).$$

  (A-20) gives slug flow 1.2 at both ends in upward flow, so slug flow's 1.2 stands. Without `blends`, $C_{0a} = 1$, $C_{0c} = 1.15$ and $\bar v_{\infty T} = v_{\infty T}$, which is SLIP-15.
- **SLIP-21 · Rule $A_2$ with annular flow's own void fraction.** With `blends`, SLIP-13's margin of $A_2$ is $z_{A2} = \lambda_g/C_{0a} - 0.7$, Hasan et al.'s $f_g > 0.7$ with annular flow's parameters (design choice 2); without, $C_{0a} = 1$ and it is SLIP-13's. SLIP-17's reference hierarchy takes $v_{gs}/(C_{0a} v_m) > 0.7$ in place of $v_{gs}/v_m > 0.7$.
- **SLIP-22 · Large-pipe factor of the Taylor-bubble rise velocity.** With `large_pipe`, SLIP-5's $v_{\infty T}$, times SLIP-10's factor, is multiplied by

  $$F_{LP} = \mathop{\mathrm{smin}}\Big(\mathop{\mathrm{smax}}\Big(\big(40/D^\ast\big)^{0.9},\ \frac{1.53}{0.35\sqrt{D^\ast}}\Big),\ 1\Big), \qquad D^\ast = D\sqrt{\frac{g\thinspace(\rho_l - \rho_g)}{\sigma}},$$

  with the smooth max of SMO-1 and the smooth min of SMO-2, in SLIP-3 and SLIP-15 (SLIP-20). The first term is Bhagwat and Ghajar's (2014) $C_3$, their Eq. (18) with $La = 1/D^\ast$, the limit 40 after Kataoka and Ishii (1987). The second is the ratio of SLIP-4 to SLIP-5 in a vertical pipe, a floor that takes over above $D^\ast = 101$, so that the Taylor velocity is not below the bubble's (design choice 9).
- **SLIP-15:** its last sentence, "Hasan et al.'s blends within a regime, (A-13) and (A-20) to (A-22), are left out", becomes "With `blends`, SLIP-20 replaces the constants by Hasan et al.'s blends."
- **SLIP-18:** "annular flow, with $C_0 = 1$ in both classifiers, does not move" gains "without `blends`".
- **Interface:** the fields `blends` and `large_pipe` in the paragraph on `develop`'s fields.
- **Options:** two rows, "Hasan et al.'s blends, with rule $A_2$ on annular flow's own void fraction: `blends` | SLIP-19 to SLIP-21, with the five regimes | `develop`'s default and `v2.0.0`, if ruled" and "Large-pipe factor: `large_pipe` | SLIP-22, with either classifier | `develop`'s default and `v2.0.0`, if ruled, with PVT-MIX-11's tension (feature 023)".
- **Open question, the five regimes:** the sentence that the probabilities, $C_0$ and $v_\infty$ depend on the state only through $j_g$, $j_l$ and the fluid gains "with or without the blends and the large-pipe factor".
- **Sources:** Hasan et al. (2010), pp. 47–48, (A-13) and (A-20) to (A-22), "Transition smoothing" and "Computational algorithm", for SLIP-19 to SLIP-21; Hasan and Kabir (2018), §5.1.4 (Eqs. 5.7 to 5.9) and Eq. 3.28; Bhagwat and Ghajar (2014), Eqs. (16) and (18), with Kataoka and Ishii (1987) and Ishii et al. (2007), for SLIP-22.
- **Test vectors:** develop tables for SLIP-19 ($v$, $v_x$ → $E$, with $v$ below, at and past $v_x$, and $v_x = 0$), SLIP-20 and SLIP-21 (the inputs of SLIP-15's table → $C_{0a}$, $C_{0c}$, $\bar v_{\infty T}$, the five probabilities, $C_0$, $v_\infty$, the label), and SLIP-22 ($\rho_g$, $\rho_l$, $\sigma$, $D$ → $D^\ast$, $F_{LP}$, and $v_\infty$ in slug flow, with $D^\ast$ below 40, between 40 and 101, and above 101). If a default changes, the tables of SLIP-12 to SLIP-18 pin `blends=False, large_pipe=False`, and their values do not change. **Independent checks:** Hasan and Kabir's Field Example 3.1 (§3.4) with `blends`: SLIP-20's $\bar v_{\infty T}$ at the example's point, 0.957 ft/s by the printed equation where the example prints 0.89 (design choice 4); the examples' void fractions compared again, and reported.
- **Coverage:** "SLIP-19 | — | — | vectors", "SLIP-20 | — | — | vectors; property: tests/test_slip.py", "SLIP-21 | — | — | vectors; property: tests/test_slip.py", "SLIP-22 | — | — | vectors; property: tests/test_slip.py".

### `specs/model/validity.md`

The Hasan et al. row's IDs become "SLIP-12 to SLIP-16, SLIP-19 to SLIP-21". A new row, with the v2 sampler's range from the measurement (the table's Sampler column is `develop`'s old sampler's; the row says so):

| Correlation | IDs | Input | Published range | Sampler | Outside | Rule |
|---|---|---|---|---|---|---|
| Large-pipe factor, Bhagwat and Ghajar (2014) | SLIP-22 | $D^\ast$, $p$, the fluids | their closure: $D_h$ 0.5 to 305 mm, 0.1 to 18.1 MPa; the factor itself: $D^\ast$ 45 to about 110, vertical upward, air–water and air–oil | the v2 sampler (beta2 `sol-2`, 992 samples), at slug and churn points: $D^\ast$ 44 / 127 / 596 (5th / 50th / 95th) with PVT-MIX-7's tension, 25 / 47 / 174 with feature 023's | $D^\ast$ above 101, where the floor acts: 50.9% of the slug and churn points with PVT-MIX-7's tension, 13.9% with feature 023's, weighted by class | Extrapolate, with the floor (design choice 9) |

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
| configurations | `configurations.py`: `v1_well` writes `blends=False, large_pipe=False` out, and `check` compares `v1.0.0`'s slip with that model, not with `SlipModel(regime_model='fitted')`, whose defaults may change; `V2_SLIP` as ruled (Rulings, item 4) | – |
| tests | `tests/test_slip.py`, `tests/test_configurations.py`, `tests/backend_cases.py`, `tests/test_spec_vectors.py` (Acceptance) | a test well with `blends` and `large_pipe` in `input.rs`'s `all()` |

No smoothing beyond SMO-1 and SMO-2, no new solver machinery, and no new input: every new term depends on $v_{gs}$, $v_{ls}$, the fluid's $\rho_g$, $\rho_l$ and $\sigma$, $D$ and $\cos\theta$.

**As implemented** (2026-12-09). `slip.py`: `hasan_weight` (SLIP-19), `annular_profile` and `hasan_blends` (SLIP-20) and `large_pipe_factor` (SLIP-22), functions of CasADi symbols; `hasan_probabilities` takes `blends` (SLIP-21) in place of $C_{0a}$; `SlipModel.taylor_drift_velocity` gives SLIP-5 with SLIP-10's and SLIP-22's factors, and `SlipModel.blended_terms` gives $C_{0a}$, $C_{0c}$ and $\bar v_{\infty T}$. With both switches off the closure is feature 019's to the bit, at 6000 random states in either classifier. `configurations.V1_SLIP` is v1.0.0's slip law, both switches off, which `v1_well` uses and `check(wp, 'v1.0.0')` compares with; `V2_SLIP` has both on, and `check(wp, 'develop')` compares both with the defaults. `slip.rs`: the same functions; `Slip::fitted()` has both off and `Slip::five_regimes()` is feature 019's; `SlipTerms` computes $C_{0a}$, $C_{0c}$ and $\bar v_{\infty T}$ once per pressure; `_component` adds `hasan_weight`, `slip_blends` and `large_pipe_factor`. The test wells `w1_slip_blends`, `w2_slip_blends` and `gas_well_slip_blends` are in `all()`, and `w1_five_regimes` and `w2_five_regimes` keep feature 019's model. The two backends' closures agree to $2\cdot10^{-16}$, relative, at 2000 random states in each of the eight combinations of classifier and switches.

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

The proposal's crisp limit is Hasan et al.'s model; at $w = 0.02$ what remains is the rules' smoothing, which feature 019 measured at 0.001 to 0.004 on average against the crisp tree (its design choice 7). With the factor, the void fraction is no longer theirs: $D^\ast$ is 78 and 71 at the grid's two states (factor 0.55 and 0.59). In a horizontal cell SLIP-10 makes the Taylor velocity 0, and the factor changes nothing. The floor of design choice 9 does not act at these $D^\ast$: the floored factor's rows equal the factor's to four decimals. With the exponent 0.5 in its place, the blends and the factor differ from Hasan et al. by 0.0095 to 0.0136 on average and at most 0.057 to 0.068 in the crisp limit.

**A synthetic well** (`tpr`; `WellProperties`' defaults: vertical, 2000 m of 155.4 mm tubing at 45 µm, a 34.8 °API black oil with a gas–oil ratio of 200 Sm³/Sm³ and no water; `FixedFlowRate`; the bottomhole pressure whose march gives a wellhead pressure of 20 bar, by bisection to 0.01 bar, on the CasADi backend; 24 rates from 0.25 to 25 kg/s, a selection here). Bottomhole pressure in bar, and in brackets the share of the grid points labelled annular (SLIP-16):

| Liquid rate (kg/s) | 1 | 4 | 5 | 5.5 | 6 | 6.5 | 7 | 8 | 10 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|
| `develop` | 132.3 (0) | 96.0 (0) | 90.9 (0.01) | 72.3 (0.35) | 55.0 (0.71) | 45.8 (0.99) | 44.9 (1) | 45.7 (1) | 47.6 (1) | 53.7 (1) |
| the blends | 130.0 (0) | 95.7 (0) | 91.4 (0.01) | 85.1 (0.17) | 75.6 (0.40) | 66.6 (0.63) | 59.4 (0.82) | 52.4 (1) | 51.3 (1) | 55.7 (1) |
| the large-pipe factor | 112.3 | 83.9 | 80.8 | 65.9 | 52.5 | 45.5 | 44.9 | 45.7 | 47.6 | 53.7 |
| both | 112.3 | 83.9 | 81.6 | 77.5 | 70.6 | 63.8 | 58.1 | 52.3 | 51.3 | 55.7 |
| the factor with the exponent 0.5 | 121.4 | 88.4 | 84.5 | 68.2 | 53.4 | 45.6 | 44.9 | 45.7 | 47.6 | 53.7 |
| both, with the exponent 0.5 | 120.5 | 88.3 | 85.2 | 80.2 | 72.4 | 64.8 | 58.6 | 52.3 | 51.3 | 55.7 |

The floor of design choice 9 moves the factor's rows by at most 0.2 bar, at 1 kg/s; the rows give the factor as printed.

- **The dip.** With `develop` the annular boundary sweeps the tubing between 5 and 6.5 kg/s, and the bottomhole pressure falls 45 bar, at most 45.4 bar per kg/s (5.25 to 5.5 kg/s); the curve's lowest point, 44.9 bar at 7 kg/s, lies below the friction branch it then rises along. With the blends the boundary sweeps the tubing over 5 to 8 kg/s, the steepest fall is 19.4 bar per kg/s, and the curve has a smooth minimum of 51.3 bar at 9 to 10 kg/s. With the factor as well, 14.2 bar per kg/s, floored or not; with the exponent 0.5, 16.1.
- **Slow slug flow.** The large-pipe factor lowers the bottomhole pressure by 3.3 to 20 bar below 5 kg/s, where the tubing is in bubbly and slug flow, and by 1.7 to 11.6 bar with the exponent 0.5; it changes nothing in annular flow, above 7 kg/s.
- **Annular flow.** Where the whole tubing is annular, from 8 kg/s, the blends leave 6.7 bar more at 8 kg/s, falling to 1.4 bar at 25 kg/s: (A-22)'s $C_{0a}$ is above 1 where $v_{gs}$ is within about one $v_{gc}$ of the boundary.

**The beta2 wells** (`run`, `report`; 200 wells of each fluid class of the beta2 `sol-2` dataset and its 192 dry-gas wells, one random slot each (seed 0): the 992 samples of feature 023's measurement, re-solved on the Rust core with `develop`'s model and the beta's tension, PVT-MIX-7, in 48 s on four processes, every one to its stored PBH exactly). The shares weighted by the dataset's classes (54.5% black oil, 15.0% volatile oil, 14.5% condensate, 14.1% wet gas, 1.9% dry gas):

- **Regimes along the wells:** annular 42.7% of the grid points, slug 24.9%, bubbly 21.8%, dispersed bubbly 9.3%, churn 1.3%.
- **Slug and churn flow** (19,294 points): $D^\ast$ above 40 at 97.5%, with PVT-MIX-7's tension. By class, the median $D^\ast$ is 71 in the black oils and 154 to 183 in the other classes, and the median factor 0.60 and 0.25 to 0.30. With feature 023's tension (0.055 N/m weighted by the in-situ water fraction): 57.5% above 40, median $D^\ast$ 47, median factor 0.86, and 1.00 in the wet and dry gases. Above $D^\ast = 101$, where the floor of design choice 9 acts: 50.9% with PVT-MIX-7's tension and 13.9% with feature 023's; the floored factor's median is 0.39 and 0.86, the exponent 0.5's 0.56 and 0.92 (unweighted).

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
| the factor, floored (proposed) | PVT-MIX-7 | −9.46 / 0.00 / 0.00 | −2.18 | 36% |
| both, floored (proposed) | PVT-MIX-7 | −8.81 / +0.19 / +5.97 | −1.07 | 47% |
| the factor, exponent 0.5 | PVT-MIX-7 | −7.22 / 0.00 / 0.00 | −1.52 | 30% |
| both, exponent 0.5 | PVT-MIX-7 | −6.35 / +0.21 / +6.14 | −0.46 | 46% |
| the factor, floored (proposed) | feature 023's | −3.35 / 0.00 / +13.11 | +0.83 | 31% |
| both, floored (proposed) | feature 023's | −2.96 / +0.71 / +21.09 | +2.19 | 50% |
| the factor, exponent 0.5 | feature 023's | −2.07 / 0.00 / +13.19 | +1.14 | 27% |
| both, exponent 0.5 | feature 023's | −2.04 / +0.73 / +22.90 | +2.48 | 47% |

- **The blends make the tubing heavier,** most in gas wells (mean +1.6 to +1.8 bar in the wet and dry gases with PVT-MIX-7's tension), mainly because (A-22) gives annular flow up to 1.15 in $C_0$ near $v_{gc}$, and SLIP-21 moves the annular boundary a little up in gas fraction. A water-producing gas well near loading may then lose its operating point, as with feature 023 (Acceptance, item 7).
- **The large-pipe factor makes slow slug flow lighter**, by 10 bar or more in one sample in twenty; with feature 023's tension its mean effect falls from −2.4 to about −0.9 bar.
- **Together with feature 023**, the two changes add +0.5 bar on average to 023's +1.7.

**Through the options, as implemented** (Acceptance, item 7; `slip_blends.py resolve` and `tpr_rust`, on this branch, 2026-12-09). The 992 samples on the Rust core, each with the beta's tension (PVT-MIX-7) and with feature 023's (`'mixed'`, `develop`'s default), in each combination of the switches: 7936 solves in 464 s on four processes. With the beta's model, `blends` and `large_pipe` off and PVT-MIX-7, every sample solves to its stored PBH exactly. The shares lost, gained and beyond 1 bar are weighted by class; the changes of PBH and of the reservoir rate are over the samples solved both ways, 5th / 50th / 95th, unweighted:

| Change | From | Lost | Gained | PBH (bar) | Reservoir rate | Beyond 1 bar |
|---|---|---|---|---|---|---|
| the blends | feature 023 alone | 3.00% | 0.01% | −0.55 / +0.25 / +6.82 | −6.8% / −0.3% / +1.1% | 26.3% |
| the large-pipe factor | feature 023 alone | 0% | 0.35% | −1.89 / 0.00 / 0.00 | 0.0% / 0.0% / +4.4% | 13.9% |
| both, `develop`'s default | feature 023 alone | 2.65% | 0.01% | −1.49 / +0.17 / +6.36 | −5.8% / −0.2% / +4.7% | 29.5% |
| both, with feature 023 | the beta's model | 5.51% | 0% | −1.13 / +0.36 / +9.35 | −10.5% / −0.3% / +2.9% | 34.9% |

- **Lost by class**, both switches from feature 023 alone: dry gas 6.2%, gas condensate 4.5%, wet gas 4.5%, black oil 2.0%, volatile oil 1.0%. From the beta's model, with feature 023: dry gas 20.8%, wet gas 10.0%, gas condensate 6.5%, black oil 4.5%, volatile oil 2.0%. The large-pipe factor loses none; the blends alone lose the same samples.
- **Every lost sample** (36 of the 992, from feature 023 alone) has a stable and an unstable root with feature 019's slip law and none with the blends: the pair merges and vanishes as the tubing gets heavier, as in a well near loading. At four of them (a dry gas, a wet gas and two black oils) the CasADi backend finds no root with the blends either: the loss is the model's, not the root search's.
- **The cause** is (A-22). Just past $v_{gc}$ annular flow's $C_{0a}$ is above 1 while $v_\infty = 0$, so its void fraction is at most $\lambda_g/C_{0a}$ however little liquid flows. In a dry gas well whose tubing is annular just past $v_{gc}$ (no-slip liquid fraction $1.3\cdot10^{-4}$), $C_{0a}$ of 1.02 to 1.03 holds a liquid fraction of 0.018 to 0.031 in place of 0.0001; in a wet gas well ($5\cdot10^{-4}$), $C_{0a}$ = 1.08 holds 0.075 in place of 0.0009. That is Hasan et al.'s model as printed. Closures fitted up to high void fractions take $C_0$ to 1 as $\alpha$ tends to 1, as Shi et al.'s (2005) does, the reference feature 019 measured; (A-22) has no such term (Open questions).
- **Solve time**, the median per sample: 0.168 s with feature 023 alone, 0.195 s with both switches (+16%).
- **The synthetic well** on the Rust core with the options as implemented gives the prototype's curve (the floored factor's rows), to 0.1 bar: the steepest fall 45.4 bar per kg/s with feature 019's slip law and 14.2 with both switches, and the lowest point 44.9 and 51.2 bar.

**The generator's pilot** (Acceptance, item 8; 2026-12-09). `scripts/data_generation/v2/generate_dataset.py` on this branch at `6c5b160`, `sol-2` with `--n 400 --seed 2026` and `nsol-2` with `--n 300 --seed 2027`, the betas' seeds, on six processes each. The same two runs from `develop` at `b6a69a9`, feature 023 without 024, are the reference: a draw index has the same draws in both, so the runs differ by the slip law alone. The datasets are generated data, kept outside the repo with the maintainer's generated data. `beta1_checks.py` (`checks`, `report`) and `slip_blends.py pilot` measure them (`plans/evidence/README.md`).

| | `sol-2`, `develop` | `sol-2`, 024 | `nsol-2`, `develop` | `nsol-2`, 024 |
|---|---|---|---|---|
| Wells drawn for the 400 and 300 kept | 619 | 635 | 395 | 393 |
| Dropped by the filters (`not_producible`, `short_life`) | 218 | 233 | 89 | 88 |
| Dropped at the limits, of the wells past the filters (D-162: at most 2%) | 0.25% | 0.50% | 1.96% | 1.64% |
| The largest share of a group of 100 drawn wells or more (D-162: at most 10%) | 0.4% | 1.6% | 2.9% | 2.0% |
| Wet and dry gas among the kept wells | 14.25% | 13.25% | 17.0% | 16.3% |
| Redraws per sample of the kept wells | 0.098 | 0.097 | 0.290 | 0.279 |
| Samples with several stable roots | 0.42% | 0.22% | 0.98% | 0.60% |
| Median solve (s) | 0.144 | 0.175 | 0.147 | 0.171 |

- **D-162's thresholds hold** in both datasets, with 024 as without it. Every check at generation passes with 024: the counts, the rows, the rates' relations, `configurations.check(wp, 'v2.0.0')` and the split.
- **`sol-2`, by draw index.** Of the 400 wells `develop` keeps, 391 are kept with 024. Seven have no operating point at their best rate, so the filter drops them as `not_producible`: three wet gases, a dry gas, a condensate and two black oils. Two black oils are dropped at the limits. No well goes the other way, and 16 more draws (2.6%) replace them. In the 391 wells both keep, redraws per sample rise from 0.080 to 0.285 in the wet gases, from 0.007 to 0.051 in the condensates and from 0.051 to 0.082 in the black oils.
- **`nsol-2`, by draw index.** No well that `develop` keeps loses its operating point. One is dropped at a dead date, and three of `develop`'s drops at the limits (two redraw limits, a short life) are kept. Redraws per sample change by 0.07 or less in every class. Instead, the life scan (SMP-101) ends lives earlier, where the well stops flowing. Of the 297 wells both runs keep, the life ends earlier in 19 of the 47 wet gases (by a median of 25% of the life), 15 of the 48 condensates (17%) and 15 of the 150 black oils (15%), and later in six. On average the wet gases' lives are 11% shorter and the condensates' 6%.
- **The same draws.** 76,683 `sol-2` samples and 47,101 `nsol-2` samples are kept in both runs with the same well, slot, attempt and controls. In `nsol-2` that is fewer, since a life whose end moves has other dates. In those samples, 5th / 50th / 95th percentiles: PBH moves by −2.4 / 0.0 / +6.7 bar and −2.4 / 0.0 / +4.8 bar, the wet and dry gases' median by +0.6 to +1.0 bar, and the total rate by −6.1% / 0.0% / +4.7% and −4.3% / 0.0% / +4.7%.
- **(A-22)'s cost** in the generator falls on its filters and its lives, which D-162 does not count. `sol-2` draws 2.6% more wells and keeps one percentage point fewer gas wells, the wells nearest to loading. `nsol-2` keeps its gas wells, but a third of its wet gases and condensates (34 of 95) load up earlier in life, so the dataset holds fewer of their late, low-pressure states. The blends also halve the samples with several stable roots, as they smooth the annular boundary's dip.

## Acceptance

1. **The `v1.0.0` configuration** is unchanged: the row vectors, and both verifier candidates pass (`AGENTS.md`, The verifier).
2. **Vectors.** Develop tables for SLIP-19 to SLIP-22 from `specs/tools/make_develop_vectors.py`, checked in both backends by `tests/test_spec_vectors.py` (`RUST_ADAPTERS`). If a default changes, the tables of SLIP-12 to SLIP-18 pin the old options, and their values do not change; `vectors/v2_rows.json` is regenerated if `v2.0.0` changes.
3. **`tests/test_slip.py`.** $E$ is in $[0, 1]$, at most $\exp\big(-0.1 v_x/(10^{-3} v_x + \sqrt\epsilon/2)\big)$ below $v_x$ and 1 at $v_x = 0$; with `blends`, $1 \le C_0 \le 1.2$ and $v_\infty \ge 0$ for every input; the parameters do not depend on $\alpha$ at fixed superficial velocities, with either switch; without `blends` and `large_pipe` the closure equals today's exactly; with `blends` and $w \to 0$ the void fraction equals Hasan et al.'s point-wise model on the closure grid within 0.005 (the evidence script's `grid`); $F_{LP}$ is 1 within SMO-2's offset below $D^\ast = 40$, $(40/D^\ast)^{0.9}$ between 40 and 101, and $1.53/(0.35\sqrt{D^\ast})$ above, within SMO-1's offset, so that the Taylor velocity of a vertical pipe is not below SLIP-4's; every function evaluates on CasADi symbols to its float value.
4. **`tests/test_worked_examples.py`.** Field Example 3.1 with `blends`: SLIP-20's $\bar v_{\infty T}$ by the printed (A-13), with the example's 0.89 ft/s recorded as its own (design choice 4).
5. **`tests/test_configurations.py`.** Either switch on fails `v1.0.0`, and `v1_well` passes whatever the defaults; `v2.0.0` and `develop` as ruled.
6. **The backend comparison** (`tests/backend_cases.py`): feature `024` in `FEATURES` and `features()`; overlays `blends` and `large pipe`; matrix entries; comparison-set groups. The rows agree at the same states in every configuration. `cargo test --no-default-features`, with a test well with both switches in `input.rs`'s `all()`.
7. **The measurement again, through the options.** `slip_blends.py` gains a `resolve` that solves the 992 samples with `blends`, with `large_pipe`, and with both, on both backends, with the beta's tension, `'oil'` (PVT-MIX-7), and with `'mixed'` (PVT-MIX-11), `develop`'s default since feature 023: the operating points found and lost, the change of PBH and of the rates, and the median solve time. The synthetic well's curve again on the Rust core.
8. **If a default changes:** a pilot of the generator (`sol-2` and `nsol-2`) against D-162's thresholds, before the final run.
9. **The suites and lint:** the full test suite, `uv run ruff check`, `uv run ruff format --check`.

No solver routine or path is added, so principle 7 asks for no timing beyond the median solve time of item 7.

## Sign-off (Bjarne, 2026-12-10)

On the implemented feature:

- **The spec text.** In `specs/sampling.md`, SMP-40's `develop` default and the mapping table's `slip` row name the blends and the factor, and say that the second beta's datasets were made without them. In `specs/model/validity.md`, the Hasan et al. row takes SLIP-19 to SLIP-21, and the large-pipe factor has its row, with the rule "Extrapolate, with SLIP-22's floor above 101", and note 14. Signed off.
- **The tests.** The test of lift gas unloading a loaded gas well takes 0.3 kg/s, since with the blends 0.2 kg/s no longer gives the well a stable root (`tests/test_model_properties.py`). The tests built on wells or values found with feature 019's slip law pin it: the supersonic cell of `tests/test_roots.py`, the gas wells and the table well of `tests/test_rust_backend.py`, the fitted classifier of `tests/test_slip.py`, the develop vectors of SLIP-12 to SLIP-18, and the comparison's overlay `five regimes`. Field Example 3.1's drift velocity is checked at 0.957 ft/s, by the printed (A-13), with the example's 0.89 recorded as its own (design choice 4). Signed off.
- **Acceptance, item 8:** the generator's pilot as measured, against a run from `develop` with the same seeds (Measurements). Signed off.
- **The CHANGELOG entry** as written. Signed off.

## Out of scope

- **The top-down assignment of regimes** (Hasan et al. 2010, p. 48), as in feature 019.
- **Countercurrent and downward flow,** where (A-20) is not the identity and Table 1's other columns apply.
- **Bhagwat and Ghajar's closure as a whole,** with its $C_0$ and the $(1 - \alpha)^{0.5}$ of its drift velocity, and Shi et al.'s (2005): closures without a regime map, a feature of their own if ever.
- **Kataoka and Ishii's wide-pipe drift velocity** (design choice 6).
- **Blends in the fitted classifier,** which has no rules to blend at.
- **A calibration parameter on the drift velocity,** beside $\kappa_0$.
- **Oil–water slip,** (A-23) to (A-27): a non-goal (`specs/goals.md`).

## Open questions

- **The large-pipe factor's sources.** Resolved on 2026-12-09 for Bhagwat and Ghajar (2014), now in hand: the factor is their Eq. (18), as this draft took it; its exponent is not derived, and they checked it on large pipes up to about $D^\ast = 110$, hence the floor (The physics, design choice 9). Kataoka and Ishii (1987) is still not in hand: Bhagwat and Ghajar give its limit as 40, and Ishii et al.'s (2007) restatement of its correlation as 30. SLIP-22 uses Bhagwat and Ghajar's 40, as Bjarne ruled on 2026-12-10 (Rulings, item 2); the 1987 paper would settle what Kataoka and Ishii state, not the factor.
- **Feature 023.** Resolved on 2026-12-09: merged into `develop` (PR #64), with `'mixed'` `develop`'s default and `v2.0.0`'s. This draft's measurements take 023's tension from its rule, at the states re-solved with PVT-MIX-7, the beta's tension; `slip_blends.py`'s `run` sets the fluid back to `'oil'` since the merge, and reproduces them (Measurements). The re-solve of Acceptance, item 7, runs on `develop` with 023 merged.
- **The blends' cost in gas wells.** Resolved on 2026-12-10: Bjarne ruled (A-22) as printed (Rulings, item 1). Measured through the options (Measurements): from feature 023 alone, the blends lose 2.65% of the beta2 samples' operating points, weighted by class, and 6.2% of the dry-gas ones, all through (A-22)'s $C_{0a}$ above 1 in annular flow with almost no liquid. Three readings were put to him: (A-22) as printed, as implemented; the blends without (A-22), which gives back most of the annular boundary's dip (design choice 1); or (A-22) with $C_{0a}$ taken to 1 as the liquid vanishes, which needs a source and a design of its own. The generator's pilot measured the first's cost (Measurements). D-162's thresholds hold. The cost is in the filters and the lives, which the thresholds do not count: `sol-2` draws 2.6% more wells and keeps one percentage point fewer gas wells, and in `nsol-2` a third of the wet gases' and condensates' lives end earlier.

## Sources

- Hasan, A. R., Kabir, C. S. and Sayarpour, M. (2010), "Simplified two-phase flow modeling in wellbores", *Journal of Petroleum Science and Engineering* 72, 42–49: pp. 47–48, Eqs. (A-13), (A-14), (A-19) to (A-22), "Transition smoothing" and "Computational algorithm".
- Hasan, A. R. and Kabir, C. S. (2018), *Fluid flow and heat transfer in wellbores*, 2nd ed., Society of Petroleum Engineers: §5.1.4, Eqs. 5.7 to 5.9; Eq. 3.28 and Field Example 3.1 (§3.4).
- Bhagwat, S. M. and Ghajar, A. J. (2014), "A flow pattern independent drift flux model based void fraction correlation for a wide range of gas–liquid two phase flow", *International Journal of Multiphase Flow* 59, 186–205: p. 187, the data; p. 195, Eqs. (16) to (20) and the reason for $C_3$; p. 196; pp. 203–204 and Fig. 12, the large pipes, and the conclusions.
- Kataoka, I. and Ishii, M. (1987), "Drift flux model for large diameter pipe and new correlation for pool void fraction", *International Journal of Heat and Mass Transfer* 30(9), 1927–1939: not in hand; as Bhagwat and Ghajar (2014, p. 195) and Ishii et al. (2007, p. 40) give it (Open questions).
- Ishii, M., Paranjape, S. S., Sawant, P. H. and Ozar, B. (2007), *Void fraction in large diameter pipes: literature search for existing database and correlations*, report PU/NE-07-06, Purdue University, for the U.S. Nuclear Regulatory Commission (NRC ADAMS ML081280202): p. 40, Eqs. (3-7) to (3-11), Kataoka and Ishii (1987); Table 3.1, pp. 43–44, the correlations Hibiki and Ishii (2003) recommend.
- Hibiki, T. and Ishii, M. (2003), "One-dimensional drift–flux model for two-phase flow in a large diameter pipe", *International Journal of Heat and Mass Transfer* 46, 1773–1790: not in hand; as Ishii et al. (2007, Table 3.1) give it.
- Feature specs `019-five-flow-regimes.md` (design choices 2, 3, 5 and 7), `020-profile-scale.md` and `023-water-surface-tension.md` (approved, implemented and signed off on 2026-12-09; merged in PR #64).
