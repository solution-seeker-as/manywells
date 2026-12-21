/*
  Copyright (C) 2024 Solution Seeker AS
  Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
  Commercial use requires a license from Solution Seeker AS.

  The tour's chapters and the glossary. In the text, {{key}} is a live number (app.js, liveValues) and
  [[term]] or [[term|shown text]] a glossary term. Math is KaTeX between $ ... $ or $$ ... $$.
*/
(function () {
  'use strict';
  const MWT = window.MWT;
  const R = String.raw;

  const CHAPTERS = [
    {
      id: 'welcome',
      kicker: 'Welcome',
      title: 'A well, from the reservoir to the separator',
      view: 'overview',
      color: 'p',
      tab: 'profile',
      labels: ['reservoir', 'wellhead', 'separator', 'tubing', 'valve'],
      set: { p_r: 160, u: 0.7, w_lg: 1 },
      html: R`
<p>ManyWells simulates how oil, water and gas flow up a well when the flow is <b>steady</b>: when nothing changes
with time. Give it a well and an [[operating point]], and it returns the pressure, temperature, velocities and amount
of gas at every point from the bottom of the well to the top, and the rates the well produces.</p>
<p>What you see is a real ManyWells result, computed with ManyWells {{meta:version}}. This well is 2650 m long and
reaches 2156 m below the surface. Its tubing is 12.4 cm wide, drawn about 200 times wider than it is so that you can see
it. The colour of the tubing is the pressure, and the dots flowing through it are <span class="gas">gas</span> and
<span class="liq">liquid</span>.</p>
<div class="try"><b>Try it.</b> Drag to rotate the view, scroll to zoom and right-drag to pan. Hover over the tubing
to read the state there, and click it to look inside the pipe.</div>
<h3>Why simulate wells?</h3>
<p>A producing well has few sensors, typically a pressure and temperature gauge at the bottom and at the top, and the
data of real wells is confidential. ManyWells is used to</p>
<ul>
<li><b>generate datasets</b> of thousands of realistic wells for research in machine learning (the ManyWells
datasets on Hugging Face);</li>
<li><b>study sensitivities</b>: what happens to the production when the choke opens or the reservoir pressure
falls;</li>
<li><b>calibrate</b> a model to a well's measured data and predict its flow.</li>
</ul>
<h3>How this tour works</h3>
<p>Each chapter explains one part of the physics and points to the code that implements it. The panel on the right
sets the operating point (<b>Controls</b> at the top hides it, and <b>Lesson</b> this text, if the 3D view needs the
room). Every setting there is a solution that <code>explorer/generate_data.py</code> computed with
ManyWells' Rust core, not an animation. The highlighted numbers in the text, such as the bottomhole pressure of
{{p0}} bar, follow your settings.</p>
<p>You need no background in fluid mechanics or petroleum engineering: mechanics, a little thermodynamics and calculus
are enough. Use <b>Next</b> or the arrow keys to move on, and <b>Glossary</b> for the jargon.</p>`,
    },
    {
      id: 'anatomy',
      kicker: 'Chapter 2',
      title: 'The parts of a well',
      view: 'overview',
      color: 'p',
      tab: 'profile',
      survey: true,
      labels: ['reservoir', 'perforations', 'packer', 'valve', 'tubing', 'casing', 'annulus', 'wellhead', 'choke',
        'separator', 'compressor', 'kickoff', 'hold', 'survey', 'bottomhole', 'layers'],
      html: R`
<p>Oil and gas are not in underground lakes. They fill the tiny pores of a rock, the [[reservoir]], at high pressure
and temperature: here {{p_r}} bar and 95 °C, 2.2 km down. A <b>well</b> is a hole drilled into it, lined with steel
[[casing]] that is cemented to the rock. Inside the casing hangs the [[production tubing|tubing]], the pipe that the
fluids flow up through. ManyWells models the flow in the tubing.</p>
<ul>
<li>[[Perforation|Perforations]]: holes shot through the casing into the reservoir, where the fluid enters.</li>
<li>[[Packer]]: a seal between the tubing and the casing above the reservoir, so that the fluid must enter the
tubing.</li>
<li>[[Annulus]]: the ring-shaped space between tubing and casing. Here it carries [[lift gas]], pumped down from a
compressor and into the tubing through the <b>gas-lift valve</b> at 1700 m.</li>
<li>[[Wellhead]] and [[choke]]: at the surface, valves can close the well, and the choke, an adjustable restriction,
sets how much it produces.</li>
<li>[[Separator]]: a tank at the pressure $p_s$ (15 bar here) that separates gas, oil and water.</li>
</ul>
<h3>The trajectory</h3>
<p>Few wells are vertical. A well's path is given by a <b>survey</b>, the yellow dots: the [[MD|measured depth]]
(MD), the length along the hole, and the [[TVD|true vertical depth]] (TVD) at stations along it. This well goes
straight down to 600 m, bends to 45° over a radius of 700 m, and then holds 45° for 1500 m: 2650 m of MD for
2156 m of TVD. The inclination $\theta$ from vertical follows from the survey,</p>
$$\cos\theta = \frac{d\,\mathrm{TVD}}{d\,\mathrm{MD}}.$$
<p>Gravity acts along the vertical and friction along the path, so the model needs both depths.</p>
<h3>What the model covers</h3>
<p>ManyWells treats the tubing as a one-dimensional pipe from the [[bottomhole]] (point 0) to the wellhead
(point $N$), with every quantity averaged over the pipe's cross-section. The reservoir enters as a boundary
condition at the bottom (the inflow model) and the separator at the top, through the choke (the choke model).</p>
<div class="try"><b>Try it.</b> Click the choke, the separator or the valve in 3D for a short description.</div>
<div class="note">In the code: <code>geometry.py</code> builds the grid from a survey
(<code>WellGeometry.from_survey</code>), and <code>WellProperties</code> in <code>simulator.py</code> holds one
object per part of the model, with <code>injection_md</code>, the valve's depth.</div>`,
    },
    {
      id: 'phases',
      kicker: 'Chapter 3',
      title: 'Gas and liquid',
      view: 'mid',
      color: 'alpha',
      tab: 'profile',
      labels: ['tubing', 'valve', 'bottomhole', 'wellhead'],
      html: R`
<p>The reservoir fluid is a mixture of hydrocarbons and water. Deep down, at high pressure, much of the gas is
dissolved in the oil, as carbon dioxide is in a closed bottle of soda. On the way up the pressure falls, gas bubbles
out of the oil, and the free gas expands.</p>
<p>ManyWells lumps oil and water into one <b class="liq">liquid</b> phase and keeps the <b class="gas">gas</b> as the
other: a <b>two-phase</b> model. This well's fluid has a [[GOR|gas–oil ratio]] of 80 Sm³/Sm³ (80 m³ of gas per m³
of oil, both measured at standard conditions, 1 atm and 15 °C), and water is 30 % of the liquid (the
[[WLR|water–liquid ratio]]).</p>
<h3>The void fraction</h3>
<p>The key quantity of two-phase flow is the [[void fraction]] $\alpha$: the share of the pipe's volume that is gas.
The rest, $1 - \alpha$, is the liquid [[holdup]]. In this well $\alpha$ rises from {{alpha_bot}} at the bottom to
{{alpha_top}} at the top.</p>
<p>From $\alpha$ and the two phase densities follows the density of the mixture, which sets the weight of the
column:</p>
$$\rho_m = \alpha\rho_g + (1-\alpha)\rho_l$$
<p>Here $\rho_m$ falls from {{rho_m_bot}} kg/m³ at the bottom to {{rho_m_top}} kg/m³ at the top.</p>
<h3>The fluid model</h3>
<p>The densities and the dissolved gas come from a [[PVT]] model. The gas follows the real-gas law</p>
$$\rho_g = \frac{p\,M_g}{Z R T},$$
<p>with the molar mass $M_g$ and a compressibility factor $Z$ from the correlation of Dranchuk and Abou-Kassem.
The oil's dissolved gas and density come from the black-oil correlations of Vazquez and Beggs, or from a table
computed with an equation of state.</p>
<div class="try"><b>Try it.</b> Colour the tubing by <b>gas density</b>: the gas is {{rho_g_ratio}} times lighter
at the top than at the bottom. Then by <b>liquid density</b>: the liquid gets <i>denser</i> on the way up, because
the oil loses its dissolved gas and cools.</div>
<details class="quiz"><summary>Why does the liquid get denser upwards while the mixture gets lighter?</summary>
<p>The liquid gets denser because the oil loses its light dissolved gas and cools. The mixture gets lighter because
its gas fraction $\alpha$ grows far faster: a growing share of the pipe is filled with gas that is 10 to 45 times
lighter than the liquid.</p></details>
<div class="note">In the code: <code>pvt/</code>. <code>FluidModel</code> (<code>pvt/fluid.py</code>) is the one fluid
interface the rest of the model calls; its PVT model is <code>BlackOil</code>, <code>DeadOil</code> or a table.</div>`,
    },
    {
      id: 'inflow',
      kicker: 'Chapter 4',
      title: 'Pressure drives the flow',
      view: 'reservoir',
      color: 'p',
      tab: 'nodal',
      labels: ['reservoir', 'perforations', 'bottomhole', 'packer', 'layers'],
      pulse: ['p_r'],
      html: R`
<p>Fluids flow from high to low pressure. The reservoir's pressure $p_r$, far from the well, is higher than the
pressure at the bottom of the well, the [[bottomhole pressure]] $p_0$. The difference, the [[drawdown]], pushes the
fluid through the rock's pores towards the well: here $p_r - p_0$ = {{p_r}} − {{p0}} = {{drawdown}} bar.</p>
<p>The simplest inflow model says the rate is proportional to the drawdown. This is Darcy's law for flow through a
porous rock, which is to fluids what Ohm's law is to current:</p>
$$w_l = k_l\,(p_r - p_0)$$
<p>with the [[productivity index]] $k_l$ = 1 kg/s per bar for this well. It gives {{w_res}} kg/s of liquid, about
{{q_liq}} m³ a day. The gas comes with the liquid in the proportion set by the gas–oil ratio: {{w_g_res}} kg/s.</p>
<p>A lower $p_0$ means more flow. But nobody sets $p_0$: it is whatever pressure the column of fluid in the tubing,
and the choke above it, need to carry the flow. That coupling is the problem ManyWells solves (chapter 10).</p>
<h3>Other inflow models</h3>
<ul>
<li>Vogel's curve, for oil wells with gas coming out of solution in the rock, used by the published v1 datasets;</li>
<li>Forchheimer's law, in the pressure squared, for gas wells;</li>
<li>a fixed rate, where the rate is given and $p_0$ follows.</li>
</ul>
<div class="try"><b>Try it.</b> Move the <b>reservoir pressure</b>. In the <b>Nodal</b> chart the amber line is the
inflow: the rate the reservoir delivers at each bottomhole pressure.</div>
<div class="note">In the code: <code>inflow.py</code> (<code>ProductivityIndex</code>, <code>Vogel</code>,
<code>FixedFlowRate</code>, <code>Forchheimer</code>). The spec is <code>specs/model/inflow.md</code>, equations
INF-1 to INF-11.</div>`,
    },
    {
      id: 'momentum',
      kicker: 'Chapter 5',
      title: 'Where the pressure goes',
      view: 'overview',
      color: 'dpdz',
      tab: 'budget',
      labels: ['tubing', 'bottomhole', 'wellhead', 'choke', 'separator', 'reservoir'],
      pulse: ['u'],
      html: R`
<p>Follow a parcel of fluid up the tubing. Its pressure falls from $p_0$ = {{p0}} bar at the bottom to
$p_N$ = {{pwh}} bar at the wellhead. Newton's second law for a steady flow through a short piece of pipe, the
<b>momentum balance</b>, says what that pressure is spent on:</p>
$$\frac{d}{dz}\Big(\underbrace{\alpha\rho_g v_g^2 + (1-\alpha)\rho_l v_l^2}_{\text{momentum flux}} + p\Big)
= -\underbrace{F}_{\text{friction}} - \underbrace{\rho_m g\cos\theta}_{\text{gravity}}$$
<p>where $z$ runs along the pipe and $v_g$ and $v_l$ are the velocities of the gas and the liquid.</p>
<ul>
<li><b>Gravity</b>, $\rho_m g\cos\theta$: the weight of the column, as in a swimming pool, where the pressure rises
by 1 bar for every 10 m of depth. It is usually the largest term. Gas lightens the column, so the gradient is
smaller near the top.</li>
<li><b>Friction</b>, $F = f_D\,\rho_m v_m^2/(2D)$ (Darcy–Weisbach): the drag of the pipe wall, which grows with the
square of the mixture velocity $v_m$. The friction factor $f_D$ depends on the wall's roughness and the
[[Reynolds number]].</li>
<li><b>Acceleration</b>: the gas expands, so the fluid speeds up on its way, and that costs pressure too. A small
term.</li>
</ul>
<p>The <b>Budget</b> chart adds it up from the reservoir to the separator. Of the {{total_dp}} bar between $p_r$ and
$p_s$, the drawdown takes {{drawdown}}, gravity {{grav}}, friction {{fric}}, acceleration {{acc}} and the choke
{{choke_dp}} bar.</p>
<div class="try"><b>Try it.</b> The tubing shows the pressure gradient. Open the choke fully, then close it to 0.2,
and watch friction grow and shrink with the rate in the Budget chart.</div>
<details class="quiz"><summary>Could this well flow if its tubing were full of water?</summary>
<p>A static column of water 2156 m tall weighs $\rho g h$ = 1000 · 9.81 · 2156 Pa ≈ 211 bar. Add the separator's
15 bar and the reservoir would need more than 226 bar to push water to the surface; it has at most 160. The gas,
which makes the column lighter, is what lets the well flow.</p></details>
<div class="note">In the code: <code>friction.py</code> (<code>RoughnessFriction</code>, with Chen's friction factor).
The momentum row is DISC-9 in <code>specs/model/discretization.md</code>, built by
<code>discretization.py</code>.</div>`,
    },
    {
      id: 'regimes',
      kicker: 'Chapter 6',
      title: 'Bubbles, slugs and annular flow',
      view: 'mid',
      color: 'regime',
      tab: 'regimes',
      labels: ['tubing', 'valve', 'bottomhole', 'wellhead'],
      pick: 'middle',
      html: R`
<p>Gas and liquid flowing together arrange themselves into patterns, the [[flow regime|flow regimes]], that depend on
how much gas there is and how fast each phase flows. ManyWells distinguishes five, after Hasan, Kabir and Sayarpour
(2010):</p>
<ul>
<li><b style="color:#60a5fa">Bubbly</b>: small gas bubbles in continuous liquid, when there is little gas.</li>
<li><b style="color:#2dd4bf">Dispersed bubbly</b>: a fast, turbulent liquid breaks the gas into tiny bubbles.</li>
<li><b style="color:#facc15">Slug</b>: bubbles merge into bullet-shaped Taylor bubbles that nearly fill the pipe,
separated by slugs of liquid.</li>
<li><b style="color:#fb923c">Churn</b>: the Taylor bubbles break up into a chaotic, oscillating mix.</li>
<li><b style="color:#f472b6">Annular</b>: fast gas flows in the core, with the liquid as a film on the wall and as
droplets in the gas.</li>
</ul>
<p>Here the flow is {{regime_bot}} at the bottom and {{regime_top}} at the top.</p>
<p>The <b>Regimes</b> chart is a flow-regime map. Its axes are the [[superficial velocity|superficial velocities]]
$v_{sg} = \alpha v_g$ and $v_{sl} = (1-\alpha) v_l$, the velocity each phase would have if it had the pipe to itself.
The white line is this well, from the bottom (circle) to the top (triangle): it crosses from bubbly to annular flow
as the gas expands.</p>
<h3>Smooth, not sharp</h3>
<p>The model does not pick a regime with if-statements. A smooth classifier gives each regime a probability, and the
regimes' parameters are averaged by them. The solvers need equations that are smooth in the unknowns (chapter 12),
so sharp switches are softened throughout the model, with the smooth approximations of <code>ca_functions.py</code>.
That is why the colours in 3D blend at the boundaries.</p>
<div class="try"><b>Try it.</b> Click the tubing at the bottom, in the middle and near the top, and look inside the
pipe in the inspector. Then raise the lift gas to 4 kg/s and watch the annular section grow.</div>
<div class="note">In the code: <code>SlipModel.classify</code> in <code>slip.py</code>; the spec is
<code>specs/model/slip.md</code>, SLIP-12 to SLIP-22.</div>`,
    },
    {
      id: 'slip',
      kicker: 'Chapter 7',
      title: 'The gas overtakes the liquid',
      view: 'top',
      color: 'slip',
      tab: 'profile',
      labels: ['tubing', 'wellhead'],
      pick: 'top',
      html: R`
<p>In a rising pipe the gas moves faster than the liquid. At the top of this well the gas moves at
$v_g$ = {{vg_top}} m/s and the liquid at $v_l$ = {{vl_top}} m/s. Two effects cause this [[slip]]:</p>
<ul>
<li><b>Buoyancy.</b> Gas is lighter, so bubbles rise through the liquid even when it stands still, at the
[[drift velocity]] $v_\infty$, typically tens of centimetres per second.</li>
<li><b>Distribution.</b> The flow is fastest at the centre of the pipe, and that is where the gas gathers. The
<b>profile parameter</b> $C_0$, between 1 and 1.2, measures this.</li>
</ul>
<p>The <b>drift-flux model</b> combines the two in one algebraic law, the slip law:</p>
$$v_g = C_0\,v_m + v_\infty, \qquad v_m = \alpha v_g + (1-\alpha)\,v_l$$
<p>where $v_m$, the [[mixture velocity]], is the total volume flow per unit of the pipe's area. $C_0$ and
$v_\infty$ depend on the flow regime. In bubbly flow $C_0 = 1.2$ and $v_\infty$ is the rise velocity of a single
bubble (Harmathy),</p>
$$v_\infty = 1.53\left(\frac{g\,\sigma\,(\rho_l-\rho_g)}{\rho_l^2}\right)^{1/4},$$
<p>with $\sigma$ the surface tension. In slug flow it is the rise velocity of a Taylor bubble,
$0.35\sqrt{gD\,(1-\rho_g/\rho_l)}$ in a vertical pipe of diameter $D$, corrected for the inclination.</p>
<h3>Why it matters</h3>
<p>Because the gas escapes faster, the liquid stays longer in the pipe: the void fraction $\alpha$ is smaller than
the gas's share of the volume flow, the no-slip fraction $\lambda = v_{sg}/v_m$. More liquid in the pipe means a
heavier column and a higher bottomhole pressure. At the bottom of this well $\alpha$ = {{alpha_bot}} but
$\lambda$ = {{lambda_bot}}.</p>
<p>The drift-flux model sits between a single mixed fluid without slip and a full two-fluid model with one momentum
equation per phase: it has one momentum equation for the mixture, and the slip law.</p>
<div class="try"><b>Try it.</b> The inspector checks the slip law with the solution's own numbers at the point you
click. In 3D the white gas dots overtake the amber liquid dots; the tubing is coloured by the slip,
$v_g - v_l$.</div>
<details class="quiz"><summary>With $C_0 = 1.2$, $v_\infty = 0.2$ m/s, $v_m = 3$ m/s and $v_{sg} = 0.5$ m/s, what are
$v_g$, $\alpha$ and $\lambda$?</summary>
<p>$v_g = 1.2 \cdot 3 + 0.2 = 3.8$ m/s, so $\alpha = v_{sg}/v_g = 0.5/3.8 \approx 0.13$, while the no-slip fraction
is $\lambda = 0.5/3 \approx 0.17$. A quarter more of the pipe is liquid than without slip.</p></details>
<div class="note">In the code: <code>SlipModel</code> in <code>slip.py</code>. <code>identify_parameters</code> gives
$C_0$ and $v_\infty$, <code>slip_equation</code> the residual of the slip law, SLIP-1.</div>`,
    },
    {
      id: 'heat',
      kicker: 'Chapter 8',
      title: 'Temperature along the well',
      view: 'heat',
      color: 'T',
      tab: 'heat',
      geotherm: true,
      labels: ['tubing', 'valve', 'wellhead', 'reservoir', 'geo'],
      html: R`
<p>The earth gets hotter with depth: here from 7 °C at the surface to 95 °C at the reservoir, a
[[geothermal gradient]] of about 41 °C per km. The fluid enters the well at the reservoir's temperature and cools on
its way up, losing heat to the colder rock around it. It reaches the wellhead at {{T_top}} °C, much warmer than the
rock there: it rises faster than it cools.</p>
<p>The energy balance gives the temperature gradient along the pipe as a sum of four terms (in K per m):</p>
$$\frac{dT}{dz} = -H + \Phi_f - \Phi_g - \Phi_{JT}$$
<ul>
<li><b>Heat loss</b>, $H = 4h\,(T - T_a)/(D\,C)$: proportional to the difference to the rock's temperature $T_a$,
and inversely to the heat-capacity flux $C$, the heat the flow carries. A fast flow cools little.</li>
<li><b>Frictional heating</b> $\Phi_f$: friction turns mechanical energy into heat.</li>
<li><b>Gravity</b> $\Phi_g$: lifting the fluid costs energy, which cools it.</li>
<li><b>Joule–Thomson</b> $\Phi_{JT}$: a real gas cools as it expands.</li>
</ul>
<p>At the valve the lift gas, at {{T_lg}} °C, mixes into the flow, weighted by the heat capacities of the two streams:
a step in the temperature at 1700 m.</p>
<div class="try"><b>Try it.</b> The cut face shows the rock's temperature. The <b>Heat</b> chart compares the fluid
with the rock; click a point for the four terms there. Then change the choke and the lift gas: a faster flow arrives
warmer.</div>
<div class="note">In the code: <code>thermal.py</code> (<code>ThermalModel</code>, with a switch for each term). The
terms are derived in <code>docs/thermal_energy_modeling.md</code>.</div>`,
    },
    {
      id: 'choke',
      kicker: 'Chapter 9',
      title: 'The choke sets the rate',
      view: 'surface',
      color: 'p',
      tab: 'choke',
      labels: ['wellhead', 'choke', 'separator', 'compressor'],
      pulse: ['u'],
      highlight: 'choke',
      html: R`
<p>At the surface the flow passes the production [[choke]], a valve whose opening $u$ goes from 0 (closed) to 1
(fully open). It is how operators control a well. ManyWells models it as flow through an orifice, from Bernoulli's
equation:</p>
$$w_c = K_c\,\sigma(u)\sqrt{\frac{2\rho\,\Delta p}{\Phi}}$$
<p>where $K_c$ is the choke's flow area (here 10 % of the tubing's cross-section), $\sigma(u)$ its opening profile
(linear here), $\Delta p$ the pressure drop across it, $\rho$ the mixture's density, and $\Phi$ a two-phase
correction, which is 1 for the Bernoulli choke used here.</p>
<h3>Critical flow</h3>
<p>Lower the pressure downstream and the rate rises, until the flow in the choke reaches the speed of sound. Below a
critical pressure, about 0.54 times the pressure upstream, the rate no longer depends on the pressure downstream: the
choke is [[choked flow|choked]], and the separator cannot pull more out of the well. Now $p_N$ = {{pwh}} bar
upstream and $p_s$ = 15 bar downstream: {{choked_text}}.</p>
<p>The choke closes the system at the top: the rate the tubing delivers must pass the choke, $w_m = w_c$.</p>
<div class="try"><b>Try it.</b> Move the choke from 0.1 to 1 and watch the <b>Choke</b> chart. Opening the choke
raises the rate, but less and less: the reservoir and the tubing take over as the limit.</div>
<div class="note">In the code: <code>choke.py</code> (<code>BernoulliChokeModel</code>,
<code>SimpsonChokeModel</code>); the spec is <code>specs/model/choke.md</code>.</div>`,
    },
    {
      id: 'roots',
      kicker: 'Chapter 10',
      title: 'Finding the operating point',
      view: 'overview',
      color: 'alpha',
      tab: 'nodal',
      labels: ['reservoir', 'wellhead', 'tubing', 'choke'],
      set: { p_r: 160, u: 0.7, w_lg: 0 },
      pulse: ['p_r'],
      html: R`
<p>Everything is coupled. The reservoir delivers more when $p_0$ is low; the tubing and the choke need a high $p_0$ to
lift a large rate. The well settles where the two agree. Engineers draw this as a <b>nodal analysis</b>, the
<b>Nodal</b> chart:</p>
<ul>
<li>the <b class="liq">inflow curve</b>: the bottomhole pressure at which the reservoir delivers each rate;</li>
<li>the <b>tubing-and-choke curve</b>: the bottomhole pressure that each rate needs to get through the tubing and the
choke to the separator.</li>
</ul>
<p>Where they cross, everything balances: a [[root]] of the model's equations.</p>
<h3>Why the tubing curve dips</h3>
<p>At high rates friction dominates, and it grows with the rate. At low rates the gas slips past the liquid, the
liquid piles up and the column gets heavy (chapter 7). So the curve has a minimum, and the inflow line can cross it
twice.</p>
<h3>Stable and unstable roots</h3>
<p>At 160 bar without lift gas, where this chapter starts, the well has two roots (at your settings: {{n_roots}}).
At the right-hand crossing, a small
rise in the rate makes the tubing need more pressure than the reservoir gives, so the rate falls back: it is
<b class="good">stable</b>. At the left-hand crossing, a small rise in the rate makes the tubing need <i>less</i>, so
the rate runs away: it is <b class="bad">unstable</b>. ManyWells finds every root, labels each from the sign of the
slope $dR/dp_0$ of the choke row's residual, and returns the stable root as the [[operating point]].</p>
<p>Lower the reservoir pressure and the curves stop crossing: there is no root, the well dies, and
<code>simulate</code> raises <code>NoOperatingPoint</code>.</p>
<div class="try"><b>Try it.</b> Switch between the two roots with the buttons in the panel: the unstable root is a
column nearly full of liquid with a trickle of flow. Then lower $p_r$ to 145 bar.</div>
<pre><code>rs = sim.root_set(bc)            # every root, with its label
for r in rs.roots:
    print(r.p_0, r.w_res, r.label)
op = sim.simulate(bc)            # the stable root, or NoOperatingPoint</code></pre>
<div class="note">In the code: <code>solution.py</code> (<code>Root</code>, <code>RootSet</code>,
<code>select_operating_point</code>) and <code>solvers/roots.py</code>; the spec is
<code>specs/model/solution.md</code>, SOL-1 to SOL-9.</div>`,
    },
    {
      id: 'lift',
      kicker: 'Chapter 11',
      title: 'Gas lift: helping a well flow',
      view: 'valve',
      color: 'alpha',
      tab: 'lift',
      labels: ['valve', 'annulus', 'compressor', 'tubing', 'packer'],
      set: { p_r: 145, u: 0.7, w_lg: 0 },
      pulse: ['w_lg'],
      highlight: 'valve',
      html: R`
<p>As a reservoir is produced its pressure falls, and one day the well can no longer lift its own column: at
145 bar this well does not flow at all. [[Lift gas|Gas lift]] brings it back. Gas is pumped down the annulus and into
the tubing through the valve at 1700 m. Above the valve the column gets lighter, so the bottomhole pressure falls and
the reservoir delivers more.</p>
<p>More gas is not always better. Each extra kilogram of gas lightens the column less than the one before, while
friction grows with the velocity; past some rate the production falls again. The <b>Lift</b> chart shows the liquid
rate against the lift-gas rate at three reservoir pressures: the <b>lift curves</b> that engineers use to share a
limited supply of gas between wells.</p>
<p>Now $w_{lg}$ = {{w_lg}} kg/s gives {{w_res_or_none}}.</p>
<p>In the model the lift gas is a step in the gas mass rate at the injection point (INF-9 in
<code>specs/model/inflow.md</code>), where its temperature mixes in (THM-9).</p>
<div class="try"><b>Try it.</b> This chapter set 145 bar and no lift gas: no operating point. Raise the lift gas step
by step and watch the column above the valve change colour and the well come alive.</div>
<div class="note">In the code: <code>BoundaryConditions.w_lg</code> and <code>WellProperties.injection_md</code> in
<code>simulator.py</code>; see the example <code>scripts/sim_examples/gl_valve.py</code>.</div>`,
    },
    {
      id: 'solver',
      kicker: 'Chapter 12',
      title: 'From equations to numbers',
      view: 'cells',
      color: 'p',
      tab: 'profile',
      grid: true,
      flow: false,
      labels: ['point0', 'pointN', 'cell'],
      pick: 'cell',
      set: { p_r: 160, u: 0.7, w_lg: 1 },
      html: R`
<p>The balances are differential equations along the pipe. ManyWells cuts the tubing into $N$ cells (50 in this
tour, 100 by default), with $N + 1$ [[grid point|grid points]] from the bottomhole (0) to the wellhead ($N$). At
each point it keeps seven unknowns, the <b>state vector</b>:</p>
$$x_i = [\,p,\ v_g,\ v_l,\ \alpha,\ \rho_g,\ \rho_l,\ T\,]_i$$
<p>Their order is a contract of the code: creating the variables, their bounds and <code>solution_as_df</code> all
depend on it.</p>
<h3>The equations</h3>
<table class="eqs">
<tr><th>Where</th><th>Rows</th></tr>
<tr><td>Each cell $i$</td><td>gas mass, liquid mass, momentum and energy: the balances between points $i-1$ and $i$,
by implicit Euler</td></tr>
<tr><td>Each point</td><td>closures: the slip law, the gas law and the liquid density</td></tr>
<tr><td>The bottomhole</td><td>the gas and liquid inflow, and the inflow temperature</td></tr>
<tr><td>The wellhead</td><td>the choke row, $w_m = w_c$</td></tr>
</table>
<p>That makes $7(N + 1)$ equations in $7(N + 1)$ unknowns, {{n_unknowns}} here. Every equation has a stable ID in
<code>specs/model/</code>, such as DISC-9 for the momentum row, and the code that implements it carries a tag,
<code># spec: DISC-9</code>.</p>
<div class="try"><b>Try it.</b> Click the tubing: the inspector checks the momentum row of that cell with the
solution's numbers. Gravity, friction and acceleration add up to the pressure drop over the cell.</div>
<h3>Two backends</h3>
<ul>
<li><b>CasADi</b>, the default, builds the whole system once as a symbolic graph and solves it with Ipopt, a
Newton-type solver, from several starts. Every physics function must therefore accept CasADi symbols as well as
numbers: no Python <code>if</code> on a value, smooth functions instead.</li>
<li><b>Rust</b> (<code>backend='rust'</code>) shoots. It guesses $p_0$, takes the rates from the inflow model,
marches up cell by cell, solving each cell's seven equations for the next point, and at the top evaluates the choke
row's residual $R(p_0) = w_m - w_c$. Then it searches $p_0$ for the roots of $R$. It is 10 to 30 times faster, and
produced this tour's data.</li>
</ul>
<p>The two backends find the same roots, and the tests compare them on many wells.</p>
<details class="quiz"><summary>How many unknowns does the default well, with 100 cells, have?</summary>
<p>$7 \cdot 101 = 707$.</p></details>
<div class="note">In the code: <code>discretization.py</code> (the rows, DISC-11), <code>solvers/ipopt.py</code>,
<code>solvers/march.py</code>, <code>solvers/roots.py</code>, <code>solvers/rust.py</code>, and the crate in
<code>rust/</code>.</div>`,
    },
    {
      id: 'code',
      kicker: 'Chapter 13',
      title: 'Your map of the code',
      view: 'overview',
      color: 'regime',
      tab: 'profile',
      labels: ['reservoir', 'wellhead', 'choke', 'separator', 'valve', 'tubing', 'compressor'],
      html: R`
<p>Hover over a module to see the part of the well it models; click it to fly there. Everything is under
<code>src/manywells/</code>.</p>
<div class="code-map">
<div class="mod" data-part="path" data-view="trajectory"><code>geometry.py</code><span>the trajectory and the grid</span></div>
<div class="mod" data-part="tubing" data-view="mid"><code>pvt/</code><span>gas, oil and water properties</span></div>
<div class="mod" data-part="reservoir" data-view="reservoir"><code>inflow.py</code><span>the reservoir's inflow</span></div>
<div class="mod" data-part="tubing" data-view="mid"><code>slip.py</code><span>flow regimes and the slip law</span></div>
<div class="mod" data-part="tubing" data-view="mid"><code>friction.py</code><span>friction at the wall</span></div>
<div class="mod" data-part="earth" data-view="heat"><code>thermal.py</code><span>heat exchanged with the rock</span></div>
<div class="mod" data-part="choke" data-view="surface"><code>choke.py</code><span>the choke and critical flow</span></div>
<div class="mod" data-part="grid" data-view="cells"><code>discretization.py</code><span>the cells and their equations</span></div>
<div class="mod" data-part="grid" data-view="overview"><code>solvers/</code><span>root search: CasADi and Ipopt, or the Rust core</span></div>
<div class="mod" data-part="valve" data-view="valve"><code>simulator.py</code><span>WellProperties, BoundaryConditions, SSDFSimulator</span></div>
</div>
<p>Around the simulator: <code>solution.py</code> (roots and the operating point), <code>configurations.py</code> (the
<code>v1.0.0</code> and <code>v2.0.0</code> configurations), <code>sampling/</code> and <code>datasets/</code> (the
datasets), and <code>calibration/</code> (fitting a well to data).</p>
<h3>A first simulation</h3>
<pre><code>from manywells.simulator import WellProperties, BoundaryConditions, SSDFSimulator

wp = WellProperties()                    # a 2000 m vertical well, the default model
sim = SSDFSimulator(wp, backend='rust')  # builds the well's system once
op = sim.simulate(BoundaryConditions(p_r=170, p_s=20, u=0.5))
print(op.p_0, op.label, op.w_res)        # bar, 'stable', kg/s
df = sim.solution_as_df(op)              # one row per grid point</code></pre>
<h3>How we work</h3>
<ul>
<li><b>Specs first.</b> <code>specs/model/</code> is the source of truth for the physics. A change to the physics
comes with its spec change, equation IDs and <code># spec:</code> tags in the same commit, and the maintainer signs
off model changes.</li>
<li><b>Two configurations.</b> The <code>v1.0.0</code> configuration reproduces the model of the paper and the
published datasets exactly, and a new option is off in it. The verifier (<code>verification/</code>) checks it
against reference solutions.</li>
<li><b>Two backends</b>, developed together: a new equation goes into Python and Rust under the same ID.</li>
<li><b>Units</b>: bar and kelvin at every interface.</li>
<li><b>Real-well data</b> is confidential and never goes in the repository.</li>
</ul>
<h3>Where to go next</h3>
<ul>
<li><code>README.md</code> and <code>AGENTS.md</code>: setup, layout and the rules for changing the code</li>
<li><code>docs/simulate.md</code>: setting up and solving a well</li>
<li><code>scripts/sim_examples/</code>: examples to run, such as
<code>uv run python -m scripts.sim_examples.vertical_well</code></li>
<li><code>specs/model/README.md</code>: how the model's parts fit together</li>
<li>The ManyWells paper (Grimstad, Lundby and Andersson, 2026), cited in the README</li>
</ul>`,
    },
  ];

  const GLOSSARY = {
    annulus: 'The ring-shaped space between the tubing and the casing.',
    bar: 'A unit of pressure: 100 000 Pa, about the pressure of the atmosphere at sea level.',
    bottomhole: 'The bottom of the well, where the fluid enters the tubing; grid point 0.',
    'bottomhole pressure': 'The pressure p₀ at the bottom of the well. The model finds it; nobody sets it.',
    casing: 'Steel pipe cemented into the drilled hole, which holds the rock back.',
    choke: 'An adjustable valve at the wellhead that restricts the flow; its opening u goes from 0 to 1.',
    'choked flow': 'Flow through the choke at the speed of sound: the rate no longer depends on the pressure downstream.',
    'drift velocity': 'The velocity at which gas rises through stagnant liquid, v∞ in the slip law.',
    drawdown: 'The reservoir pressure minus the bottomhole pressure, which drives the inflow.',
    'flow regime': 'The pattern gas and liquid form in a pipe: bubbly, dispersed bubbly, slug, churn or annular.',
    'geothermal gradient': 'The rise of the rock\'s temperature with depth, typically 25 to 40 °C per km.',
    GOR: 'Gas–oil ratio: standard cubic metres of gas per standard cubic metre of oil (Sm³/Sm³).',
    'grid point': 'One of the N + 1 points along the tubing where the model keeps the seven unknowns.',
    holdup: 'The share of the pipe filled with liquid, 1 − α.',
    'lift gas': 'Gas injected into the tubing to lighten the column and help the well flow.',
    MD: 'Measured depth: the length along the well\'s path from the surface.',
    'mixture velocity': 'The total volume flow of gas and liquid per unit of the pipe\'s area, v_m.',
    'operating point': 'The stable steady state of a well at given boundary conditions: its pressures, rates and temperatures.',
    packer: 'A seal between tubing and casing that forces the reservoir fluid into the tubing.',
    perforation: 'A hole shot through the casing and cement into the reservoir, where the fluid enters the well.',
    'production tubing': 'The pipe inside the casing that the produced fluids flow up through.',
    'productivity index': 'The inflow rate per bar of drawdown, k_l.',
    PVT: 'Pressure–volume–temperature: the fluid\'s properties, such as density and dissolved gas, as functions of p and T.',
    reservoir: 'Porous, permeable rock holding oil, gas and water under pressure.',
    'Reynolds number': 'ρvD/μ: the ratio of inertial to viscous forces, which decides whether the flow is laminar or turbulent.',
    root: 'A state at which every equation of the discretized model holds: a steady state of the well.',
    separator: 'A vessel at the end of the flowline that separates gas, oil and water, at the pressure p_s.',
    slip: 'The gas moving faster than the liquid.',
    'Sm³': 'Standard cubic metre: a volume measured at standard conditions, 1 atm and 15 °C.',
    'superficial velocity': 'A phase\'s volume flow divided by the whole pipe\'s area: v_sg = αv_g, v_sl = (1 − α)v_l.',
    TVD: 'True vertical depth: the vertical distance below the surface.',
    'void fraction': 'α: the share of the pipe\'s volume (or cross-section) filled with gas.',
    wellhead: 'The valves at the top of the well; grid point N.',
    WLR: 'Water–liquid ratio: the share of water in the liquid, by volume at standard conditions.',
  };

  const HELP = `
<dl>
<dt>Rotate</dt><dd>drag with the left mouse button</dd>
<dt>Pan</dt><dd>drag with the right mouse button, or with Shift</dd>
<dt>Zoom</dt><dd>scroll, or pinch</dd>
<dt>Read a point</dt><dd>hover over the tubing; click it to open the inspector and look inside the pipe</dd>
<dt>Equipment</dt><dd>click the choke, separator, valve, packer or compressor for a description</dd>
<dt>Chapters</dt><dd><kbd>←</kbd> and <kbd>→</kbd>, or the numbers at the top</dd>
<dt>Panels</dt><dd><kbd>L</kbd> hides or shows the lesson, <kbd>C</kbd> the controls and charts (also the buttons at the
top right)</dd>
<dt>Operating point</dt><dd>the three sliders choose among 210 precomputed ManyWells solutions</dd>
<dt>Charts</dt><dd>hover over a chart to read it; in the Profile chart, hovering marks the point in 3D</dd>
</dl>
<p class="muted small">The pipes are drawn about 200 times wider than they are, and the flow is shown sped up (time-lapse) in
3D and slowed down in the inspector. The data comes from <code>explorer/generate_data.py</code>.</p>`;

  const PARTS = {
    choke: ['Production choke', 'An adjustable valve at the wellhead. Its opening, u, sets how much the well produces. <code>choke.py</code>'],
    separator: ['Separator', 'A vessel at the pressure p<sub>s</sub> that splits the stream into gas, oil and water. Outside the model: it sets the pressure downstream of the choke.'],
    wellhead: ['Wellhead', 'The valves on top of the well (the "Christmas tree"), and grid point N of the model.'],
    flowline: ['Flowline', 'The pipe from the choke to the separator. Not modelled: the choke row uses the separator pressure directly.'],
    compressor: ['Lift-gas compressor', 'Compresses gas and sends it down the annulus to the gas-lift valve. The rate is w<sub>lg</sub>.'],
    valve: ['Gas-lift valve', 'Lift gas enters the tubing here, at 1700 m MD (<code>WellProperties.injection_md</code>; INF-9).'],
    packer: ['Packer', 'A seal between tubing and casing: the reservoir fluid must enter the tubing.'],
    perforations: ['Perforations', 'Holes through the casing into the reservoir. The model lumps the inflow into grid point 0.'],
    reservoir: ['Reservoir', 'Porous sandstone holding oil, water and gas at the pressure p<sub>r</sub>. <code>inflow.py</code>'],
    rock: ['Rock', 'The layers above the reservoir. They exchange heat with the well (<code>thermal.py</code>).'],
  };

  Object.assign(MWT, { CHAPTERS, GLOSSARY, HELP, PARTS });
})();
