# ManyWells explorer

A 3D model of one well, with thirteen short chapters that explain what ManyWells computes and where in the code it
does so. It is written for newcomers who know mechanics, a little thermodynamics and calculus, but not fluid mechanics
or petroleum engineering.

The chapters:

1. A well, from the reservoir to the separator
2. The parts of a well, and its trajectory
3. Gas and liquid: the void fraction and the fluid model
4. Pressure drives the flow: the inflow
5. Where the pressure goes: the momentum balance
6. Bubbles, slugs and annular flow: the flow regimes
7. The gas overtakes the liquid: the slip law
8. Temperature along the well: the energy balance
9. The choke sets the rate
10. Finding the operating point: stable and unstable roots
11. Gas lift
12. From equations to numbers: cells, unknowns and the solver
13. A map of the code

## Opening it

The explorer is published at <https://solution-seeker-as.github.io/manywells/> by `.github/workflows/pages.yml`,
from `develop` until v2.1.0 and from `main` from v2.1.0 on: a change to `explorer/` goes live when it reaches that
branch.

To open a copy of your own, open `index.html` in a browser. three.js and KaTeX load from the jsDelivr CDN, so the page needs an internet
connection. If the browser refuses to load the page's scripts from a local file, serve the folder instead, from the
project root:

```bash
python3 -m http.server 8000 --directory explorer
```

and open <http://localhost:8000>. The page is made for a desktop browser at least 1280 pixels wide. In a narrower
window, the Lesson and Controls buttons at the top hide either panel.

Drag to rotate, scroll to zoom, right-drag to pan. Hover over the tubing to read the state at a point, and click it to
open the inspector, which shows the flow inside the pipe and checks the slip law and the momentum row of that cell
against the solution. The Help button lists the rest.

## What is real and what is drawn

Every number in the page comes from ManyWells: `generate_data.py` solves the example well of the README's figure
(`scripts/figures/main_figure.py`) with the Rust core, with 50 cells, and writes the solutions to `data.js`.

- The three sliders choose among 210 operating points (3 reservoir pressures, 10 choke openings, 7 lift-gas rates).
  Each has every root the solver found, with its full state at every grid point.
- The charts use a finer grid of operating points, the tubing-and-choke curve at fixed liquid rates
  (`FixedFlowRate`), and the flow-regime classifier evaluated over a grid of superficial velocities.
- The inspector's temperature terms are computed in the generator with the model's own thermal functions.

The drawing is not to scale: the pipes are about 200 times wider than they are, and the flow is sped up in the 3D
view and slowed down in the inspector. The dots move at each phase's velocity, with a density that follows its volume
fraction, and the inspector's bubbles, slugs and films sketch each regime; neither simulates individual bubbles. The
rock layers are decoration: the model sees the rock only through its temperature, linear in true vertical depth from
the surface to the reservoir.

## Regenerating the data

After a change to the model, regenerate `data.js` from the project root:

```bash
uv run python explorer/generate_data.py
```

It takes a few minutes on several cores; `--processes 1` runs it in one process. The page needs no build step.

## Files

| File | Contents |
|---|---|
| `index.html`, `style.css` | the page and its layout |
| `generate_data.py` | solves the example well and writes `data.js` |
| `data.js` | the generated solutions; do not edit |
| `js/util.js` | quantities derived from a solution, colour maps, formatting |
| `js/content.js` | the chapters, the glossary and the help text |
| `js/scene.js` | the 3D well, the rock, the surface equipment and the flow dots (three.js) |
| `js/microscope.js` | the inspector's view inside the pipe |
| `js/charts.js` | the small canvas charts |
| `js/app.js` | the controls, the charts' data, the inspector and the chapters |
