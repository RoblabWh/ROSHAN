<h1 align="center">ROSHAN</h1>

<p align="center">
  <b>Wildfire simulation and drone-swarm firefighting, built for reinforcement learning.</b><br>
  A fast Rust fire simulator, a swarm of small water-carrying drones, planners that decide
  where the water goes, and a viewer to watch it all.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/cli.md">Commands</a> ·
  <a href="docs/systems.md">How it works</a> ·
  <a href="#results">Results</a>
</p>

<p align="center">
  <img src="docs/media/roshan.gif" alt="Drones fly out from a ground station, drop water on two fires and return" width="960"><br>
  <sub>40 drones from one ground station (top left) put out two fires on real terrain,
  Die Haard near Haltern am See. Time-lapse from the viewer.</sub>
</p>

ROSHAN is a reimplementation of the simulator from the master thesis "Hierarchical
Reinforcement Learning for autonomous UAV-Based Fire Extinguishing", made as a fast base for
experiments.

- **Fire that behaves like fire.** Rothermel spread rates for the 40 Scott & Burgan fuel
  models with wind, slope and moisture, compared with mapped fronts of real wildfires.
  A 60-minute fire on a 100 x 100 map takes about 2 ms.
- **A swarm, not a single aircraft.** Dozens of 40-litre drones fly out from a ground
  station, drop water and return for a fresh battery and tank. Water is scarce, so the
  question is which fronts to fight and which to leave.
- **Planners to beat.** Hand-written rules, a lookahead that simulates its options, and a
  network to train with PyTorch, all measured on the same frozen fires.
- **Real terrain.** Any place in Europe becomes a scenario from its land cover and elevation.

## Quick start

Needs Rust (stable, via rustup), [uv](https://docs.astral.sh/uv/) and a C compiler.

```
uv sync                                               # environment and Rust extension
uv run python -m roshan.ui                            # watch 40 drones fight a fire
uv run python -m roshan.ui --scenario scenarios/haard_station.npz --planner triage
uv run python -m roshan.eval configs/eval_demo.toml   # the planner benchmark
```

Training a planner, building a map of your own and every other command:
[docs/cli.md](docs/cli.md).

From Python:

```python
import roshan
from roshan.scenario import Scenario

env = roshan.AllocateEnv(64, Scenario.load("scenarios/demo.npz"), config={"random_ignitions": 2})
env.step(env.plan("greedy"))       # buffers such as env.drones, env.targets are torch tensors
```

## Main parts

| Part | In one sentence |
|---|---|
| [Rothermel fire model](docs/systems.md#rothermel-fire-model) | The default: Rothermel spread rates for the 40 Scott & Burgan fuels, with wind, slope and moisture, on a grid |
| [FireSPIN fire model](docs/systems.md#firespin-fire-model) | The particle model of the thesis, ported; matches the old code within 1 % |
| [Water](docs/systems.md#water) | Dropped water slows fire and evaporates; a knocked-down cell can re-ignite |
| [Navigate task](docs/systems.md#the-navigate-task) | Drones fly to waypoints without colliding; trains the low-level fly policy |
| [Allocate task](docs/systems.md#the-allocate-task) | A swarm of small drones based at ground stations; a planner says which fire each one flies to, the rest (drop, flight home, battery and tank service) is automatic |
| [Planners](docs/systems.md#planners) | `greedy`, `head`, `flank`, `rollout` (simulates ahead), `triage` (leaves fronts dry that are too intense to be worth the water), `triage_rollout`, and a learned network |
| [Scenarios](docs/systems.md#scenarios) | A map plus fires, ground stations and weather in one `.npz` file |
| [Configuration](docs/systems.md#configuration) | Every setting with its default |

## Results

40 drones of 40 L at one station, two random fires reached at 0.2 ha, 500 validation seeds
per map, 2026-11-20. "Area saved" is the share of what would have burned without drones.

| Planner | Demo map: fire out | Demo map: area saved | Real terrain: fire out | Real terrain: area saved |
|---|---|---|---|---|
| `greedy` (nearest fire) | 17.0 % | 44.2 % | 25.6 % | 50.6 % |
| `triage` (skip fronts too intense to stop) | 21.4 % | 57.0 % | 30.2 % | 59.9 % |
| `triage_rollout` (triage plus lookahead) | 30.8 % | 64.7 % | 34.8 % | 64.1 % |

- **What counts is triage.** On the demo map, leaving the most intense fronts dry saves 13
  points more area than flying to the nearest fire, at the same cost.
- **Team size decides what is possible.** About 80 drones put out most fires that are still
  weak on arrival; fires that have reached heavy shrub are held at the flanks, not put out.
- **No learned planner has been trained on this task yet.** The two triage planners are
  what one has to beat.

All tables, intervals and conditions: [docs/systems.md#results](docs/systems.md#results).
What the numbers do not cover: [known limits](docs/systems.md#known-limits).
