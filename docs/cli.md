# Commands

Every program of ROSHAN and its flags. How the parts work is in [systems.md](systems.md).

All Python programs are started with `uv run`, which builds the Rust extension first when a
Rust file changed. Commands are run from the repository's root.

| Program | What it is for |
|---|---|
| [`roshan.ui`](#viewer-roshanui) | Viewer and scenario editor |
| [`roshan.geo`](#real-terrain-roshangeo) | Scenarios from real terrain |
| [`roshan.rl.train_planner`](#train-a-planner-roshanrltrain_planner) | Train a planner |
| [`roshan.rl.train`](#train-a-fly-policy-roshanrltrain) | Train a fly policy |
| [`roshan.eval`](#evaluate-roshaneval) | Run planners on fixed seeds |
| [`roshan.eval.paired`](#compare-two-runs-roshanevalpaired) | Paired statistics on two runs |
| [`roshan.tune`](#tune-the-triage-rule-roshantune) | Tune the triage planner |
| [`roshan.experiment`](#experiment-files-roshanexperiment) | Print an experiment file with every default |
| [`roshan.validate`](#fire-model-against-observed-fires-roshanvalidate) | The fire model against observed fires |
| [Tests and benchmarks](#tests-and-benchmarks) | |

Two terms used throughout:

- An **experiment file** is a `.toml` file in `configs/` that says what a training or
  evaluation run does ([details](systems.md#experiment-files)). Every run writes the full
  settings it used into its output directory, as `experiment.toml` or `evaluation.toml`.
- A **planner** is named `off`/`none`, `greedy`, `head`, `flank`, `rollout`, `triage` or
  `triage_rollout` ([what each does](systems.md#planners)). Wherever a planner name is
  accepted, the path of a trained checkpoint (`.pt`) works too.

## Viewer (`roshan.ui`)

```
uv run python -m roshan.ui
```

Opens the demo scenario: 40 small drones fly out from a ground station, drop water on the
fire and come home for a fresh battery and tank.

| Flag | Meaning |
|---|---|
| `--scenario FILE` | Open a saved scenario (`.npz`), for example `scenarios/haard.npz`. With a ground station in it the drones run; without, the fire alone |
| `--planner NAME` | Who assigns targets to the drones: `off`, `greedy` (default), `head`, `flank`, `rollout`, `triage`, `triage_rollout`, or a checkpoint such as `runs/planner/planner.pt` |
| `--fire-model rothermel\|firespin` | Which fire model runs (default `rothermel`); with `firespin` the particles are drawn |
| `--preburn SECONDS` | Let the fires burn this long before the drones start |
| `--experiment FILE` | The scenario and settings of an experiment file, or of a run's `experiment.toml` / `evaluation.toml`, exactly as training and evaluation run them. Not together with `--fly`, `--fire-model` or `--preburn` |
| `--seed N` | The episode to show, for example an `Episode_Seed` from an evaluation CSV |
| `--fly CHECKPOINT` | Show the navigate task flown by a trained fly policy; `--fly none` shows it without a policy (pick a pilot in the side panel or steer by hand) |
| `--drones N` | Number of drones in the navigate task |

To look at one episode of an evaluation, give the run's record and the seed. The `fire #`
in the status bar then equals the CSV's `Fire_Fingerprint`:

```
uv run python -m roshan.ui --experiment runs/eval_demo/evaluation.toml --seed 1000001
```

In the window you can pause, change speed, ignite, drop water, place fires and ground
stations, and inspect a drone's observation and reward terms. The menus open and save
scenarios, fetch real terrain, load checkpoints, switch fire model and task, set every
simulation parameter and choose what the map shows. Help lists the shortcuts.
[More](systems.md#viewer-and-scenario-editor).

## Real terrain (`roshan.geo`)

Land cover (CLC+ Backbone, 10 m) and elevation of a place in Europe as a scenario
([details](systems.md#real-terrain)).

```
uv run python -m roshan.geo fetch --lat 51.72 --lon 7.19 --km 2 1.5 --out scenarios/haard.npz
```

| Command | Meaning |
|---|---|
| `fetch --lat LAT --lon LON --out FILE` | Download the map around a point and write a scenario |
| `fetch ... --km WIDTH HEIGHT` | Size of the map in km (default 1.5 by 1.0) |
| `fetch ... --year 2018\|2021` | Which land-cover layer (default 2021) |
| `import-tif FILE --out FILE` | Convert a map of the old ROSHAN |
| `refuel FILE` | Rebuild the fuel of a saved scenario from its land cover, after the land-cover to fuel table changed |

## Train a planner (`roshan.rl.train_planner`)

```
uv run python -m roshan.rl.train_planner configs/planner.toml
```

Trains the planner network as the experiment file says: first by imitating a planner, then
optionally with PPO. Writes `runs/planner/` with `imitation.pt`, `planner.pt` and
`experiment.toml` ([details](systems.md#planner-rltrain_plannerpy-plannernet)).

The whole way from training to a number:

```
# 1. train
uv run python -m roshan.rl.train_planner configs/planner.toml

# 2. watch it assign targets
uv run python -m roshan.ui --planner runs/planner/planner.pt

# 3. measure it: add it as an arm to configs/eval_demo.toml
#    ([arms.learned] with policy = "runs/planner/planner.pt"), then
uv run python -m roshan.eval configs/eval_demo.toml
```

Flags override the file; without a file they set a run from the defaults.

| Flag | Meaning |
|---|---|
| `--out DIR` | Output directory (default `runs/<name of the file>`, or `runs/planner`) |
| `--force` | Write over a run that is already in the output directory; refused otherwise |
| `--scenario FILE` | The map to train on |
| `--config JSON` | Settings of the allocate task; replaces the file's `[allocate]` |
| `--envs N` | Environments run in parallel |
| `--seed N` | Training seed |
| `--teacher greedy\|rollout` | The planner to imitate before PPO |
| `--imitation-steps N`, `--imitation-envs N` | Length and width of the imitation phase |
| `--updates N` | PPO updates after the imitation; 0 for imitation only |
| `--critic-updates N` | Updates at the start that train only the value function |
| `--init CHECKPOINT` | Start from the weights of a checkpoint |
| `--lr X`, `--entropy X` | Learning rate and entropy bonus of PPO |

## Train a fly policy (`roshan.rl.train`)

```
uv run python -m roshan.rl.train configs/fly.toml
```

Trains the low-level policy that flies a drone to a waypoint without colliding (minutes).
Writes `runs/fly/` ([details](systems.md#fly-policy-rltrainpy-flynet)).

| Flag | Meaning |
|---|---|
| `--out DIR`, `--force` | As for the planner (default `runs/<name of the file>`, or `runs/navigate`) |
| `--envs N`, `--updates N`, `--seed N` | Override the file |
| `--evaluate PILOT` | No training: fly 1000 unseen episodes with an untrained pilot (`straight`, `scripted`, `decentral`) or a `fly.pt` |
| `--drones N` | With `--evaluate`: number of drones (default 4) |

Training curves of both trainers: `uv run tensorboard --logdir runs`.

## Evaluate (`roshan.eval`)

```
uv run python -m roshan.eval configs/eval_demo.toml
```

Runs every planner ("arm") of the file on the same validation seeds and writes
`runs/eval_demo/` with one CSV per arm (a row per episode), `summary.md` and
`evaluation.toml` ([details](systems.md#evaluation)). While it runs it prints a line per
finished episode.

The evaluation files in `configs/`:

| File | What it runs |
|---|---|
| `eval_demo.toml` | The planner benchmark on the demo map |
| `eval_haard.toml` | The same benchmark on real terrain (Die Haard) |
| `eval_explore.toml` | Explorer drones find and follow two fires nobody was told about |
| `eval_limit.toml` | The limit study: three fires found later and a stronger wind, beyond what the drones can hold |

With a file:

| Flag | Meaning |
|---|---|
| `--out DIR` | Output directory (default `runs/<name of the file>`) |
| `--force` | Write over an evaluation that is already there |
| `--config JSON` | Change settings of the file's `[allocate]`, for example `'{"drones_per_station": 80, "pads": 16}'` |
| `--sim JSON` | Change settings of the file's `[sim]`, for example `'{"fire_model": "firespin"}'` |
| `--split val\|test` | Which frozen seed list (default `val`) |
| `--n N` | Only the first N seeds |

A sweep is a loop over one of these:

```
for n in 20 40 80; do
  uv run python -m roshan.eval configs/eval_demo.toml --config "{\"drones_per_station\": $n}" --out runs/team_$n
done
```

Without a file, one planner is run and one CSV written:

```
uv run python -m roshan.eval --scenario scenarios/demo.npz --policy greedy --out greedy.csv
```

| Flag | Meaning |
|---|---|
| `--scenario FILE` | The map |
| `--policy NAME` | The planner, or a checkpoint |
| `--out FILE` | The CSV to write; the record goes next to it |
| `--horizon SECONDS` | Lookahead of the rollout planners (default 300) |
| `--sample` | Sample from a learned planner instead of taking its best guess |
| `--fly CHECKPOINT` | Let a trained fly policy steer the drones instead of the scripted controller; `--fly decentral` uses the hand-written decentralised pilot |
| `--config`, `--sim`, `--split`, `--n` | As above. Without a file the task is the default one; `--config '{"random_ignitions": 2, "random_wind": true, "preburn_s": 1800, "preburn_cells": 20}'` gives the benchmark's task |

## Compare two runs (`roshan.eval.paired`)

```
uv run python -m roshan.eval.paired --arm greedy greedy.csv --arm triage triage.csv
```

Paired statistics of two CSVs made on the same seeds: fires put out by both, by one, by
neither; the difference in time and burned area with bootstrap intervals. An evaluation
file does the same for the two arms named in its `pair`.

| Flag | Meaning |
|---|---|
| `--arm NAME CSV` | An arm; give it at least twice |
| `--pair A B` | Which two arms to pair (default: the first two) |
| `--ci X` | Confidence level (default 0.95) |
| `--boot N` | Bootstrap samples (default 2000) |
| `--seed N` | Seed of the bootstrap |

## Tune the triage rule (`roshan.tune`)

```
uv run python -m roshan.tune configs/eval_demo.toml
```

Searches the four numbers of the `triage` planner on training seeds for the task of an
evaluation file (about 6 minutes) and prints them for `[allocate.triage]`.

| Flag | Meaning |
|---|---|
| `--config JSON` | Change settings of `[allocate]`, for example another team size |
| `--seeds N` | Training seeds per candidate (default 1000) |
| `--generations N` | Rounds of the search (default 12) |
| `--fix NAME ...` | Numbers to leave as the file has them |

## Experiment files (`roshan.experiment`)

```
uv run python -m roshan.experiment planner     # or: fly, eval
```

Prints an experiment file with every setting at its default, as a start for a new one.

## Fire model against observed fires (`roshan.validate`)

Compares the fire model with the mapped fronts of Portuguese wildfires (PT-FireSprd v2).
Needs the dataset unpacked into `data/firesprd/` and the extra packages of the `validate`
group ([details and results](systems.md#fire-model-against-observed-fires)).

```
uv run --group validate python -m roshan.validate calibrate
uv run --group validate python -m roshan.validate test
```

| Command or flag | Meaning |
|---|---|
| `calibrate` | Observed spread rates per land-cover class against every fuel model |
| `test` | Simulated against observed fronts of the held-out fires, 1 to 12 h ahead |
| `--qc N` | `calibrate`: lowest quality flag used (1 worst, 5 best; default 3) |
| `--set CLASS=MODEL ...` | Try another fuel model for a land-cover class, for example `--set 2=SH9 5=SH7` |
| `--label NAME` | `test`: name of the result file (default `table`) |

## Tests and benchmarks

| Command | What it does |
|---|---|
| `uv run pytest` | Python tests |
| `cargo test --workspace --exclude roshan-py --release` | Rust tests |
| `uv run python tests/viewer_check.py --auto` | Checks the viewer from Python (opens windows briefly) |
| `uv run python -m roshan.bench` | Simulator throughput over thread counts |
| `cargo run --release -p roshan-core --example bench` | Fire and planner timings, shape accuracy of the fire |
| `cargo run --release -p roshan-core --example calibrate` | The tables behind the calibration |
| `cargo run --release -p roshan-ui --example viewer` | The viewer without Python (`-- navigate` or `-- firespin` for the other modes) |
