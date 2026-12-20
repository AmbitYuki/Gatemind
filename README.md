# GateMind

**A 4v4 UAV simulator and a language-model commander for competitive gate racing.**

[Run a match](#run-a-match) · [Benchmark](#cpu-benchmark) · [Commander design](#how-the-commander-works) · [Training](#training) · [Tests](#tests) · [Results workbook](docs/results/GateMind_Test_Results.xlsx)

![Windy arena replay with eight UAVs, a live influence map, gate ownership and goal arrivals. ETA-Hungarian beats Flank 140 to 120.](docs/figures/windy.gif)

*Match M0033. Flank claims the first gate. ETA-Hungarian takes four of the next five and wins 140–120 in 12.65 seconds.*

When two teammates are heading for the same gate, should one of them turn toward the finish? The first team through a gate earns **10 points**, but every UAV that reaches its goal earns **25 points**. GateMind lets you try both choices from the same simulator state and compare the outcomes against different rivals.

The learned commander combines semantic field tokens with a decoder and trains against a league of opponents. The **CPU benchmark** below compares two rule-based commanders that run without a model checkpoint.

## Run a match

Use Python 3.10 or newer. From the repository root, install the simulator and visualization tools, then replay the match above.

```bash
python -m pip install -e ".[dev]"
python scripts/visualize_match.py --config configs/tiny.yaml \
  --a eta_hungarian --b flank --arena windy \
  --seed 2976351511 --every 2
```

The script writes seven top-down PNGs to `runs/tiny/frames/`, from 0 through 12 seconds. To explore the dual-view replay above, open [docs/replay.html](docs/replay.html) locally after downloading the repository. The player includes six matches and works offline.

| Arena | Fixed obstacles | Moving obstacles | Wind zones |
| --- | ---: | ---: | ---: |
| `open` | 8 | 0 | 0 |
| `dynamic` | 8 | 4 | 0 |
| `windy` | 8 | 4 | 3 |

Every arena measures 24 × 16 × 4 m and contains six gates. A match ends when all gates have been claimed and all eight UAVs have arrived, or when the clock reaches 90 seconds.

<details>
<summary><strong>Try a four-match evaluation without model weights</strong></summary>

```bash
python scripts/evaluate.py --config configs/tiny.yaml \
  --commander eta_hungarian --matches 2 --out runs/demo \
  --set 'eval.seen=["flank"]' 'eval.unseen=["mirror"]'
```

This runs both starting sides against Flank and Mirror in the Open arena. The report goes to `runs/demo/eval_eta_hungarian.json`. The explicit rival lists exclude `indep_rl`, which requires its own checkpoint. The script writes `NaN` for the unused token count of a scripted policy.

</details>

## CPU benchmark

**ETA-Hungarian earned 22.7 percentage points more win credit than Greedy Gate** across 1,680 matches. It led on 53 of 60 layouts, trailed on six and tied on one.

| Commander | Wins | Draws | Losses | Win credit | Mean margin | Median time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ETA-Hungarian | 646 | 153 | 41 | **86.0%** | +21.79 pts | 13.78 s |
| Greedy Gate | 404 | 256 | 180 | 63.3% | +7.47 pts | 16.20 s |

Win credit counts a draw as half a win. Margin is the commander's final score minus the rival's score. Both commanders faced seven opponents on the same 20 layouts per arena and played both starting sides.

![Win credit by opponent. The largest gap is 36.7 percentage points against Greedy and the smallest is 4.2 points against Mirror.](docs/figures/benchmark.png)

[Greedy Gate](gatemind/scripted/common.py) sends each UAV to its fastest available gate, so teammates can converge on the same target. ETA-Hungarian minimizes total estimated arrival time across the team. It assigns at most one UAV to each gate and allows several to head for the goal.

The 95% interval for the win-credit difference was **+18.4 to +26.6 percentage points**. The 10,000 bootstrap samples drew entire layouts within each arena, keeping opponents, policies and starting sides together.

[Individual matches](docs/results/Matches.csv) · [All 42 matchups](docs/results/Matrix.csv) · [Paired estimates](docs/results/Paired.csv) · [Excel workbook](docs/results/GateMind_Test_Results.xlsx)

<details>
<summary><strong>Reproduce the 1,680-match comparison</strong></summary>

Run this Python example from the repository root after installation. Each group of 40 matches uses 20 layouts with the sides reversed on the second game of each pair. The API exposes the benchmark's base seed through `seed0`.

```python
from gatemind.config import Config
from gatemind.eval.evaluate import evaluate_commander
from gatemind.scripted.registry import build_scripted

cfg = Config()
cfg.eval.unseen = ("blocker", "lure", "mirror")

for name in ("eta_hungarian", "greedy_gate"):
    results = evaluate_commander(
        build_scripted(name), cfg, matches_per_pair=40, seed0=41
    )
    total = sum(r.n for r in results.values())
    credit = sum(r.wins for r in results.values()) / total
    margin = sum(r.score_diff for r in results.values()) / total
    print(f"{name}: {total} matches, {credit:.1%} win credit, {margin:+.2f} points")
```

The reference run used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 on Linux x86-64. The simulator queues scripted decisions with a 5 ms delay. That setting models command latency and is independent of CPU execution time.

</details>

### Two gates changed the winner

On the same Windy layout, ETA-Hungarian beat Flank by 20 points and lost to Never-yield by 20. Both teams finished with four arrivals in each match. The entire 40-point swing came from gates **G1 and G2** changing hands.

![Scoring timelines for M0033 and M0035 show the ownership reversal of G1 and G2.](docs/figures/two-outcomes.png)

## How the commander works

Once per second, the learned commander selects **one objective and one maneuver per UAV**. The executor tracks those decisions at 20 Hz. It uses control barrier functions and a quadratic program to adjust acceleration near obstacles and other vehicles.

![The default 118-position input contains 25 prefix positions, 16 field tokens, 20 entities, 48 event positions and nine queries. The directive heads read decoder outputs and send commands to the executor.](docs/figures/commander.png)

The [scene encoder](gatemind/tokenization/scene.py) keeps individual entities alongside five spatial fields. The influence field compares the two teams' reach. The other four describe risk, wind in two directions and obstacle occupancy. A salience gate retains up to 20 entities and keeps the gate and goal targets available for assignment.

![Five spatial fields from the same Windy arena at five seconds. The scene contains 31 entities and two contested gates.](docs/figures/fields.png)

The [directive heads](gatemind/models/heads.py) produce a masked Sinkhorn assignment plan and scores for four maneuvers, `advance`, `yield`, `detour` and `hold`. The model also estimates rival intent and the value of contested gates.

## Training

### Stage 1. Learn from a search oracle

The [oracle](gatemind/oracle/search.py) ranks joint assignments by arrival time and gate coverage, then uses fictitious play to solve a restricted zero-sum game. The collection run retained up to 64 candidates per team and used 300 iterations per decision.

The trainer uses the oracle’s objective and maneuver labels to supervise the commander. Across 72 episodes, the oracle labeled **1,289 snapshots and 5,156 UAV decisions**. Exploration changed 711 submitted commands. The workbook keeps both versions so readers can distinguish the supervisory label from the action that produced the next state.

<details>
<summary><strong>Inspect a 64 × 64 payoff matrix and solver convergence</strong></summary>

![Oracle search at snapshot O012-05. The matrix compares 4,096 assignments and the curves show the upper and lower bounds over 300 iterations.](docs/figures/oracle.png)

The matrix entries estimate the value of a gate assignment. Match scores are recorded separately. Only one label in this corpus used `detour`, so the sample offers little evidence about learning that maneuver.

</details>

### Stage 2. Compare alternative commands

The [rollout evaluator](gatemind/training/rollout.py) restores one saved state, changes the first directive and reuses the same noise for each candidate facing a given rival. After the first decision, ETA-Hungarian replans once per second.

During training, [counterfactual group-relative optimization](gatemind/training/stage2.py) compares returns within each group of candidate commands. The league samples difficult opponents more often as the commander learns.

The CPU experiment compared four scripted commands against four rivals at 36 saved states, giving **576 four-second rollouts**. At five states, the best average return and the best soft minimum selected different commands. The soft minimum gives more weight to weak outcomes against particular rivals.

![At the opening state B001, Flank averaged +9.54 but returned −17.35 against Never-yield. ETA-Hungarian had the highest soft minimum.](docs/figures/rollouts.png)

[Branch returns](docs/results/Branches.csv) · [Candidate rankings](docs/results/Candidates.csv) · [League sampling](gatemind/training/league.py)

<details>
<summary><strong>Train the compact decoder with PyTorch</strong></summary>

The following commands describe the training path. The recorded experiments exercised oracle collection and fixed-policy rollouts without updating model weights.

```bash
python -m pip install -e ".[torch,dev]"
python -m pytest -q tests/test_models.py
python scripts/collect_corpus.py --config configs/tiny.yaml --n 600
python scripts/train_stage1.py --config configs/tiny.yaml
python scripts/train_stage2.py --config configs/tiny.yaml --iterations 10
python scripts/evaluate.py --config configs/tiny.yaml \
  --commander gatemind --checkpoint runs/tiny/stage2.pt \
  --set 'eval.unseen=["blocker","lure","mirror"]'
```

The [tiny configuration](configs/tiny.yaml) defaults to three Stage 2 iterations. The [trainer](gatemind/training/stage2.py) saves a checkpoint every ten iterations, so the example runs ten to produce `runs/tiny/stage2.pt`.

For Qwen2.5-1.5B with LoRA, install `python -m pip install -e ".[llm,dev]"` and use [configs/default.yaml](configs/default.yaml). This configuration targets GPU training and requires access to the pretrained weights.

</details>

## Tests

```bash
python -m pytest -q
```

The [recorded test run](docs/results/Tests.csv) used the repository's [built-in runner](tests/run_all.py). **38 tests passed, 0 failed and 9 were skipped** because PyTorch was unavailable. The skipped checks include gradient flow, checkpoint restoration and fitting a small training batch. The benchmark does not establish trained-model performance.

The simulator assumes homogeneous vehicles, full observability and point-mass dynamics. It does not model rotor dynamics or sensor errors. Contact counts describe simulated events and cannot establish real-world flight safety.

## Repository map

| Area | Entry points |
| --- | --- |
| Simulation and control | [Arena and scoring](gatemind/sim/env.py), [executor](gatemind/control/executor.py), [barrier constraints](gatemind/control/cbf.py), [QP solver](gatemind/control/qp.py) |
| Scene representation | [Field maps](gatemind/tokenization/fields.py), [arrival margins](gatemind/tokenization/arbitration.py), [embeddings](gatemind/tokenization/embedding.py) |
| Models and policies | [GateMind](gatemind/models/gatemind.py), [decoder backbones](gatemind/models/backbone.py), [baselines](gatemind/baselines/), [scripted rivals](gatemind/scripted/opponents.py) |
| Training | [Corpus collection](gatemind/oracle/dataset.py), [distillation](gatemind/training/stage1.py), [counterfactual updates](gatemind/training/stage2.py), [PPO](gatemind/training/ppo.py) |
| Evaluation | [Match runner](gatemind/eval/runner.py), [metrics](gatemind/eval/metrics.py), [scripts](scripts/), [experiment data](docs/results/) |
