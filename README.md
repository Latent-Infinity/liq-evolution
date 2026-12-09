# liq-evolution

Trading strategy evolution layer for the LIQ Stack. Connects the domain-agnostic
[liq-gp](../liq-gp) genetic programming engine to trading-specific primitives,
fitness evaluation, and strategy serialization.

It has two halves:

- **Strategy evolution** -- evolve GP trading programs with label and
  backtest fitness, multi-fidelity screening, walk-forward evaluation,
  quality-diversity archiving, seed templates, regime-structured programs,
  and reproducible run artifacts.
- **Agent ecology** (`liq.evolution.ecology`) -- a population of learning
  agents that walks real market history once, forward, with births and deaths
  between bars instead of generations. See [Agent Ecology](#agent-ecology).

The library cannot submit orders: an import-linter contract in
`pyproject.toml` forbids brokers, execution clients and HTTP transports
anywhere in `liq.evolution`.

## Installation

```bash
uv add liq-evolution
```

Indicator primitives are available by default through
[liq-features](../liq-features), which uses [liq-ta](../liq-ta) as its
calculation backend.

## Quickstart

```python
import numpy as np

from liq.evolution import (
    EvolutionConfig,
    LabelFitnessEvaluator,
    build_gp_config,
    build_trading_registry,
    evolve,
    prepare_evaluation_context,
)
from liq.evolution.config import PrimitiveConfig

# 1. Build the trading primitive registry
registry = build_trading_registry(PrimitiveConfig())

# 2. Prepare synthetic OHLCV data
rng = np.random.default_rng(42)
n = 500
ohlcv = {
    "open": rng.normal(100, 5, n),
    "high": rng.normal(105, 5, n),
    "low": rng.normal(95, 5, n),
    "close": rng.normal(100, 5, n),
    "volume": rng.uniform(1e6, 1e7, n),
}

# 3. Build evaluation context (adds derived series like log_returns)
context = prepare_evaluation_context(ohlcv)

# Add labels: 1.0 where next close > current close
labels = np.zeros(n)
labels[:-1] = (ohlcv["close"][1:] > ohlcv["close"][:-1]).astype(float)
context["labels"] = labels

# 4. Configure evolution
evo_config = EvolutionConfig(
    population_size=100,
    generations=10,
    max_depth=6,
    seed=42,
)
gp_config = build_gp_config(evo_config)

# 5. Evolve
evaluator = LabelFitnessEvaluator(metric="f1")
result = evolve(
    registry=registry,
    config=gp_config,
    evaluator=evaluator,
    context=context,
)

best_fitness = result.fitness_history[-1].best_fitness[0]
print(f"Best fitness: {best_fitness:.4f}")
print(f"Best program: {result.best_program}")
```

## Configuration

### EvolutionConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `population_size` | `int` | 300 | Number of programs in the population (>= 10) |
| `max_depth` | `int` | 8 | Maximum GP program tree depth (>= 2) |
| `generations` | `int` | 50 | Number of evolution generations (>= 1) |
| `seed` | `int` | 42 | Random seed for reproducibility |
| `batch_size` | `int \| None` | `None` | Mini-batch size (`None` = full evaluation) |
| `full_eval_interval` | `int` | 10 | Full evaluation every N generations |
| `primitives` | `PrimitiveConfig` | all enabled | Which primitive categories to register |
| `fitness_stages` | `FitnessStageConfig` | label-only | Fitness evaluation pipeline |
| `parallel` | `ParallelConfig` | sequential | Parallel evaluation settings |
| `gp` | `GPConfig` | defaults | Core GP parameters (rates, tournament, elitism) |
| `warm_start` | `WarmStartConfig` | disabled | Seed programs for warm-starting |
| `fitness` | `FitnessConfig` | single "fitness" objective | Objective names/directions, stage A/B metrics |
| `run` | `EvolutionRunConfig` | see below | Stage budgets and protocol version for deterministic replay |
| `regime` | `RegimeGateConfig` | see below | Regime gating policy at prediction time |

### GPConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `population_size` | `int` | 300 | Population size |
| `max_depth` | `int` | 8 | Maximum tree depth |
| `generations` | `int` | 50 | Number of generations |
| `mutation_rate` | `float` | 0.2 | Overall mutation probability |
| `crossover_rate` | `float` | 0.8 | Crossover probability |
| `tournament_size` | `int` | 3 | Tournament selection size |
| `elitism_count` | `int` | 1 | Elite programs preserved each generation |
| `seed` | `int` | 42 | Random seed |
| `seed_injection` | liq-gp `SeedInjectionConfig \| None` | `None` | Periodic seed injection |
| `constant_opt_enabled` | `bool` | `True` | Enable constant optimization |
| `constant_opt_top_k` | `float` | 0.1 | Fraction of population optimized |
| `constant_opt_mode` | `str` | "top_k" | "top_k" or "probabilistic" |
| `constant_opt_max_evals` | `int \| None` | `None` | Max programs optimized per generation |
| `constant_opt_max_iter` | `int` | 50 | Max optimizer iterations |
| `constant_opt_max_time_seconds` | `float` | 1.0 | Time limit per program |
| `simplification_enabled` | `bool` | `True` | Algebraic simplification |

`build_gp_config(evo_config)` maps these onto liq-gp's `GPConfig`; see the
[liq-gp README](../liq-gp/README.md) for its full settings.

### PrimitiveConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enable_numeric_ops` | `bool` | `True` | Arithmetic operators (+, -, *, /) |
| `enable_comparison_ops` | `bool` | `True` | Comparison operators (>, <, ==) |
| `enable_logic_ops` | `bool` | `True` | Logical operators (and, or, not) |
| `enable_crossover_ops` | `bool` | `True` | Crossover detection operators |
| `enable_temporal_ops` | `bool` | `True` | Temporal/lag operators |
| `enable_series_sources` | `bool` | `True` | Price/volume series terminals |

### Other sections

| Model | Fields (defaults) |
|-------|-------------------|
| `FitnessStageConfig` | `label_metric` ("f1", "precision_at_k", "accuracy"), `label_top_k` (0.1), `use_backtest` (False), `backtest_top_n` (10), `backtest_metric` ("sharpe_ratio", "sortino_ratio", "total_return") |
| `FitnessConfig` | `objectives` (("fitness",)), `objective_directions` (("maximize",)), `metric`, `stage_a_metric` ("f1"), `stage_b_enabled` (False), `top_k_for_backtest` (10) |
| `ParallelConfig` | `backend` ("sequential" or "ray"), `max_workers` (1), `max_in_flight` (4), `max_tasks_per_worker` (100), `memory_limit_mb` (2048), `memory_warn_threshold_mb` (1536), `auto_fallback` (True) |
| `WarmStartConfig` | `seed_programs_path` (None), `mode` ("replace" or "augment") |
| `EvolutionRunConfig` | `protocol_version` ("1.0"), `stage_a_candidate_budget` (5000), `stage_b_candidate_budget` (500), `stage_a_min_candidates` (1), `stage_b_min_candidates` (1), `stage_a_threshold` (0.8) |
| `RegimeGateConfig` | `regime_confidence_threshold` (0.55), `regime_occupancy_threshold` (0.1), `regime_hysteresis_margin` (0.05), `regime_min_persistence` (2) |
| `SerializationConfig` | `schema_version` ("1.0"), `enable_persistent_cache` (False) |

## Fitness Evaluators

All exported from `liq.evolution`:

| Evaluator | What it does |
|-----------|--------------|
| `LabelFitnessEvaluator` | Classification metrics (F1, precision@k, accuracy) against labels in the context |
| `BacktestFitnessEvaluator` | Backtested trading performance via liq-runner |
| `TwoStageFitnessEvaluator` | Fast screening, then expensive refinement of the top candidates |
| `MultiFidelityFitnessEvaluator` | N fidelity levels with direction-aware promotion (`top_k_per_level`) |
| `StrategyEvaluator` | Walk-forward train/validate/test aggregation with evaluation contracts |
| `FitnessEvaluationCache` | Cache keyed by strategy hash, slice and evaluator fingerprint |

`wire_objectives` connects objective names and directions to an evaluator.
Walk-forward split helpers live in `liq.evolution.eval.walkforward`;
strategy constraint checks in `liq.evolution.validation`.

## Quality-Diversity Evolution

`run_qd_evolution(registry, config, evaluator, context, ...)` runs evolution
with a liq-gp `QDArchive` (MAP-Elites style) and samples parents from it,
trading fitness against coverage (`coverage_weight`, default 0.3). Behaviour
descriptors come from `liq.evolution.fitness.behavior_descriptors`; the result
is a `QDEvolutionResult`.

## Seeds and Templates

- **Built-in seed catalog** -- trend, momentum, volatility, candle,
  carry/spread and regime templates: `list_known_strategy_seeds()`,
  `get_seed_template()`, `list_seed_templates_by_role()`,
  `build_strategy_seed(s)()`, `built_in_seed_payloads()`.
- **Seed manifests** -- `load_seed_manifest()` / `load_seed_specs()` /
  `build_seed_programs_from_path()` build seeds from declared specs (examples
  in `examples/seed_configs/`).
- **Champion re-injection** -- `select_seed_champion_pool()`,
  `inject_seed_programs_from_champion_pool()`, `should_inject()` with a
  `SeedInjectionCadence`; `validate_external_seed_payload()` checks seeds from
  outside.
- `template_expander.py` expands CFG-lite regime templates into deterministic
  structured priors.

## Regime Models and Presets

`RegimeModel` (with `RegimeDetector`, `RegimeGate`, `RegimeExpert`,
`RegimeRisk`, `RegimeWeights`) is a typed, block-structured program: a
detector and gate choose when weighted experts act, scaled by a risk block.
liq-gp compiles it to one program. Trained regime detectors can be
materialised as terminals (`liq.evolution.terminals`).

Operational presets: `list_regime_presets()` / `get_regime_preset(name)` --
`"baseline"` (balanced exploration/exploitation) and `"stability_first"`
(lower churn, prioritises stability). See `docs/regime_program_guide.md`.

## Artifacts and Reproducibility

`EvolutionRunArtifact` records a run with a `DependencyFingerprint`,
protocol versions (`GP_PROTOCOL_VERSION`, `EVOLUTION_PROTOCOL_VERSION`) and
`RejectionEvent`s whose reason codes must be known
(`KNOWN_REJECTION_REASON_CODES`). `CandidateArtifact` and `StrategyArtifact`
hold individual results; `LiqStoreEvolutionArtifactStore` persists them to
liq-store. `GPStrategyAdapter` and `GPSignalOutput` hand evolved programs to
liq-runner and liq-signals.

## CLI

```bash
liq-evolution --population-size 200 --generations 30 --max-depth 6 --seed 7 --batch-size 64
```

The CLI validates the options into an `EvolutionConfig` and prints the
resolved configuration as JSON (`{"ok": true, "config": ...}`), or a
structured error with an error code and remediation. It does not run
evolution.

## Agent Ecology

`liq.evolution.ecology` runs a population of agents over real market history,
**once and forward**. At each decision point features are computed once and
broadcast to every agent; each agent forms an intent, is told what it may
hold, has that acted on, and is scored on its own evaluation account. Births
and deaths happen between bars, never at generation boundaries.

- **Agent rule** (`agent.py`) -- standardise the offered features, weight the
  ones the genome switches on by learned weights, and go fully long if the sum
  is above the agent's entry gene; otherwise flat.
- **Learning** (`learning.py`) -- online FTRL-Proximal with forgetting-decayed
  accumulators, chosen by ablation over RLS and normalised OGD.
- **Walking history** (`driver.py`, `step.py`, `substrate.py`) -- strict
  forward walk with walk-forward segments; a future read raises
  `FutureReadError`, out-of-order history raises `HistoryNotWalkedForward`.
- **Turnover** (`steady_state.py`, `population_turnover.py`,
  `inheritance.py`) -- `SteadyState` kills and births agents at triggers
  within configured population bounds; births carry what `Inheritance` says.
- **Allocation and book** (`fixed_share.py`, `book_ledger.py`) -- a
  fixed-share aggregator weights living agents each bar; their positions net
  into one aggregate book whose ledger must reconcile every bar.
- **Descriptors** (`descriptors.py`) -- four normalised behaviour axes
  (`ecology-descriptors-2`) for the diversity record.
- **Configuration** (`config.py`) -- `EcologyConfig` with population,
  learning, turnover and allocation sections.

The ecology reaches the rest of the platform only through seven ports
(`ecology/ports.py`): `BarSource`, `RiskSizer`, `ExecutionSimulator`,
`AgentPopulation`, `SurrogateSource`, `FitnessDeflator`, `PortfolioRisk`.
Adapters live in `ecology/adapters/`: `liq_sim` (the only module that imports
liq-sim), `array_genome` (population over array genomes, using liq-gp's array
operators), `archive_codec` (persisting the diversity archive) and `null`
(conforming test doubles). `liq.evolution.ecology.__all__` is exactly the
ports and the values that cross them; other modules are reached as
attributes. Design records live in `liq-docs/plans/agent-ecology-*`.

## Architecture

```
liq-gp (engine)  -->  liq-evolution (domain)  -->  liq-runner (execution)
                          |
                          +-- primitives/     Trading operators + indicator wrappers
                          |      |
                          |      +-- liq-features  (indicator metadata + param grids)
                          |              |
                          |              +-- liq-ta (indicator computation backend)
                          +-- fitness/        Label metrics & backtest fitness
                          +-- program/        AST, Genome, serialization
                          +-- adapters/       Runner strategy, signal provider, artifact store
                          +-- evolution/      Re-exports from liq-gp engine
                          +-- qd/             QD archive orchestration
                          +-- seed/, seed_catalog/, seeds.py   Seed templates and injection
                          +-- eval/, validation/, terminals/   Walk-forward, constraints, regime terminals
                          +-- ecology/        Agent ecology (ports + adapters)
                          +-- cli/            Config validation CLI
                          +-- config.py       Pydantic v2 configuration
```

**liq-gp** provides the generic GP engine (population init, selection,
crossover, mutation, simplification). **liq-evolution** adds trading-domain
primitives (price series, crossover detection, and indicator primitives
registered through `liq-features`), multi-stage fitness evaluation
(label-based + backtest), and adapters for the execution layer.

## Export / Import

Serialize a winning strategy for deployment:

```python
from liq.evolution import Genome, serialize_genome, deserialize_genome

# Wrap the best program in a Genome
genome = Genome(entry_program=result.best_program)

# Serialize to a portable dict
payload = serialize_genome(genome)

# Deserialize back (requires the same registry)
restored = deserialize_genome(payload, registry)
assert restored.entry_program == genome.entry_program
```

## Exception Hierarchy

```
LiqEvolutionError
├── EvolutionError
│   ├── PrimitiveError
│   │   └── PrimitiveSetupError
│   ├── EvaluationError
│   ├── SerializationError
│   ├── FitnessError
│   │   └── FitnessEvaluationError
│   ├── CandidateArtifactError
│   ├── StrategyArtifactError
│   ├── EvaluationContractError
│   ├── DeterminismViolationError
│   ├── ProtocolVersionError
│   ├── AdapterError
│   ├── ConfigurationError
│   └── ParallelExecutionError
```

Catch `LiqEvolutionError` for a blanket handler, or individual subclasses
for fine-grained control. The ecology package raises its own errors
(`liq.evolution.ecology.errors` and the module that detects each). All invalid configurations raise
`ConfigurationError` at construction time (fail-fast).

## Development

```bash
uv run pytest                          # run tests (~1900)
uv run lint-imports --config pyproject.toml   # no-broker import contract
uv run ruff check src/ tests/          # lint
uv run ruff format src/ tests/         # format
uv run ty check src/                   # type check
```

## Operational Notes (Stage 6 hardening)

- **Walk-forward split failures**
  - Missing or malformed split metadata in `WalkForwardSplit` is validated before
    evaluation; invalid folds are rejected before market simulation starts.
  - `FoldResult.slice_id` is propagated to evaluator metadata and used as the
    cache key to keep walk-forward reuse behavior stable.
- **Evaluator contract faults**
  - Lexicase selection (`selection_mode=lexicase`) requires
    `METADATA_KEY_SLICE_SCORES` and a parseable `METADATA_KEY_RAW_OBJECTIVES`
    tuple. A mismatch raises `ValueError` early.
  - Constraint violations appear in `METADATA_KEY_CONSTRAINT_VIOLATIONS` and are
    added as additional slice-score penalty cases.
- **Evaluation cache behavior**
  - Cache key is `(strategy_hash, slice_id, evaluator_fingerprint)`.
  - Config hashes include objective names/directions, split behavior, cost-model
    options, and descriptor schema version.
  - Cache misses are expected when objective sets or schema versions change; this
    prevents stale reuse across experiment variants.
- **Multi-fidelity control**
  - Expensive levels should only evaluate promoted candidates. If promotion
    thresholds or strategy budgeting are too aggressive/lenient, coverage and
    sample quality degrade. Verify `top_k_per_level`, promotion strategy, and
    level ordering for your domain.

## Stage 10 examples

Runnable demonstration scripts:

```bash
python liq-evolution/examples/evolve_trading_strategy.py
python liq-evolution/examples/two_stage_evolution.py
python liq-evolution/examples/regime_switching_demo.py
python liq-evolution/examples/artifact_replay_demo.py
```

## Regime presets

Runnable preset demos:

```bash
python liq-evolution/examples/baseline_regime_preset_demo.py
python liq-evolution/examples/stability_first_regime_preset_demo.py
```

Documentation:

- `liq-evolution/docs/regime_program_guide.md`
