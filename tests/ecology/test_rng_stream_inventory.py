"""Every seeded operation of the ecology run, and what each one's cursor decides.

The run keeps no generator object between decisions. Each seeded operation is
re-derived from the saved root (``TurnoverConfig.seed``) and the saved cursor
(``SteadyState._index`` plus the birth's ordinal and attempt), then handed to a
fresh ``numpy.random.default_rng``. Mutating one saved component at a time
therefore must move exactly the stream it names. Nothing here is market data.
"""

from __future__ import annotations

import numpy as np
import pytest

from liq.evolution.ecology import steady_state as ss
from liq.evolution.ecology.adapters import array_genome
from tests.ecology.test_steady_state import DECISION_POINTS, _run

#: algorithm, root, derivation, cursor of each seeded operation of the run.
INVENTORY = {
    "selection": (
        "numpy PCG64 via default_rng(seed)",
        "TurnoverConfig.seed",
        "SeedSequence([root, index, 0]).generate_state(1)[0]",
        "SteadyState._index",
    ),
    "spawn": (
        "numpy PCG64 via default_rng(seed)",
        "TurnoverConfig.seed",
        "SeedSequence([root, index, 1, ordinal, attempt]).generate_state(1)[0]",
        "SteadyState._index, birth ordinal, redraw attempt",
    ),
}


def _derived(root: int, *path: int) -> int:
    return int(np.random.SeedSequence([root, *path]).generate_state(1)[0])


def test_every_generator_is_built_fresh_from_a_derived_seed(monkeypatch) -> None:
    built: list[int] = []
    real = np.random.default_rng

    def spy(seed=None):
        built.append(seed)
        return real(seed)

    monkeypatch.setattr(array_genome.np.random, "default_rng", spy)
    run = _run()
    port = run.loop.population
    root = run.loop.turnover.seed
    seeds = [seed for _, seed, _ in port.spawned]
    assert seeds and port.selected
    assert all(isinstance(seed, int) for seed in built)
    # no persistent generator: one construction per seeded call, none shared
    assert len(built) == len(seeds) + len(port.selected)
    # every spawn seed is a derivation along (index, 1, ordinal, attempt)
    reachable = {
        _derived(root, i, 1, o, a)
        for i in range(DECISION_POINTS)
        for o in range(run.loop.turnover.replacement_count)
        for a in range(run.loop.turnover.admission_redraws + 1)
    }
    assert set(seeds) <= reachable
    reachable_select = {_derived(root, i, 0) for i in range(DECISION_POINTS)}
    assert set(built) <= reachable | reachable_select
    assert len(set(seeds)) == len(seeds)
    assert not reachable_select & set(seeds)


@pytest.mark.parametrize(
    "mutated",
    [(6, 3, 1, 0), (5, 4, 1, 0), (5, 3, 1, 1), (5, 3, 0, 0)],
    ids=["root", "index", "attempt", "stream-tag"],
)
def test_corrupting_one_saved_component_moves_the_seed(mutated) -> None:
    base = (5, 3, 1, 0)
    root, index, tag, attempt = mutated
    assert _derived(root, index, tag, 0, attempt) != _derived(5, 3, 1, 0, 0)
    assert base != mutated


def test_corrupted_cursor_changes_the_offspring_and_the_selection() -> None:
    run = _run()
    loop, port = run.loop, run.loop.population
    living = tuple(sorted(port.agent_ids()))
    parents = living[:2]

    def offspring(seed: int):
        return port.inner.spawn(parents=parents, seed=seed).genome.genes

    def picks(seed: int):
        fitness = {agent: float(i) for i, agent in enumerate(living)}
        return port.inner.select_parents(fitness=fitness, count=40, seed=seed)

    live_index = loop._index
    base = (
        loop._seed(live_index, ss._SPAWN, 0, 0),
        loop._seed(live_index, ss._SELECTION),
    )
    assert (offspring(base[0]), picks(base[1])) == (
        offspring(base[0]),
        picks(base[1]),
    )
    original_seed = loop.turnover.seed
    corrupted = {
        "index": lambda: setattr(loop, "_index", live_index + 1),
        "ordinal": None,
        "attempt": None,
    }
    for name in ("ordinal", "attempt"):
        pos = (0, 1) if name == "ordinal" else (0, 0, 1)
        assert offspring(loop._seed(live_index, ss._SPAWN, *pos)) != offspring(base[0])
    corrupted["index"]()
    assert offspring(loop._seed(loop._index, ss._SPAWN, 0, 0)) != offspring(base[0])
    assert picks(loop._seed(loop._index, ss._SELECTION)) != picks(base[1])
    loop._index = live_index
    object.__setattr__(loop.turnover, "seed", original_seed + 1)
    try:
        assert offspring(loop._seed(live_index, ss._SPAWN, 0, 0)) != offspring(base[0])
        assert picks(loop._seed(live_index, ss._SELECTION)) != picks(base[1])
    finally:
        object.__setattr__(loop.turnover, "seed", original_seed)


def test_spawn_and_selection_streams_never_share_a_seed_at_one_trigger() -> None:
    run = _run()
    loop = run.loop
    assert loop._seed(7, ss._SELECTION) != loop._seed(7, ss._SPAWN, 0, 0)
