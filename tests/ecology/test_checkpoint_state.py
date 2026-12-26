"""Detached continuation boundaries exercised with state and identity metadata only."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from liq.evolution.ecology import adapters, agent, driver
from liq.evolution.ecology.config import EcologyConfig
from liq.evolution.ecology.fixed_share import (
    CONTRACT_SHA256,
    ETA,
    SHARE_RATE,
    FixedShare,
)
from liq.evolution.ecology.population_accounts import (
    FixedShareAllocation,
    PopulationAccounts,
)
from liq.evolution.ecology.types import ArchiveEntry, Descriptor
from tests.facts.test_agent_state import (
    _founded,
    _lifetime_accounts,
    _pending_checkpoint,
)

AS_OF = datetime(2026, 1, 1, tzinfo=UTC)


def _accounts() -> PopulationAccounts:
    return PopulationAccounts(
        _founded(),
        instrument="state-only",
        sizer=adapters.NullRiskSizer(),
        simulator=adapters.NullExecutionSimulator(),
        opening_equity=1.0,
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", ["intended", "realised"])
def test_restore_refuses_nonfinite_population_positions_before_live_mutation(
    field: str, bad: float
) -> None:
    live = _founded()
    original = live.snapshot()
    changed = replace(original.agents[0], **{field: bad})
    malformed = replace(original, agents=(changed, *original.agents[1:]))
    with pytest.raises(ValueError):
        agent.PopulationState.restored(malformed)
    assert live.snapshot() == original


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_restore_refuses_nonfinite_pending_reading_before_live_mutation(
    bad: float,
) -> None:
    live = _founded()
    original = live.snapshot()
    valid = _pending_checkpoint()
    pending = valid.pending
    assert pending is not None
    assert agent.PopulationState.restored(valid).snapshot() == valid
    readings = dict(pending.readings)
    readings[live.agent_ids()[0]] = (bad, *readings[live.agent_ids()[0]][1:])
    with pytest.raises(ValueError, match="READING"):
        agent.PopulationState.restored(
            replace(valid, pending=replace(pending, readings=readings))
        )
    assert live.snapshot() == original


@pytest.mark.parametrize(
    "invalid", ["dead_originator", "missing_living", "wrong_width"]
)
def test_pending_restore_refuses_origin_or_shape_substitution(invalid: str) -> None:
    live = _founded()
    snapshot = live.snapshot()
    valid = _pending_checkpoint()
    pending = valid.pending
    assert pending is not None
    assert agent.PopulationState.restored(valid).snapshot() == valid
    readings = dict(pending.readings)
    first = live.agent_ids()[0]
    if invalid == "dead_originator":
        readings["departed-origin"] = readings.pop(first)
    elif invalid == "missing_living":
        readings.pop(first)
    else:
        readings[first] = ()
    with pytest.raises(ValueError):
        agent.PopulationState.restored(
            replace(valid, pending=replace(pending, readings=readings))
        )
    assert live.snapshot() == snapshot


def test_population_restore_detaches_all_learned_values() -> None:
    live = _founded()
    snapshot = live.snapshot()
    supplied = dict(snapshot.agents[0].learned_state)
    held = replace(snapshot.agents[0], learned_state=supplied)
    restored = agent.PopulationState.restored(
        replace(snapshot, agents=(held, *snapshot.agents[1:]))
    )
    original = dict(restored.learned_state(held.agent_id))
    supplied[next(iter(supplied))] += 1.0
    assert dict(restored.learned_state(held.agent_id)) == original


def test_accounts_snapshot_preserves_closing_and_closed_identity_state() -> None:
    accounts = _lifetime_accounts()
    first, second = tuple(accounts._accounts)[:2]
    snapshot = getattr(accounts, "snapshot", None)
    assert callable(snapshot), "PopulationAccounts needs detached snapshot()"
    saved = snapshot()
    accounts._closing.clear()
    accounts._closed_at.clear()
    assert saved.closing == (first,)
    assert saved.closed_at == (("departed", AS_OF),)
    restore = getattr(PopulationAccounts, "restored", None)
    assert callable(restore), "PopulationAccounts needs validated restored()"
    population = accounts.population
    assert isinstance(population, agent.PopulationState)
    restored = restore(
        saved,
        population=agent.PopulationState.restored(population.snapshot()),
        sizer=accounts.sizer,
        simulator=accounts.simulator,
    )
    assert restored.snapshot() == saved
    assert restored._accounts[first].step is restored.step
    assert restored._accounts[second].step is restored.step
    assert restored.step is not accounts.step


def test_allocation_snapshot_preserves_both_book_lag_vectors() -> None:
    accounts = _accounts()
    allocation = FixedShareAllocation(
        accounts,
        aggregator=FixedShare(
            contract_sha256=CONTRACT_SHA256, eta=ETA, share_rate=SHARE_RATE
        ),
        risk=adapters.NullPortfolioRisk(),
        band=0.0,
    )
    allocation.ledger = replace(
        allocation.ledger,
        _last=replace(
            allocation.ledger._last,
            agent_ids=("first",),
            shares=(0.25,),
            netted=0.25,
            constrained=0.25,
            sent=0.25,
        ),
        _before=replace(
            allocation.ledger._before,
            agent_ids=("second",),
            shares=(0.5,),
            netted=0.5,
            constrained=0.5,
            sent=0.5,
        ),
    )
    snapshot = getattr(allocation, "snapshot", None)
    assert callable(snapshot), "FixedShareAllocation needs detached snapshot()"
    saved = snapshot()
    assert saved.ledger._last != saved.ledger._before
    assert saved.ledger == allocation.ledger
    assert saved.weights.weights.tobytes() == allocation.weights.weights.tobytes()
    assert not saved.weights.weights.flags.writeable


def test_archive_snapshot_preserves_run_binding_and_exclusion_metadata() -> None:
    population = adapters.ArrayGenomePopulation(
        state=_founded(), descriptor_schema_version="state-descriptors-1"
    )
    first = population.state.agent_ids()[0]
    excluded = ArchiveEntry(
        agent_id=first,
        genome=population.state.genome(first),
        descriptor=Descriptor(
            values=dict.fromkeys(population._axes, 2.0),
            schema_version=population.descriptor_schema_version,
        ),
        objectives={
            f"objective-{index}": 0.0
            for index in range(len(population.archive.objective_directions))
        },
        recorded_at=AS_OF,
    )
    assert not population.record(excluded)
    assert population.excluded() == (excluded,)
    snapshot = getattr(population, "snapshot", None)
    assert callable(snapshot), (
        "ArrayGenomePopulation needs whole archive/exclusion snapshot()"
    )
    saved = snapshot("same-run")
    assert saved.payload.run_id == "same-run"
    population._excluded.clear()
    assert saved.excluded == (excluded,)
    restored = adapters.ArrayGenomePopulation(
        state=_founded(), descriptor_schema_version="state-descriptors-1"
    )
    restore = getattr(restored, "restore_snapshot", None)
    assert callable(restore), (
        "archive restore must retain excluded entries as well as cells"
    )
    with pytest.raises(ValueError):
        restore(saved, "foreign-run")
    assert restored.coverage() == population.coverage()
    assert restored.excluded() == ()
    restore(saved, "same-run")
    assert restored.excluded() == (excluded,)


def test_turnover_snapshot_detaches_absolute_admission_and_firing_cursors() -> None:
    from tests.ecology.test_steady_state import _loop, _turnover

    loop = _loop(turnover=_turnover())
    first = loop.state.agent_ids()[0]
    gene = next(iter(loop._firings))
    loop._index = 7
    loop._born_index[first] = 2
    loop._firings[gene] = 3
    snapshot = getattr(loop, "snapshot", None)
    assert callable(snapshot), "SteadyState needs detached turnover snapshot()"
    saved = snapshot()
    loop._index = 8
    loop._born_index[first] = 4
    loop._firings[gene] = 6
    assert saved.index == 7
    assert dict(saved.born_index)[first] == 2
    assert dict(saved.firings)[gene] == 3
    assert dict(saved.admission_order) == loop._admission_order


def test_decision_clock_snapshot_detaches_both_previous_values() -> None:
    from liq.evolution.ecology.step import DecisionStep

    step = DecisionStep(previous_close=1.0, previous_as_of=AS_OF)
    snapshot = getattr(step, "snapshot", None)
    assert callable(snapshot), "DecisionStep needs snapshot() without replaying a bar"
    saved = snapshot()
    step.previous_close = None
    step.previous_as_of = None
    assert (saved.previous_close, saved.previous_as_of) == (1.0, AS_OF)
    restore = getattr(DecisionStep, "restored", None)
    assert callable(restore), "DecisionStep needs detached restored()"
    restored = restore(saved)
    assert restored.snapshot() == saved and restored is not step


def test_walk_cursor_preserves_absolute_position_and_closed_segments() -> None:
    cursor_type = getattr(driver, "WalkCursor", None)
    assert cursor_type is not None, "driver needs a portable chronology cursor"
    cursor = cursor_type.start(EcologyConfig(run_id="state-only"))
    first = driver.Visit(
        as_of=AS_OF, segment_id="first", segment_role="train", instruments=()
    )
    second = replace(first, as_of=AS_OF + timedelta(days=1), segment_id="second")
    cursor = cursor.advance(first).advance(second)
    assert cursor.next_index == 2
    assert cursor.visits == (first, second)
    assert cursor.departed_segments == ("first",)
    assert cursor.crossings == (
        driver.SegmentCrossing(as_of=second.as_of, left="first", entered="second"),
    )
    for invalid in (first, replace(first, as_of=AS_OF + timedelta(days=2))):
        with pytest.raises(driver.HistoryNotWalkedForward):
            cursor.advance(invalid)
    assert cursor.next_index == 2 and cursor.visits == (first, second)
