import unittest
from dataclasses import dataclass, fields
from types import SimpleNamespace as NS
from unittest.mock import patch

from liq.evolution.ecology.adapters import native_account_factory as factory_module
from liq.evolution.ecology.adapters.native_account import NativeEcologyAccount
from liq.evolution.ecology.checkpoint_state import StateRefused


@dataclass(frozen=True)
class Context:
    run_id: str
    owner_id: str
    instrument: str
    participation: None = None


class Capital:
    def __str__(self):
        return "opaque-held-capital"


class NativeWorkTests(unittest.TestCase):
    def held(self, work):
        factory = factory_module.NativeAccountFactory.__new__(
            factory_module.NativeAccountFactory
        )
        context = Context("technical-run", "template-owner", "technical-instrument")
        presentation, capital = object(), object()
        for name, value in (
            ("work", work),
            ("context", context),
            ("presentation", presentation),
            ("fx_rates", {}),
            ("_initial_capital", capital),
        ):
            object.__setattr__(factory, name, value)
        native = NativeEcologyAccount.__new__(NativeEcologyAccount)
        agent, sizer, step, log = (
            NS(agent_id="actual-owner"),
            object(),
            object(),
            object(),
        )
        opening = NS(
            agent=agent,
            sizer=sizer,
            step=step,
            log=log,
            instrument=context.instrument,
            opening_equity=Capital(),
        )
        bound = NS(
            schema_version=1,
            profile="native_fifo_ecology_venue",
            context=Context(context.run_id, agent.agent_id, context.instrument),
            run_id=context.run_id,
            owner_id=agent.agent_id,
            instrument=context.instrument,
            cost_presentation=presentation,
            fx_rates={},
            opening=opening,
        )
        vars(native).update(
            agent=agent,
            sizer=sizer,
            step=step,
            log=log,
            simulator=presentation,
            instrument=context.instrument,
            bindings=bound,
            _session=NS(_work=work),
        )
        return factory, native, capital

    def test_none_and_bound_runtime_owner_preserve_same_actual_account_and_single_leaf_call(
        self,
    ):
        for work in (None, object()):
            factory, native, capital = self.held(work)
            calls = []

            def decimal(value, calls=calls, capital=capital):
                calls.append(value)
                return capital

            with (
                self.subTest(work=work),
                patch.object(factory_module, "Decimal", decimal),
            ):
                self.assertIs(factory._admit(native), native)
            self.assertEqual(calls, ["opaque-held-capital"])

    def test_foreign_session_owner_refuses_before_provenance_render_or_context_copy(
        self,
    ):
        factory, native, _ = self.held(object())
        native._session._work = None
        with (
            patch.object(
                factory_module, "Decimal", side_effect=AssertionError("unpaid render")
            ),
            patch.object(
                factory_module,
                "replace",
                side_effect=AssertionError("early context copy"),
            ),
            self.assertRaises(StateRefused),
        ):
            factory._admit(native)

    def test_runtime_owner_is_excluded_from_factory_economic_comparison_and_repr(self):
        field = next(
            field
            for field in fields(factory_module.NativeAccountFactory)
            if field.name == "work"
        )
        self.assertIsNone(field.default)
        self.assertFalse(field.compare)
        self.assertFalse(field.repr)
