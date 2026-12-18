"""Регрессии выбора режима маршрутизации и истории тактов."""

import unittest

from generate_analytics import _factories
from topologies import Matrix16Architecture


class TestRoutingRegressions(unittest.TestCase):
    def test_analytics_factories_preserve_both_routing_modes(self):
        factories = dict(_factories())
        for topology in ("matrix16", "pyramid", "rhombus"):
            for back in (False, True):
                with self.subTest(topology=topology, back=back):
                    arch = factories[topology](3, 1, back)
                    self.assertIs(arch.return_to_origin, back)

    def test_analytics_factory_routes_around_fault_according_to_mode(self):
        factories = dict(_factories())
        cases = (
            ("matrix16", 2, [(0, 1), (1, 2)], (2, 1)),
            ("pyramid", 1, [(0, 0), (1, 0)], (0, 1)),
            ("rhombus", 1, [(0, 0), (1, 0)], (0, 1)),
        )
        for topology, request_count, detour, next_columns in cases:
            for back, next_column in zip((False, True), next_columns):
                with self.subTest(topology=topology, back=back):
                    arch = factories[topology](3, request_count, back)
                    self.assertTrue(arch.toggle_neuron_fault(1, 1))
                    arch.fast_forward_to_end(max_ticks=3)
                    self.assertEqual(arch.all_requests[-1].path, [*detour, (2, next_column)])

    def test_compact_routing_mode_change_after_reset_with_empty_log(self):
        arch = Matrix16Architecture(return_to_origin=False)
        arch.compact = True
        arch.reset()

        self.assertEqual(arch.logs, [])
        arch.set_return_to_origin(True)

        self.assertTrue(arch.return_to_origin)
        self.assertTrue(arch.history[0].return_to_origin)
        self.assertEqual(arch.logs, [])
        self.assertEqual(arch.history[0].new_logs, [])

    def test_routing_mode_change_branches_and_records_only_new_events(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                arch = Matrix16Architecture(total_initial_requests=1, return_to_origin=False)
                arch.compact = compact
                arch.reset()
                arch.step_forward()
                self.assertTrue(arch.toggle_neuron_fault(1, 1))
                prior_events = arch.history[1].new_logs.copy()
                prior_log = arch.logs.copy()
                self.assertEqual(prior_events[-1]["type"], "FAULT")
                arch.step_forward()
                arch.step_backward()

                arch.set_return_to_origin(True)

                self.assertEqual(len(arch.history), 2)
                self.assertTrue(arch.history[1].return_to_origin)
                self.assertEqual(arch.logs[:len(prior_log)], prior_log)
                mode_events = arch.logs[len(prior_log):]
                self.assertEqual([event["type"] for event in mode_events], [] if compact else ["SYS"])
                self.assertEqual(arch.history[1].new_logs, prior_events + mode_events)

                arch.step_backward()
                self.assertFalse(arch.return_to_origin)
                arch.step_forward()
                self.assertTrue(arch.return_to_origin)
                self.assertEqual(arch.history[1].new_logs, prior_events + mode_events)
