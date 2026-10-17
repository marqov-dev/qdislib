#!/usr/bin/env python3
#
#  Copyright 2002-2025 Barcelona Supercomputing Center (www.bsc.es)
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#

# -*- coding: utf-8 -*-

"""Regression tests for smaller robustness fixes (over-normalization, zero-budget)."""

import numpy as np
from qibo import models, gates

from tests import BaseTimedTestCase


def exact_z_expectation(qibo_circuit, obs):
    psi = qibo_circuit().state(numpy=True)
    n = qibo_circuit.nqubits
    probs = np.abs(psi) ** 2
    val = 0.0
    for i in range(2 ** n):
        sign = 1
        for q, o in enumerate(obs):
            if o == "Z":
                sign *= (-1) ** ((i >> (n - 1 - q)) & 1)
        val += sign * probs[i]
    return float(val)


class MinorRobustnessTest(BaseTimedTestCase):

    def _two_component_circuit(self):
        c = models.Circuit(4)
        c.add(gates.H(0))
        c.add(gates.H(1))
        c.add(gates.CZ(0, 1))
        c.add(gates.H(1))
        c.add(gates.CZ(1, 2))
        c.add(gates.RY(1, np.pi / 5))
        c.add(gates.RY(3, 0.4))   # component B: isolated qubit 3
        return c

    def test_multicomponent_normalizes_by_matched_cuts(self):
        """A cut matching no component must not over-normalize the result."""
        from Qdislib.core.cutting_algorithms.wire_cutting import wire_cutting

        c = self._two_component_circuit()
        analytical = exact_z_expectation(c, "ZZZZ")
        # A valid single cut plus a stray cut that matches no component.
        recon = wire_cutting(
            c, [("CZ_3", "H_4"), ("RY_7", "ghost_node")], shots=200000
        )
        # Before the fix this was halved (normalized by len(cut)=2 instead of 1).
        self.assertAlmostEqual(recon, analytical, delta=0.04)

    def test_multicomponent_valid_cut_unchanged(self):
        """The valid-cut case must still reconstruct correctly (no regression)."""
        from Qdislib.core.cutting_algorithms.wire_cutting import wire_cutting

        c = self._two_component_circuit()
        analytical = exact_z_expectation(c, "ZZZZ")
        recon = wire_cutting(c, [("CZ_3", "H_4")], shots=200000)
        self.assertAlmostEqual(recon, analytical, delta=0.04)

    def test_find_cut_zero_budget_is_honored(self):
        """max_cuts=0 must be honored (0 allowed), not treated as 'unlimited'."""
        from Qdislib.core.find_cut.find_cut import find_cut

        c = models.Circuit(3)
        c.add(gates.H(0))
        c.add(gates.H(1))
        c.add(gates.CZ(0, 1))
        c.add(gates.RY(1, 0.5))
        c.add(gates.CZ(1, 2))
        c.add(gates.RY(2, 0.3))
        cut = find_cut(c, 2, max_cuts=0, gate_cut=False)
        self.assertEqual(cut, [], f"max_cuts=0 should yield no cut, got {cut}")
