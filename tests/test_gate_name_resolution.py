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

"""Regression test: dag_to_circuit_qibo must resolve gate names robustly."""

import numpy as np
from qibo import models, gates
from qiskit import QuantumCircuit

from tests import BaseTimedTestCase


def _fidelity(a, b):
    return abs(np.vdot(a().state(numpy=True), b().state(numpy=True)))


class GateNameResolutionTest(BaseTimedTestCase):

    def test_qibo_mixed_case_gate_roundtrip(self):
        """A mixed-case qibo gate name (iSWAP) must round-trip, not be upper-cased."""
        from Qdislib.utils.graph_qibo import circuit_qibo_to_dag, dag_to_circuit_qibo

        c = models.Circuit(2)
        c.add(gates.H(0))
        c.add(gates.iSWAP(0, 1))
        rebuilt = dag_to_circuit_qibo(circuit_qibo_to_dag(c), 2)[0]
        self.assertAlmostEqual(_fidelity(c, rebuilt), 1.0, delta=1e-6)

    def test_qiskit_cx_reconstructs_as_qibo_cnot(self):
        """A Qiskit `cx` must reconstruct through qibo (cx -> CNOT), not crash."""
        from Qdislib.utils.graph_qiskit import circuit_qiskit_to_dag
        from Qdislib.utils.graph_qibo import dag_to_circuit_qibo

        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)   # Bell
        rebuilt = dag_to_circuit_qibo(circuit_qiskit_to_dag(qc), 2)[0]

        expected = models.Circuit(2)
        expected.add(gates.H(0))
        expected.add(gates.CNOT(0, 1))
        self.assertAlmostEqual(_fidelity(expected, rebuilt), 1.0, delta=1e-6)

    def test_standard_gates_still_resolve(self):
        """Ordinary gates (H, CZ, RY) must keep working after the change."""
        from Qdislib.utils.graph_qibo import circuit_qibo_to_dag, dag_to_circuit_qibo

        c = models.Circuit(2)
        c.add(gates.H(0))
        c.add(gates.CZ(0, 1))
        c.add(gates.RY(0, 0.7))
        rebuilt = dag_to_circuit_qibo(circuit_qibo_to_dag(c), 2)[0]
        self.assertAlmostEqual(_fidelity(c, rebuilt), 1.0, delta=1e-6)
