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

"""Regression test: identity observables on a multi-qubit sink must not be dropped."""

import numpy as np
from qibo import models, gates

from tests import BaseTimedTestCase


def exact_pauli_expectation(qibo_circuit, paulis):
    psi = qibo_circuit().state(numpy=True)
    I = np.eye(2)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    table = {"I": I, "Z": Z}
    op = np.array([[1]], dtype=complex)
    for p in paulis:
        op = np.kron(op, table[p])
    return float(np.real(psi.conj() @ op @ psi))


class IdentityObservableTest(BaseTimedTestCase):

    def test_obsi_inserted_for_multiqubit_sink(self):
        """The identity marker must attach even when the qubit's last gate is 2-qubit."""
        from Qdislib.utils.graph_qibo import circuit_qibo_to_dag

        c = models.Circuit(3)
        c.add(gates.H(0))
        c.add(gates.CNOT(0, 1))   # qubit 0's last gate is this 2-qubit gate
        c.add(gates.CNOT(1, 2))

        dag = circuit_qibo_to_dag(c, obs_I="IZZ")
        obsi_nodes = [n for n, d in dag.nodes(data=True)
                      if d.get("gate") == "Observable I"]
        self.assertEqual(len(obsi_nodes), 1,
                         "identity marker for qubit 0 was dropped (multi-qubit sink)")
        self.assertEqual(dag.nodes[obsi_nodes[0]]["qubits"], (0,))

    def test_obsi_inserted_for_multiqubit_sink_qiskit(self):
        """Same fix on the Qiskit converter (DAG-level; value path is gated by #1227)."""
        from qiskit import QuantumCircuit
        from Qdislib.utils.graph_qiskit import circuit_qiskit_to_dag

        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)   # qubit 0's last gate is this 2-qubit gate
        qc.cx(1, 2)

        dag = circuit_qiskit_to_dag(qc, obs_I="IZZ")
        obsi = [n for n, d in dag.nodes(data=True) if d.get("gate") == "Observable I"]
        self.assertEqual(len(obsi), 1,
                         "identity marker for qubit 0 was dropped (multi-qubit sink)")
        self.assertEqual(dag.nodes[obsi[0]]["qubits"], (0,))

    def test_identity_observable_reconstruction(self):
        """End-to-end: wire_cutting with an 'I' on a multi-qubit-sink qubit."""
        from Qdislib.core.cutting_algorithms.wire_cutting import wire_cutting

        c = models.Circuit(3)
        c.add(gates.H(0))
        c.add(gates.CNOT(0, 1))
        c.add(gates.CNOT(1, 2))   # GHZ

        analytical = exact_pauli_expectation(c, "IZZ")   # = 1.0
        recon = wire_cutting(c, [("CNOT_2", "CNOT_3")], observables="IZZ", shots=200000)
        self.assertAlmostEqual(recon, analytical, delta=0.04)
