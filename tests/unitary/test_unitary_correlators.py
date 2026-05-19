"""
Unit tests for correlator circuits
"""
import pytest
from qat.core import Observable as Obs
from qat.lang import H, RX, QRoutine, qrout
from qat.fermion.correlators import circuits_for_correlator, evaluate_circuits
from qat.fermion.trotterisation import make_trotterisation_routine
from qat.fermion import SpinHamiltonian

from math import cos, sin
from pytest import approx
import numpy as np
from scipy import linalg

def time_evol_qrout(time):
    qr = QRoutine(arity=1)
    qr.apply(RX(0.1 * time), 0)
    return qr

X_mat = np.array([[0, 1], [1, 0]], dtype=float)

@pytest.mark.parametrize("alpha", [1.0, 1.0j, 1.0 + 0.5j])
def test_1qubit_complex(alpha, t1=0.5, t2=2.0):
    circuit_list, offset = circuits_for_correlator(alpha * Obs.z(0, 1), Obs.z(0, 1), t1, t2, time_evol_qrout)

    res, _, _ = evaluate_circuits(circuit_list)
    res += offset
    ref_res = alpha * cos(0.1 * (t1 - t2))
    assert res == approx(ref_res)


@pytest.mark.parametrize("t1, t2", [(2.0, 0.5), (0.5, 2.0)])
@pytest.mark.parametrize("sample_mode", [True, False])
def test_2qubits_exact(t1, t2, sample_mode):
    N = 2
    ham = 0.5 * Obs.z(0, N) * Obs.z(1, N)  # Ising transverse field
    ham = SpinHamiltonian.from_observable(ham)

    def time_evol_qrout(time):
        return make_trotterisation_routine(ham, 1, time)  # Hamiltonian is classical so single step is enough

    @qrout
    def state_prep():
        """Prepare state |++>"""
        H(0)
        H(1)

    A = Obs.x(0, N) + (0.8 + 0.2j) * Obs.y(0, N) - 0.1 * Obs.z(1, N) + 0.02
    B = 0.2 * Obs.x(1, N) - (0.3 + 0.5j) * Obs.y(0, N) - 0.9 * Obs.z(1, N) - 0.03j

    circuit_list, offset = circuits_for_correlator(A, B, t1, t2, time_evol_qrout, state_prep)

    res = evaluate_circuits(circuit_list, sample_mode=sample_mode)
    if sample_mode:
        res, _, _ = res
    res += offset

    ham_mat = ham.to_matrix(False)
    rho_0 = np.ones((4, 4)) / 4.  # = |++><++|
    ref_res = np.trace(
        linalg.expm(1j * t1 * ham_mat) @ A.to_matrix(False) @ \
        linalg.expm(-1j * (t1 - t2) * ham_mat) @ B.to_matrix(False) @ \
        linalg.expm(-1j * t2 * ham_mat) @ rho_0
        )
    assert res == approx(ref_res)

def test_2qubits_trotter(t1=2.0, t2=0.5, sample_mode=False):
    N = 2
    delta_t = 0.01
    ham = Obs.x(0, N) + Obs.x(1, N) + 0.5 * Obs.z(0, N) * Obs.z(1, N)  # Ising transverse field
    ham = SpinHamiltonian.from_observable(ham)

    def time_evol_qrout(time):
        nsteps = round(time / delta_t)
        nsteps = max(1, nsteps)
        return make_trotterisation_routine(ham, nsteps, time)

    @qrout
    def state_prep():
        """Prepare state |++>"""
        H(0)
        H(1)

    A = Obs.x(0, N) + (0.8 + 0.2j) * Obs.y(0, N) - 0.1 * Obs.z(1, N) + 0.02
    B = 0.2 * Obs.x(1, N) - (0.3 + 0.5j) * Obs.y(0, N) - 0.9 * Obs.z(1, N) - 0.03j

    circuit_list, offset = circuits_for_correlator(A, B, t1, t2, time_evol_qrout, state_prep)

    res = evaluate_circuits(circuit_list, sample_mode=sample_mode)
    if sample_mode:
        res, _, _ = res
    res += offset

    ham_mat = ham.to_matrix(False)
    rho_0 = np.ones((4, 4)) / 4.  # = |++><++|
    ref_res = np.trace(
        linalg.expm(1j * t1 * ham_mat) @ A.to_matrix(False) @ \
        linalg.expm(-1j * (t1 - t2) * ham_mat) @ B.to_matrix(False) @ \
        linalg.expm(-1j * t2 * ham_mat) @ rho_0
        )
    assert res == approx(ref_res, abs=1e-2)
