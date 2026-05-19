"""
Unit tests for correlator circuits
"""
import pytest
from qat.core import Observable as Obs
from qat.lang import RX, QRoutine
from qat.fermion.correlators import circuits_for_correlator, evaluate_circuits

from math import cos, sin
from pytest import approx
import numpy as np
from scipy import linalg

def time_evol_qrout(time):
    qr = QRoutine(arity=1)
    qr.apply(RX(0.1 * time), 0)
    return qr

X_mat = np.array([[0, 1], [1, 0]], dtype=float)

@pytest.mark.parametrize("t1, t2", [(2.0, 0.5), (0.5, 2.0)])
def test_1(t1, t2):
    circuit_list, offset = circuits_for_correlator(Obs.z(0, 1), Obs.z(0, 1), t1, t2, time_evol_qrout)

    res, _, _ = evaluate_circuits(circuit_list, 1)
    res += offset
    ref_res = cos(0.1 * (t1 - t2))
    assert res == approx(ref_res)

@pytest.mark.parametrize("t1, t2", [(2.0, 0.5), (0.5, 2.0)])
def test_2(t1, t2):
    circuit_list, offset = circuits_for_correlator(1j * Obs.z(0, 1), Obs.z(0, 1), t1, t2, time_evol_qrout)

    res, _, _ = evaluate_circuits(circuit_list, 1)
    res += offset
    ref_res = 1.j * cos(0.1 * (t1 - t2))
    assert res == approx(ref_res)

@pytest.mark.parametrize("t1, t2", [(2.0, 0.5), (0.5, 2.0)])
@pytest.mark.parametrize("sample_mode", [True, False])
def test_3(t1, t2, sample_mode):
    A = Obs.x(0, 1) + (0.8 + 0.2j) * Obs.y(0, 1) - 0.1 * Obs.z(0, 1) + 0.02
    B = 0.2 * Obs.x(0, 1) - (0.3 + 0.5j) * Obs.y(0, 1) - 0.9 * Obs.z(0, 1) - 0.03j
    circuit_list, offset = circuits_for_correlator(A, B, t1, t2, time_evol_qrout)

    # for (coeff, circ) in circuit_list:
    #     print()
    #     print(coeff)
    #     circ.display()

    res = evaluate_circuits(circuit_list, 1, sample_mode=sample_mode)
    if sample_mode:
        res, _, _ = res
    res += offset
    ref_res = linalg.expm(0.05j * t1 * X_mat) @ A.to_matrix(False) @ \
        linalg.expm(-0.05j * (t1 - t2) * X_mat) @ B.to_matrix(False) @ linalg.expm(-0.05j * t2 * X_mat)
    ref_res = ref_res[0, 0]
    assert res == approx(ref_res)

