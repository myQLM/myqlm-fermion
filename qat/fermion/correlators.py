"""
Tools to build circuits computing correlation functions based on the Hadamard test
"""

from qat.core import Observable as Obs, Term, Circuit
from qat.lang import Program, X, Y, Z, H, S, RX, QRoutine
from qat.qpus import get_default_qpu
from itertools import product
from typing import List, Tuple, Optional
from math import sqrt

pauli_gate = {'X': X, 'Y': Y, 'Z': Z}

def _circuit_for_simple_correlator(n_qubits: int,
                                   u1: Term,
                                   u2: Term,
                                   t1: float,
                                   t2: float,
                                   time_evol_qroutine,
                                   state_prep: Optional[QRoutine] = None,
                                   real_part_only: bool = False,) -> List[Tuple[complex, Circuit]]:
    """
    Same as `circuits_for_correlator` but specialized to Pauli chains.

    Prepare circuits for computing Tr[U2 E_{t2}[ U1 E_{t1}[rho_0]]]
    with E_t the evolution superop given by `time_evol_qroutine`,
    with rho_0 the state produced by `state_prep`,
    assuming t1, t2, >= 0.
    """
    assert t1 >= 0
    assert t2 >= 0

    coeff = complex(u1.coeff * u2.coeff)

    if len(u1.qbits) == 0 and len(u2.qbits) == 0:
        if real_part_only:
            return [], complex(coeff.real)
        else:
            return [], coeff

    circuit_list = []

    for real_part in [True, False]:
        coeff_out = coeff if real_part else -1j * coeff
        if real_part_only:
            coeff_out = complex(coeff_out.real)

        if coeff_out == 0.0:
            continue

        prog = Program()
        qubits = prog.qalloc(n_qubits + 1)
        anc = qubits[0]

        if state_prep is not None:
            prog.apply(state_prep, qubits[1:])

        prog.apply(H, anc)
        if t1 > 0.:
            prog.apply(time_evol_qroutine(t1), qubits[1:])
        for idx, pauli in zip(u1.qbits, u1.op):
            prog.apply(pauli_gate[pauli].ctrl(), anc, qubits[idx + 1])

        if len(u2.qbits) > 0:
            if t2 > 0.:
                prog.apply(time_evol_qroutine(t2), qubits[1:])
            prog.apply(X, anc)
            for idx, pauli in zip(u2.qbits, u2.op):
                prog.apply(pauli_gate[pauli].ctrl(), anc, qubits[idx + 1])
            prog.apply(X, anc)

        if not real_part:
            prog.apply(S, anc)

        prog.apply(H, anc)

        circuit_list.append((coeff_out, prog.to_circ()))

    return circuit_list, 0.0j


def circuits_for_correlator(op_a: Obs,
                            op_b: Obs,
                            t_a: float,
                            t_b: float,
                            time_evol_qroutine,
                            state_prep: Optional[QRoutine] = None,
                            real_part_only: bool = False,
                           ) -> Tuple[List[Tuple[complex, Circuit]], complex]:
    r"""
    Produce a list of circuits with complex coefficients that can be used to compute a correlation function

    .. math::
        \langle\psi_0 | A(t_a) B(t_b) |\psi_0\rangle

    If `time_evol_qroutine` yields a quantum channel :math:`E`, this corresponds to computing

    .. math::
        \mathrm{Tr}[A E_{t_a - t_b}[B E_{t_b}[\psi_0]]]

    for :math:`t_a \ge t_b`, and

    .. math::
        \mathrm{Tr}[B^\dagger E_{t_b - t_a}[A^\dagger E_{t_a}[\psi_0]]]^*

    for :math:`t_a \le t_b`. :math:`\psi_0` is the initial state density matrix.

    The correlation functions are obtained through a Hadamard test, whose ancilla is the first qubit.
    The result is therefore the expectation of Z on the first qubit for each circuit, multiplied
    by the complex coefficient and summed over circuits. Finally, an offset must be added.

    Args:
        op_a (Observable): operator :math:`A`
        op_b (Observable): operator :math:`B`
        t_a (float): time :math:`t_a`
        t_b (float): time :math:`t_b`
        time_evol_qroutine (Callable float -> QRoutine): Factory for time evolution Qroutine. The float parameter represents time.
        state_prep (QRoutine, optional): circuit to prepare :math:`|\psi_0\rangle`
        real_part_only (bool, optional): True to compute only the real part of the correlation function, using half the number of circuits. Default to False.

    Returns:
        list<pair<complex, Circuit>>: a list of circuits with associated complex coefficient.
        complex: offset
    """
    if op_a.nbqbits != op_b.nbqbits:
        raise ValueError("Operators A and B must act on the same number of qubits.")
    n_qubits = op_a.nbqbits

    if (t_a < 0) or (t_b < 0):
        raise ValueError("Times t_a and t_b should be positive.")

    if t_b > t_a:
        #  <phi|AB|phi> = <phi|B^dag A^dag |phi>^*
        circuit_list, offset = circuits_for_correlator(op_b.dag(), op_a.dag(), t_b, t_a, time_evol_qroutine, state_prep, real_part_only)
        for i in range(len(circuit_list)):  # conjugate the coefficients
            circuit_list[i] = (circuit_list[i][0].conjugate(), circuit_list[i][1])
        return circuit_list, offset.conjugate()

    circuit_list = []
    offset = 0.0j

    op_a_terms = list(op_a.terms)
    op_b_terms = list(op_b.terms)
    if op_a.constant_coeff:
        op_a_terms.append(Term(op_a.constant_coeff, "", []))
    if op_b.constant_coeff:
        op_b_terms.append(Term(op_b.constant_coeff, "", []))

    for term_a, term_b in product(op_a_terms, op_b_terms):

        _circ_list, _offset = _circuit_for_simple_correlator(n_qubits,
                                                           term_b,
                                                           term_a,
                                                           t_b,
                                                           t_a - t_b,
                                                           time_evol_qroutine,
                                                           state_prep,
                                                           real_part_only)

        circuit_list.extend(_circ_list)
        offset += _offset

    return circuit_list, offset

def evaluate_circuits(circuit_list, qpu=None, sample_mode=True, nbshots=0):
    """
    Evaluate circuits constructed by `circuits_for_correlator` and return the value of
    the correlator (without offset).

    Args:
        circuit_list (list<pair<complex, Circuit>>): a list of circuits with associated complex coefficient.
        qpu (QPU, optional): a QPU for circuit evaluation
        sample_mode (bool, optional): whether to use sample or observable mode
        nbshots (int, optional): number of shots to use in sample mode. Ignored in observable mode.

    Returns:
        complex: the result
        float: if in sample mode, the standard deviation on the real part of the result
        float: if in sample mode, the standard deviation on the imaginary part of the result
    """
    if qpu is None:
        qpu = get_default_qpu()

    if sample_mode:
        out = 0.0
        err_re = 0.0
        err_im = 0.0

        for coeff, circ in circuit_list:
            res = qpu.submit(circ.to_job('SAMPLE', qubits=[0], nbshots=nbshots))
            p = res[0].probability
            print(p)
            obs = 2 * p - 1
            shot_noise = 2 * sqrt(p * (1 - p))

            out += coeff * obs
            err_re += (coeff.real * shot_noise)**2
            err_im += (coeff.imag * shot_noise)**2

        return out, sqrt(err_re), sqrt(err_im)

    else: # obs mode
        out = 0.0

        for coeff, circ in circuit_list:
            res = qpu.submit(circ.to_job('OBS', observable=Obs.z(0, circ.nbqbits)))
            out += coeff * res.value

        return out
