import numpy as np
import torch
from dftd3.interface import DispersionModel, RationalDampingParam

from quemb.molbe.torch_d3 import (
    TorchD3,
    TorchExternalD3,
)


def reference_energy_and_gradient(
    atomic_numbers: torch.Tensor,
    coordinates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return simple-dftd3 HF-D3(BJ) energy and gradient references."""

    model = DispersionModel(
        atomic_numbers.detach().cpu().numpy(),
        coordinates.detach().cpu().numpy(),
    )
    parameter = RationalDampingParam(method="hf", atm=False)

    result = model.get_dispersion(parameter, grad=True)

    # Confirm that the reference contains no three-body
    # Axilrod--Teller--Muto contribution.
    pairwise = model.get_pairwise_dispersion(parameter)

    np.testing.assert_allclose(
        pairwise["non-additive pairwise energy"],
        0.0,
        atol=1.0e-14,
    )

    return (
        torch.tensor(
            result["energy"],
            dtype=coordinates.dtype,
            device=coordinates.device,
        ),
        torch.tensor(
            result["gradient"],
            dtype=coordinates.dtype,
            device=coordinates.device,
        ),
    )


def test_torch_d3_default_bj_energy_and_gradient_match_expectations():
    atomic_numbers = torch.tensor(
        [6, 1, 1, 1, 1, 6, 1, 1, 1, 1],
        dtype=torch.int64,
    )

    d3 = TorchD3(
        atomic_numbers=atomic_numbers.tolist(),
        method="hf",
    )

    # Two methane molecules, C--C separation = 7 bohr (~3.7 Å).
    # C--H distance is ~2.05 bohr.
    coordinates = torch.tensor(
        [
            # CH4 molecule 1
            [0.000000, 0.000000, 0.000000],
            [1.186000, 1.186000, 1.186000],
            [1.186000, -1.186000, -1.186000],
            [-1.186000, 1.186000, -1.186000],
            [-1.186000, -1.186000, 1.186000],
            # CH4 molecule 2, translated by 7 bohr along z
            [0.000000, 0.000000, 7.000000],
            [1.186000, 1.186000, 8.186000],
            [1.186000, -1.186000, 5.814000],
            [-1.186000, 1.186000, 5.814000],
            [-1.186000, -1.186000, 8.186000],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    torch_energy = d3.energy(coordinates)

    reference_energy, reference_gradient = reference_energy_and_gradient(
        atomic_numbers,
        coordinates,
    )

    torch.testing.assert_close(
        torch_energy,
        reference_energy,
        rtol=1.0e-10,
        atol=1.0e-12,
    )

    torch_energy.backward()

    assert coordinates.grad is not None
    assert torch.count_nonzero(coordinates.grad).item() > 0

    torch.testing.assert_close(
        coordinates.grad,
        reference_gradient,
        rtol=1.0e-9,
        atol=1.0e-11,
    )


def test_torch_external_d3_full_cn_energies_and_frozen_cn_gradients(
    monkeypatch,
):
    atomic_numbers = torch.tensor(
        [6, 1, 1, 1, 1, 6, 1, 1, 1, 1],
        dtype=torch.int64,
    )

    coordinates = torch.tensor(
        [
            # Methane 1
            [0.000000, 0.000000, 0.000000],
            [1.186000, 1.186000, 1.186000],
            [1.186000, -1.186000, -1.186000],
            [-1.186000, 1.186000, -1.186000],
            [-1.186000, -1.186000, 1.186000],
            # Methane 2
            [0.000000, 0.000000, 7.000000],
            [1.186000, 1.186000, 8.186000],
            [1.186000, -1.186000, 5.814000],
            [-1.186000, 1.186000, 5.814000],
            [-1.186000, -1.186000, 8.186000],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    fragments = [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
    ]

    inverted_fragments = [
        [5, 6, 7, 8, 9],
        [0, 1, 2, 3, 4],
    ]

    # Do not pass coordination_mode: this checks the default.
    external_d3 = TorchExternalD3(
        atomic_numbers=atomic_numbers.tolist(),
        fragments=fragments,
        inverted_fragments=inverted_fragments,
        method="hf",
    )

    assert external_d3.coordination_mode == "full"

    # Confirm that the implementation holds the full-system coordination
    # numbers fixed when differentiating.
    frozen_cn = external_d3._full_coordination_numbers(coordinates)

    assert frozen_cn is not None
    assert not frozen_cn.requires_grad

    # Calculate the external energies and frozen-CN gradients normally.
    torch_energies, torch_gradients = external_d3.external_energies_and_gradients(
        coordinates
    )

    # Independently calculate g_full - g_fragment using the same
    # frozen-CN convention.
    full_minus_fragment_gradients = external_d3.full_minus_fragment_gradients(
        coordinates
    )

    numbers_np = atomic_numbers.detach().cpu().numpy()
    coordinates_np = coordinates.detach().cpu().numpy().copy()

    parameter = RationalDampingParam(method="hf", atm=False)

    def reference_external_energy(
        positions: np.ndarray,
        fragment: list[int],
        environment: list[int],
    ) -> float:
        """Return the full-CN fragment–environment energy from simple-dftd3."""

        # The full geometry determines the coordination numbers and
        # pair coefficients.
        model = DispersionModel(numbers_np, positions)
        pairwise = model.get_pairwise_dispersion(parameter)

        pair_energies = pairwise["additive pairwise energy"]

        np.testing.assert_allclose(
            pairwise["non-additive pairwise energy"],
            0.0,
            atol=1.0e-14,
        )

        # Confirm that summing the pair-energy matrix reproduces the
        # full two-body energy.
        total_energy = model.get_dispersion(
            parameter,
            grad=False,
        )["energy"]

        np.testing.assert_allclose(
            pair_energies.sum(),
            total_energy,
            rtol=1.0e-10,
            atol=1.0e-12,
        )

        # Include both matrix blocks to obtain the complete energy of
        # the fragment–environment pairs.
        return float(
            pair_energies[np.ix_(fragment, environment)].sum()
            + pair_energies[np.ix_(environment, fragment)].sum()
        )

    # Check external energies against simple-dftd3 at the original geometry.
    for index, (fragment, environment) in enumerate(zip(fragments, inverted_fragments)):
        reference_energy = reference_external_energy(
            coordinates_np,
            fragment,
            environment,
        )

        torch.testing.assert_close(
            torch_energies[index].detach(),
            torch.tensor(
                reference_energy,
                dtype=coordinates.dtype,
                device=coordinates.device,
            ),
            rtol=1.0e-10,
            atol=1.0e-12,
        )

        assert torch.count_nonzero(torch_gradients[index]).item() > 0, (
            f"External D3 gradient for fragment {index} is identically zero."
        )

        # With full-system CNs held fixed, the complement energy has
        # zero derivative with respect to fragment coordinates.
        torch.testing.assert_close(
            torch_gradients[index].detach(),
            full_minus_fragment_gradients[index].detach(),
            rtol=1.0e-9,
            atol=1.0e-11,
        )

    # For the finite-difference check, use the CNs from the original
    # geometry for BOTH displaced geometries. Detaching the CNs during
    # autograd alone is not enough: calling energies() at a displaced
    # geometry would otherwise recompute them.
    monkeypatch.setattr(
        external_d3,
        "_full_coordination_numbers",
        lambda _coordinates: frozen_cn,
    )

    step = 1.0e-4  # bohr

    for fragment_index, fragment in enumerate(fragments):
        reference_gradient = torch.zeros(
            (len(fragment), 3),
            dtype=coordinates.dtype,
            device=coordinates.device,
        )

        for local_index, atom_index in enumerate(fragment):
            for axis in range(3):
                coordinates_plus = coordinates.detach().clone()
                coordinates_minus = coordinates.detach().clone()

                coordinates_plus[atom_index, axis] += step
                coordinates_minus[atom_index, axis] -= step

                with torch.no_grad():
                    energies_plus = external_d3.energies(coordinates_plus)
                    energies_minus = external_d3.energies(coordinates_minus)

                reference_gradient[local_index, axis] = (
                    energies_plus[fragment_index] - energies_minus[fragment_index]
                ) / (2.0 * step)

        torch.testing.assert_close(
            torch_gradients[fragment_index].detach(),
            reference_gradient,
            rtol=1.0e-6,
            atol=1.0e-10,
        )
