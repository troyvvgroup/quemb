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
    """Return detached simple-dftd3 HF-D3(BJ) energy and gradient references."""

    model = DispersionModel(
        atomic_numbers.detach().cpu().numpy(),
        coordinates.detach().cpu().numpy(),
    )
    parameter = RationalDampingParam(method="hf", atm=False)

    result = model.get_dispersion(parameter, grad=True)

    # Confirm that the reference contains no three-body Axilrod--Teller--Muto
    # contribution, so it is comparable to the two-body implementation under test.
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


def test_torch_external_d3_default_full_cn_energies_and_gradients_match_dftd3():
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

    # Do not pass coordination_mode: this test checks the default.
    external_d3 = TorchExternalD3(
        atomic_numbers=atomic_numbers.tolist(),
        fragments=fragments,
        inverted_fragments=inverted_fragments,
        method="hf",
    )

    assert external_d3.coordination_mode == "full"

    torch_energies, torch_gradients = external_d3.external_energies_and_gradients(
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
        """Full-CN fragment–environment energy from simple-dftd3."""

        # Construct the model from the full geometry, so all pair
        # coefficients use full-system coordination numbers.
        model = DispersionModel(numbers_np, positions)
        pairwise = model.get_pairwise_dispersion(parameter)

        pair_energies = pairwise["additive pairwise energy"]

        np.testing.assert_allclose(
            pairwise["non-additive pairwise energy"],
            0.0,
            atol=1.0e-14,
        )

        # Confirm the matrix convention: summing all entries reproduces
        # the full two-body energy.
        total_energy = model.get_dispersion(parameter, grad=False)["energy"]
        np.testing.assert_allclose(
            pair_energies.sum(),
            total_energy,
            rtol=1.0e-10,
            atol=1.0e-12,
        )

        # Include both matrix blocks. Together, they contain each
        # fragment–environment pair's full energy.
        return float(
            pair_energies[np.ix_(fragment, environment)].sum()
            + pair_energies[np.ix_(environment, fragment)].sum()
        )

    # Central finite-difference step, in bohr.
    step = 1.0e-4

    for index, (fragment, environment) in enumerate(
        zip(fragments, inverted_fragments)
    ):
        reference_energy = reference_external_energy(
            coordinates_np,
            fragment,
            environment,
        )

        reference_gradient = np.zeros((len(fragment), 3))

        for local_index, atom_index in enumerate(fragment):
            for axis in range(3):
                positions_plus = coordinates_np.copy()
                positions_minus = coordinates_np.copy()

                positions_plus[atom_index, axis] += step
                positions_minus[atom_index, axis] -= step

                energy_plus = reference_external_energy(
                    positions_plus,
                    fragment,
                    environment,
                )
                energy_minus = reference_external_energy(
                    positions_minus,
                    fragment,
                    environment,
                )

                reference_gradient[local_index, axis] = (
                    energy_plus - energy_minus
                ) / (2.0 * step)

        assert torch.count_nonzero(torch_gradients[index]).item() > 0, (
            f"External D3 gradient for fragment {index} is identically zero."
        )

        torch.testing.assert_close(
            torch_energies[index].detach(),
            torch.tensor(reference_energy, dtype=coordinates.dtype),
            rtol=1.0e-10,
            atol=1.0e-12,
        )

        torch.testing.assert_close(
            torch_gradients[index].detach(),
            torch.tensor(reference_gradient, dtype=coordinates.dtype),
            rtol=1.0e-10,
            atol=1.0e-12,
        )
