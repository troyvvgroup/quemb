import re
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Protocol, TypeAlias

import numpy as np
import tomli
import torch
import torch.nn.functional as F

ANGSTROM_TO_BOHR = 1.8897261254578281

_INTEGER_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
}

max_atomic_number = int(118)


def _validate_atomic_numbers(
    atomic_numbers: torch.Tensor,
) -> None:
    if atomic_numbers.ndim != 1:
        raise ValueError("atomic_numbers must have shape (n_atoms,).")

    if atomic_numbers.numel() == 0:
        raise ValueError("atomic_numbers must not be empty.")

    if atomic_numbers.dtype not in _INTEGER_DTYPES:
        raise TypeError("atomic_numbers must have an integer dtype.")

    if torch.any(atomic_numbers < 1) or torch.any(atomic_numbers > max_atomic_number):
        raise ValueError(f"atomic_numbers must lie between 1 and {max_atomic_number}.")


@dataclass(frozen=True)
class D3ReferenceData:
    coordination_numbers: dict[int, torch.Tensor]
    c6_coefficients: dict[tuple[int, int], torch.Tensor]
    covalent_radii: torch.Tensor
    r4r2_factors: torch.Tensor

    @staticmethod
    def reference_weights(
        coordination_numbers: torch.Tensor,
        reference_coordination_numbers: torch.Tensor,
    ) -> torch.Tensor:
        """Return normalized weights for D3 reference coordination states."""
        differences = (
            coordination_numbers[:, None] - reference_coordination_numbers[None, :]
        )
        unnormalized_weights = torch.exp(-4.0 * differences**2)
        return unnormalized_weights / unnormalized_weights.sum(
            dim=1,
            keepdim=True,
        )

    def _lookup(
        self,
        table: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        _validate_atomic_numbers(
            atomic_numbers,
        )
        return table.to(dtype=dtype, device=device)[atomic_numbers.to(device=device)]

    @classmethod
    @cache
    def from_files(cls) -> "D3ReferenceData":
        """Read reference coordination numbers and C6 data from reference.f90."""
        source = files("quemb.molbe").joinpath("data", "reference.f90").read_text()

        def without_comments(text: str) -> str:
            return re.sub(r"!.*", "", text)

        def fortran_float_values(text: str) -> list[float]:
            return [
                float(value)
                for value in re.findall(
                    r"([+-]?(?:\d+\.\d*|\.\d+)(?:[Ee][+-]?\d+)?)_wp",
                    text,
                )
            ]

        reference_count_match = re.search(
            r"number_of_references\(max_elem\)\s*=\s*\[\s*&(?P<data>.*?)\]",
            source,
            flags=re.DOTALL,
        )
        if reference_count_match is None:
            raise RuntimeError("Could not find number_of_references in reference.f90.")

        number_of_references = [
            int(value)
            for value in re.findall(
                r"\d+",
                without_comments(reference_count_match.group("data")),
            )
        ]

        max_elem = len(number_of_references)
        max_ref = 7

        reference_cn_match = re.search(
            r"reference_cn\(max_ref,\s*max_elem\)\s*=\s*reshape\(\[\s*&"
            r"(?P<data>.*?)\[\s*max_ref,\s*max_elem\s*\]\s*\)",
            source,
            flags=re.DOTALL,
        )
        if reference_cn_match is None:
            raise RuntimeError("Could not find reference_cn in reference.f90.")

        reference_cn_values = fortran_float_values(
            without_comments(reference_cn_match.group("data"))
        )
        if len(reference_cn_values) != max_ref * max_elem:
            raise RuntimeError(
                "reference_cn has an unexpected number of entries: "
                f"{len(reference_cn_values)}."
            )

        # reference_cn is reshaped in Fortran column-major order.
        reference_cn_table = np.asarray(reference_cn_values).reshape(
            (max_ref, max_elem),
            order="F",
        )

        c6_chunks = re.finditer(
            r"c6ab_view\((?P<start>\d+):(?P<stop>\d+)\)\s*=\s*\[\s*&"
            r"(?P<data>.*?)\]",
            source,
            flags=re.DOTALL,
        )

        c6_values: list[float] = []
        expected_start = 1

        for chunk in c6_chunks:
            start = int(chunk.group("start"))
            stop = int(chunk.group("stop"))

            if start != expected_start:
                raise RuntimeError(
                    f"Expected C6 data to start at {expected_start}, but found {start}."
                )

            values = fortran_float_values(without_comments(chunk.group("data")))
            if len(values) != stop - start + 1:
                raise RuntimeError(
                    f"C6 block {start}:{stop} contains {len(values)} values."
                )

            c6_values.extend(values)
            expected_start = stop + 1

        n_pairs = max_elem * (max_elem + 1) // 2
        expected_c6_count = max_ref * max_ref * n_pairs

        if len(c6_values) != expected_c6_count:
            raise RuntimeError(
                f"Expected {expected_c6_count} C6 values, but found {len(c6_values)}."
            )

        # This reproduces the Fortran c6ab(max_ref, max_ref, n_pairs) layout.
        c6_table = np.asarray(c6_values).reshape(
            (max_ref, max_ref, n_pairs),
            order="F",
        )

        reference_coordination_numbers: dict[int, torch.Tensor] = {}
        c6_reference: dict[tuple[int, int], torch.Tensor] = {}

        for atomic_number, n_ref in enumerate(number_of_references, start=1):
            reference_coordination_numbers[atomic_number] = torch.tensor(
                reference_cn_table[:n_ref, atomic_number - 1],
                dtype=torch.float64,
            )

        pair_index = 0
        for atomic_number_j in range(1, max_elem + 1):
            n_ref_j = number_of_references[atomic_number_j - 1]

            for atomic_number_i in range(1, atomic_number_j + 1):
                n_ref_i = number_of_references[atomic_number_i - 1]

                # simple-dftd3 stores the upper-triangular pair block with its
                # reference-state axes reversed; transpose it into (i, j) order.
                c6_reference[(atomic_number_i, atomic_number_j)] = torch.tensor(
                    c6_table[:n_ref_j, :n_ref_i, pair_index].T,
                    dtype=torch.float64,
                )
                pair_index += 1

        covalent_radii = cls._read_covalent_radii()
        r4r2_factors = cls._read_r4r2_factors()

        return cls(
            coordination_numbers=reference_coordination_numbers,
            c6_coefficients=c6_reference,
            covalent_radii=covalent_radii,
            r4r2_factors=r4r2_factors,
        )

    @staticmethod
    def _read_covalent_radii() -> torch.Tensor:
        """Read D3 covalent radii from covrad.f90, in bohr."""
        source = files("quemb.molbe").joinpath("data", "covrad.f90").read_text()

        match = re.search(
            r"covalent_rad_2009\(max_elem\)\s*=\s*aatoau\s*\*\s*\[(.*?)\]",
            source,
            flags=re.DOTALL,
        )
        if match is None:
            raise RuntimeError("Could not find covalent_rad_2009 in covrad.f90.")

        radii_block = re.sub(r"!.*", "", match.group(1))
        radii_angstrom = [
            float(value) for value in re.findall(r"(\d+\.\d+)_wp", radii_block)
        ]

        if len(radii_angstrom) != 118:
            raise RuntimeError(
                "Expected 118 covalent radii in covrad.f90, "
                f"but found {len(radii_angstrom)}."
            )

        return (
            torch.tensor([0.0, *radii_angstrom], dtype=torch.float64)
            * (4.0 / 3.0)
            * ANGSTROM_TO_BOHR
        )

    @staticmethod
    def _read_r4r2_factors() -> torch.Tensor:
        """Read simple-dftd3 C8 factors from r4r2.f90."""
        source = files("quemb.molbe").joinpath("data", "r4r2.f90").read_text()

        match = re.search(
            r"r4_over_r2\(max_elem\)\s*=\s*\[\s*&(?P<data>.*?)\]",
            source,
            flags=re.DOTALL,
        )
        if match is None:
            raise RuntimeError("Could not find r4_over_r2 in r4r2.f90.")

        data_block = re.sub(r"!.*", "", match.group("data"))
        raw_r4r2 = [
            float(value)
            for value in re.findall(
                r"([+-]?(?:\d+\.\d*|\.\d+)(?:[Ee][+-]?\d+)?)_wp",
                data_block,
            )
        ]

        if len(raw_r4r2) != 118:
            raise RuntimeError(
                "Expected 118 r4_over_r2 values in r4r2.f90, "
                f"but found {len(raw_r4r2)}."
            )

        atomic_numbers = torch.arange(1, 119, dtype=torch.float64)
        factors = torch.sqrt(
            0.5
            * torch.tensor(raw_r4r2, dtype=torch.float64)
            * torch.sqrt(atomic_numbers)
        )

        return torch.cat((torch.zeros(1, dtype=torch.float64), factors))


@dataclass(frozen=True)
class D3TTParameters:
    """Parameters for covalent-radius-scaled Tang--Toennies D3."""

    s6: float
    s8: float
    b: float  # Dimensionless: x = b * R_AB / R0_AB.

    def __post_init__(self) -> None:
        if self.b <= 0.0:
            raise ValueError("Tang--Toennies parameter b must be positive.")


@dataclass(frozen=True)
class D3JohnsonSineParameters:
    """Parameters for covalent-radius-scaled Johnson sine damping.

    ``d`` locates the beginning of the two-unit-wide damping interval in
    ``x = R_AB / (r_cov,A + r_cov,B)``.
    """

    s6: float
    s8: float
    d: float

    def __post_init__(self) -> None:
        if self.d <= 0.0:
            raise ValueError("Johnson sine parameter d must be positive.")


@dataclass(frozen=True)
class D3BJParameters:
    s6: float
    s8: float
    a1: float
    a2: float

    @classmethod
    @cache
    def from_method(cls, method: str) -> "D3BJParameters":
        source = files("quemb.molbe").joinpath("data", "parameters.toml").read_text()
        data = tomli.loads(source)

        try:
            defaults = data["default"]["parameter"]["d3"]["bj"]
            method_parameters = data["parameter"][method.lower()]["d3"]["bj"]
        except KeyError as exc:
            raise ValueError(
                f"No D3(BJ) parameters are available for method {method!r}."
            ) from exc

        values = {**defaults, **method_parameters}
        return cls(
            s6=float(values["s6"]),
            s8=float(values["s8"]),
            a1=float(values["a1"]),
            a2=float(values["a2"]),
        )


@dataclass(frozen=True)
class D3BJSineParameters:
    s6: float
    s8: float
    a1: float
    a2: float
    d: float

    def __post_init__(self) -> None:
        if self.a1 < 0.0:
            raise ValueError("a1 must be non-negative.")
        if self.a2 < 0.0:
            raise ValueError("a2 must be non-negative.")
        if self.d <= 0.0:
            raise ValueError("d must be positive.")


D3Parameters: TypeAlias = (
    D3BJParameters | D3TTParameters | D3JohnsonSineParameters | D3BJSineParameters
)


class DampingModel(Protocol):
    """Interface implemented by one D3 damping prescription."""

    name: str

    def default_parameters(self, method: str) -> D3Parameters:
        """Return default parameters for this damping model."""
        ...

    def pair_energies(
        self,
        distances: torch.Tensor,
        reference_distances: torch.Tensor,
        c6: torch.Tensor,
        c8: torch.Tensor,
        parameters: D3Parameters,
    ) -> torch.Tensor:
        """Return one damped D3 pair energy per atom pair."""
        ...


class BeckeJohnsonDamping:
    """D3(BJ) damping."""

    name = "bj"

    def default_parameters(self, method: str) -> D3BJParameters:
        return D3BJParameters.from_method(method)

    def pair_energies(
        self,
        distances: torch.Tensor,
        _reference_distances: torch.Tensor,
        c6: torch.Tensor,
        c8: torch.Tensor,
        parameters: D3Parameters,
    ) -> torch.Tensor:
        if not isinstance(parameters, D3BJParameters):
            raise TypeError(
                "BeckeJohnsonDamping requires D3BJParameters, "
                f"not {type(parameters).__name__}."
            )

        damping_radius = parameters.a1 * torch.sqrt(c8 / c6) + parameters.a2

        c6_term = parameters.s6 * c6 / (distances**6 + damping_radius**6)
        c8_term = parameters.s8 * c8 / (distances**8 + damping_radius**8)

        return -(c6_term + c8_term)


class TangToenniesDamping:
    """Tang--Toennies-damped D3."""

    name = "tt"

    def default_parameters(self, _method: str) -> D3Parameters:
        raise ValueError(
            "TangToenniesDamping has no method-specific defaults yet. "
            "Supply D3TTParameters explicitly."
        )

    @staticmethod
    def _factor(x: torch.Tensor, order: int) -> torch.Tensor:
        """Return f_n(x) = 1 - exp(-x) sum_{k=0}^n x^k / k!."""
        term = torch.ones_like(x)
        series = term.clone()

        for k in range(1, order + 1):
            term = term * x / k
            series = series + term

        return 1.0 - torch.exp(-x) * series

    def pair_energies(
        self,
        distances: torch.Tensor,
        reference_distances: torch.Tensor,
        c6: torch.Tensor,
        c8: torch.Tensor,
        parameters: D3Parameters,
    ) -> torch.Tensor:
        """Return one damped D3 pair energy per atom pair."""
        ...

        if not isinstance(parameters, D3TTParameters):
            raise TypeError(
                "TangToenniesDamping requires D3TTParameters, "
                f"not {type(parameters).__name__}."
            )

        if torch.any(reference_distances <= 0.0):
            raise ValueError("TT reference distances must be positive.")

        x = parameters.b * distances / reference_distances
        f6 = self._factor(x, order=6)
        f8 = self._factor(x, order=8)

        c6_term = parameters.s6 * c6 * f6 / distances**6
        c8_term = parameters.s8 * c8 * f8 / distances**8

        return -(c6_term + c8_term)


class JohnsonSineDamping:
    """Covalent-radius-scaled Johnson sine damping.

    For ``x = R_AB / R0_AB``, use the piecewise switching function
    ``f(x) = 0`` for ``x <= d``,
    ``f(x) = [1 + sin(pi * (x - d - 1) / 2)] / 2`` for
    ``d < x < d + 2``, and ``f(x) = 1`` otherwise.
    """

    name = "sine"

    def default_parameters(self, _method: str) -> D3Parameters:
        raise ValueError(
            "JohnsonSineDamping has no method-specific defaults yet. "
            "Supply D3JohnsonSineParameters explicitly."
        )

    @staticmethod
    def _factor(x: torch.Tensor, d: float) -> torch.Tensor:
        """Return the piecewise Johnson sine damping factor."""
        transition = 0.5 * (1.0 + torch.sin(0.5 * torch.pi * (x - d - 1.0)))
        return torch.where(
            x <= d,
            torch.zeros_like(x),
            torch.where(x >= d + 2.0, torch.ones_like(x), transition),
        )

    def pair_energies(
        self,
        distances: torch.Tensor,
        reference_distances: torch.Tensor,
        c6: torch.Tensor,
        c8: torch.Tensor,
        parameters: D3Parameters,
    ) -> torch.Tensor:
        """Return one Johnson-sine-damped D3 pair energy per atom pair."""
        if not isinstance(parameters, D3JohnsonSineParameters):
            raise TypeError(
                "JohnsonSineDamping requires D3JohnsonSineParameters, "
                f"not {type(parameters).__name__}."
            )

        if torch.any(reference_distances <= 0.0):
            raise ValueError("Johnson sine reference distances must be positive.")

        x = distances / reference_distances
        damping_factor = self._factor(x, parameters.d)

        c6_term = parameters.s6 * c6 * damping_factor / distances**6
        c8_term = parameters.s8 * c8 * damping_factor / distances**8

        return -(c6_term + c8_term)


class BeckeJohnsonSineDamping:
    """D3(BJ) with an additional Johnson-sine short-range switch."""

    name = "bj_sine"

    def default_parameters(self, _method: str) -> D3Parameters:
        raise ValueError(
            "BeckeJohnsonSineDamping requires explicitly supplied parameters."
        )

    def pair_energies(
        self,
        distances: torch.Tensor,
        reference_distances: torch.Tensor,
        c6: torch.Tensor,
        c8: torch.Tensor,
        parameters: D3Parameters,
    ) -> torch.Tensor:
        if not isinstance(parameters, D3BJSineParameters):
            raise TypeError("BeckeJohnsonSineDamping requires D3BJSineParameters.")

        if torch.any(reference_distances <= 0.0):
            raise ValueError("Johnson-sine reference distances must be positive.")

        bj_radius = parameters.a1 * torch.sqrt(c8 / c6) + parameters.a2

        x = distances / reference_distances
        sine_factor = JohnsonSineDamping._factor(x, parameters.d)

        c6_term = parameters.s6 * c6 * sine_factor / (distances**6 + bj_radius**6)
        c8_term = parameters.s8 * c8 * sine_factor / (distances**8 + bj_radius**8)

        return -(c6_term + c8_term)


class TrainableD3BJParameters(torch.nn.Module):
    """Positive, trainable D3(BJ) damping parameters."""

    def __init__(self, initial: D3BJParameters) -> None:
        super().__init__()

        self.raw_s6 = torch.nn.Parameter(self._inverse_softplus(initial.s6))
        self.raw_s8 = torch.nn.Parameter(self._inverse_softplus(initial.s8))
        self.raw_a1 = torch.nn.Parameter(self._inverse_softplus(initial.a1))
        self.raw_a2 = torch.nn.Parameter(self._inverse_softplus(initial.a2))

    @staticmethod
    def _inverse_softplus(value: float) -> torch.Tensor:
        value_tensor = torch.tensor(value, dtype=torch.float64)
        return torch.log(torch.expm1(value_tensor))

    @property
    def s6(self) -> torch.Tensor:
        return F.softplus(self.raw_s6)

    @property
    def s8(self) -> torch.Tensor:
        return F.softplus(self.raw_s8)

    @property
    def a1(self) -> torch.Tensor:
        return F.softplus(self.raw_a1)

    @property
    def a2(self) -> torch.Tensor:
        return F.softplus(self.raw_a2)

    def as_fixed_parameters(self) -> D3BJParameters:
        """Convert optimized tensors into ordinary stored parameter values."""
        return D3BJParameters(
            s6=self.s6.detach().item(),
            s8=self.s8.detach().item(),
            a1=self.a1.detach().item(),
            a2=self.a2.detach().item(),
        )


class TorchD3:
    """Differentiable two-body D3 correction with BJ, TT, or sine damping."""

    def __init__(
        self,
        atomic_numbers: list[int],
        method: str = "hf",
        *,
        damping: DampingModel | None = None,
        parameters: D3Parameters | None = None,
    ):
        self.atomic_numbers = torch.tensor(atomic_numbers, dtype=torch.int64)
        _validate_atomic_numbers(self.atomic_numbers)

        self.method = method
        self.damping = damping if damping is not None else BeckeJohnsonDamping()
        self.reference_data = D3ReferenceData.from_files()

        self.parameters = (
            self.damping.default_parameters(method)
            if parameters is None
            else parameters
        )

    def _pair_reference_distances(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Return R0_AB = r_cov,A + r_cov,B for every atom pair, in bohr."""
        atomic_numbers = self.atomic_numbers.to(device)
        covalent_radii = self.reference_data._lookup(
            self.reference_data.covalent_radii,
            atomic_numbers,
            dtype=dtype,
            device=device,
        )
        return covalent_radii[:, None] + covalent_radii[None, :]

    def energy(
        self,
        coordinates: torch.Tensor,
        parameters: D3Parameters | None = None,
        atom_populations: torch.Tensor | None = None,
        *,
        coordination_numbers: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the D3 energy.

        ``atom_populations`` contains the population ``p_A`` from the
        population-damping construction for every atom.  When supplied, each
        atom-pair D3 energy is multiplied by ``s_A s_B``, where
        ``s_A = [1 - cos(pi * (1 - p_A))] / 2``.  Passing ``None`` leaves the
        selected distance-dependent damping model unchanged.

        If supplied, ``coordination_numbers`` provides one CN per atom. Keep
        it connected to the full coordinates for geometry derivatives.
        """
        self._validate_coordinates(coordinates)

        if parameters is None:
            parameters = self.parameters

        distances = self._pairwise_distances(coordinates)
        reference_distances = self._pair_reference_distances(
            dtype=coordinates.dtype,
            device=coordinates.device,
        )
        c6, c8 = self._pairwise_coefficients(
            coordinates, distances, coordination_numbers
        )

        pair_energies, _ = self._two_body_pair_energies(
            distances,
            reference_distances,
            c6,
            c8,
            parameters,
            atom_populations=atom_populations,
        )

        return pair_energies.sum()

    def energy_and_gradient(
        self,
        coordinates: torch.Tensor,
        parameters: D3Parameters | None = None,
        atom_populations: torch.Tensor | None = None,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not coordinates.requires_grad:
            coordinates = coordinates.detach().clone().requires_grad_(True)

        energy = self.energy(
            coordinates,
            parameters=parameters,
            atom_populations=atom_populations,
        )
        gradient = torch.autograd.grad(energy, coordinates, create_graph=create_graph)[
            0
        ]
        return energy, gradient

    def _two_body_pair_energies(
        self,
        distances: torch.Tensor,
        reference_distances: torch.Tensor,
        c6: torch.Tensor,
        c8: torch.Tensor,
        parameters: D3Parameters,
        *,
        atom_populations: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return damped pair energies and upper-triangle atom-pair indices."""
        n_atoms = distances.shape[0]
        pair_indices = torch.triu_indices(
            n_atoms,
            n_atoms,
            offset=1,
            device=distances.device,
        )
        atom_i, atom_j = pair_indices

        pair_energies = self.damping.pair_energies(
            distances[atom_i, atom_j],
            reference_distances[atom_i, atom_j],
            c6[atom_i, atom_j],
            c8[atom_i, atom_j],
            parameters,
        )

        if atom_populations is not None:
            atom_populations = torch.as_tensor(
                atom_populations,
                dtype=distances.dtype,
                device=distances.device,
            )
            if atom_populations.shape != (n_atoms,):
                raise ValueError(
                    "atom_populations must have shape (n_atoms,) for this D3 system."
                )
            if torch.any(atom_populations < 0.0) or torch.any(atom_populations > 1.0):
                raise ValueError("atom_populations must lie in [0, 1].")

            # Pair population and pair switch:
            # p_AB = p_A p_B
            # u_AB = 1 - p_AB
            # s_AB^pop = [1 - cos(pi * u_AB)] / 2.
            pair_populations = atom_populations[atom_i] * atom_populations[atom_j]
            pair_switch = 0.5 * (1.0 - torch.cos(torch.pi * (1.0 - pair_populations)))

            pair_energies = pair_energies * pair_switch

        return pair_energies, pair_indices

    def _coordination_numbers(self, coordinates, distances):
        """Compute D3 coordination numbers from nuclear coordinates.

        Parameters
        ----------
        coordinates
            Cartesian coordinates with shape ``(n_atoms, 3)``, in bohr.
        atomic_numbers
            Atomic numbers with shape ``(n_atoms,)``.

        Returns
        -------
        torch.Tensor
            Coordination numbers with shape ``(n_atoms,)``.

        Notes
        -----
        Uses the simple-dftd3 coordination-number switching function:

        ``CN_i = sum_{j != i} sigmoid[16 * ((R_cov,i + R_cov,j) / R_ij - 1)]``.
        """
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError(
                "coordinates must have shape (n_atoms, 3), "
                f"but has shape {tuple(coordinates.shape)}."
            )

        atomic_numbers = self.atomic_numbers.to(coordinates.device)
        covalent_radii = self.reference_data._lookup(
            self.reference_data.covalent_radii,
            atomic_numbers,
            dtype=coordinates.dtype,
            device=coordinates.device,
        )

        n_atoms = coordinates.shape[0]
        if covalent_radii.shape != (n_atoms,):
            raise ValueError(
                "atomic_numbers must have shape (n_atoms,), "
                f"but has shape {tuple(atomic_numbers.shape)}."
            )

        if torch.any(covalent_radii <= 0):
            raise ValueError("All covalent radii must be positive.")

        pair_mask = ~torch.eye(
            n_atoms,
            dtype=torch.bool,
            device=coordinates.device,
        )

        # Replace the diagonal only before division; self-pairs are excluded below.
        safe_distances = torch.where(pair_mask, distances, torch.ones_like(distances))
        if torch.any(safe_distances[pair_mask] <= 0.0):
            raise ValueError("coordinates must not contain coincident atoms.")
        radii_sums = covalent_radii[:, None] + covalent_radii[None, :]

        switching_argument = 16.0 * (radii_sums / safe_distances - 1.0)
        pair_contributions = torch.sigmoid(switching_argument)

        return torch.where(
            pair_mask, pair_contributions, torch.zeros_like(distances)
        ).sum(dim=1)

    def _pairwise_c6(
        self,
        coordination_numbers: torch.Tensor,
    ) -> torch.Tensor:
        """Interpolate element-specific pairwise D3 C6 coefficients.

        Parameters
        ----------
        atomic_numbers
            Atomic numbers with shape ``(n_atoms,)``.
        coordination_numbers
            D3 coordination numbers with shape ``(n_atoms,)``.
        Returns
        -------
        torch.Tensor
            Interpolated C6 matrix with shape ``(n_atoms, n_atoms)``. Its
            diagonal is zero because self-interactions are not used in D3.
        """
        atomic_numbers = self.atomic_numbers.to(coordination_numbers.device)

        reference_data = self.reference_data
        reference_coordination_numbers = self.reference_data.coordination_numbers
        _validate_atomic_numbers(
            atomic_numbers,
        )
        c6_reference = reference_data.c6_coefficients

        elements = [int(atomic_number) for atomic_number in atomic_numbers.tolist()]
        reference_weights: list[torch.Tensor] = []

        for atom_index, element in enumerate(elements):
            if element not in reference_coordination_numbers:
                raise ValueError(f"No reference coordination data for Z={element}.")

            reference_cn = reference_coordination_numbers[element].to(
                device=coordination_numbers.device,
                dtype=coordination_numbers.dtype,
            )

            if reference_cn.ndim != 1 or reference_cn.numel() == 0:
                raise ValueError(
                    f"Reference coordination data for Z={element} must be nonempty "
                    "and one-dimensional."
                )

            weights = D3ReferenceData.reference_weights(
                coordination_numbers[atom_index : atom_index + 1],
                reference_cn,
            )

            reference_weights.append(weights[0])

        rows: list[torch.Tensor] = []
        zero = torch.zeros(
            (), dtype=coordination_numbers.dtype, device=coordination_numbers.device
        )

        for atom_i, element_i in enumerate(elements):
            row: list[torch.Tensor] = []

            for atom_j, element_j in enumerate(elements):
                if atom_i == atom_j:
                    row.append(zero)
                    continue

                pair_key = tuple(sorted((element_i, element_j)))
                if pair_key not in c6_reference:
                    raise ValueError(
                        f"No C6 reference data for element pair {pair_key}."
                    )

                c6_block = c6_reference[pair_key].to(
                    device=coordination_numbers.device,
                    dtype=coordination_numbers.dtype,
                )
                weights_i = reference_weights[atom_i]
                weights_j = reference_weights[atom_j]

                # Stored blocks use the sorted element order.
                if element_i > element_j:
                    c6_block = c6_block.T

                expected_shape = (weights_i.numel(), weights_j.numel())
                if c6_block.shape != expected_shape:
                    raise ValueError(
                        f"C6 block for {pair_key} has shape {tuple(c6_block.shape)}, "
                        f"but expected {expected_shape}."
                    )

                pair_weights = weights_i[:, None] * weights_j[None, :]
                valid_reference_pairs = c6_block > 0.0

                if not bool(torch.any(valid_reference_pairs)):
                    raise ValueError(f"C6 block for {pair_key} has no valid entries.")

                # Real D3 normalizes over valid reference-state combinations only.
                numerator = (c6_block * pair_weights).sum()
                denominator = pair_weights[valid_reference_pairs].sum()
                row.append(numerator / denominator)

            rows.append(torch.stack(row))

        return torch.stack(rows)

    @staticmethod
    def _pairwise_c8(
        c6: torch.Tensor,
        r4r2: torch.Tensor,
    ) -> torch.Tensor:
        """Construct pairwise D3 C8 coefficients from C6 and atomic factors."""
        n_atoms = c6.shape[0]

        if c6.shape != (n_atoms, n_atoms):
            raise ValueError("c6 must have shape (n_atoms, n_atoms).")

        if r4r2.shape != (n_atoms,):
            raise ValueError("r4r2 must have shape (n_atoms,).")

        return 3.0 * c6 * r4r2[:, None] * r4r2[None, :]

    @staticmethod
    def _pairwise_distances(coordinates: torch.Tensor) -> torch.Tensor:
        """Return the matrix R_ij of interatomic distances."""
        displacements = coordinates[:, None, :] - coordinates[None, :, :]
        return torch.linalg.vector_norm(displacements, dim=-1)

    def _validate_coordinates(self, coordinates: torch.Tensor) -> None:
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError(
                "coordinates must have shape (n_atoms, 3), "
                f"but has shape {tuple(coordinates.shape)}."
            )

        if coordinates.shape[0] != self.atomic_numbers.numel():
            raise ValueError(
                "coordinates has the wrong number of atoms: "
                f"expected {self.atomic_numbers.numel()}, "
                f"got {coordinates.shape[0]}."
            )

        if not coordinates.is_floating_point():
            raise TypeError("coordinates must have a floating-point dtype.")

        if not torch.isfinite(coordinates).all():
            raise ValueError("coordinates must contain only finite values.")

    def _pairwise_coefficients(self, coordinates, distances, coordination_numbers=None):
        atomic_numbers = self.atomic_numbers.to(coordinates.device)

        if coordination_numbers is None:
            coordination_numbers = self._coordination_numbers(coordinates, distances)
        else:
            if coordination_numbers.shape != (coordinates.shape[0],):
                raise ValueError("coordination_numbers must have shape (n_atoms,).")
            if (
                coordination_numbers.device != coordinates.device
                or coordination_numbers.dtype != coordinates.dtype
            ):
                raise ValueError(
                    "coordination_numbers must match coordinates dtype and device."
                )
            if not torch.isfinite(coordination_numbers).all():
                raise ValueError(
                    "coordination_numbers must contain only finite values."
                )
        c6 = self._pairwise_c6(coordination_numbers)

        r4r2 = self.reference_data._lookup(
            self.reference_data.r4r2_factors,
            atomic_numbers,
            dtype=coordinates.dtype,
            device=coordinates.device,
        )
        c8 = self._pairwise_c8(c6, r4r2)
        return c6, c8


class TorchExternalD3:
    """Differentiable external D3(BJ) corrections for a set of fragments.

    For fragment ``i``, the correction is

    ``E_i = E_total - E_fragment,i - E_inverted_fragment,i``.

    By default, all terms use CNs calculated from the full geometry. Set
    ``coordination_mode="fragment"`` to recover the original isolated-subset
    CNs. ``full_minus_fragment_gradients`` differentiates E_total minus
    E_fragment, while ``external_energies_and_gradients`` differentiates
    E_i itself.
    """

    def __init__(
        self,
        atomic_numbers: list[int],
        fragments: list[list[int]],
        inverted_fragments: list[list[int]],
        method: str = "hf",
        *,
        damping: DampingModel | None = None,
        parameters: D3Parameters | None = None,
        fragment_atom_populations: list[torch.Tensor] | None = None,
        coordination_mode: str = "full",
    ) -> None:
        if coordination_mode not in ("full", "fragment"):
            raise ValueError("coordination_mode must be 'full' or 'fragment'.")
        self.coordination_mode = coordination_mode
        if len(fragments) != len(inverted_fragments):
            raise ValueError(
                "fragments and inverted_fragments must have the same length."
            )

        self.total_d3 = TorchD3(
            atomic_numbers,
            method=method,
            damping=damping,
            parameters=parameters,
        )

        self.n_atoms = len(atomic_numbers)
        self.fragment_atom_populations: list[torch.Tensor] | None

        if fragment_atom_populations is not None:
            if len(fragment_atom_populations) != len(fragments):
                raise ValueError(
                    "fragment_atom_populations must provide one (n_atoms,) vector "
                    "for each fragment."
                )

            self.fragment_atom_populations = []

            for fragment_number, population_values in enumerate(
                fragment_atom_populations
            ):
                populations = torch.as_tensor(population_values, dtype=torch.float64)

                if populations.shape != (self.n_atoms,):
                    raise ValueError(
                        f"Population vector for fragment {fragment_number} must have "
                        "shape (n_atoms,)."
                    )

                if torch.any(populations < 0.0) or torch.any(populations > 1.0):
                    raise ValueError(
                        "All fragment atom populations must lie in [0, 1]."
                    )

                self.fragment_atom_populations.append(populations)

        else:
            self.fragment_atom_populations = None

        self.fragment_indices = [
            self._validate_atom_indices(indices, "fragment") for indices in fragments
        ]
        self.inverted_fragment_indices = [
            self._validate_atom_indices(indices, "inverted fragment")
            for indices in inverted_fragments
        ]

        self.fragment_d3 = [
            TorchD3(
                self.total_d3.atomic_numbers[indices].tolist(),
                method=method,
                damping=self.total_d3.damping,
                parameters=self.total_d3.parameters,
            )
            for indices in self.fragment_indices
        ]

        self.inverted_fragment_d3 = [
            TorchD3(
                self.total_d3.atomic_numbers[indices].tolist(),
                method=method,
                damping=self.total_d3.damping,
                parameters=self.total_d3.parameters,
            )
            for indices in self.inverted_fragment_indices
        ]

    def _validate_atom_indices(
        self,
        atom_indices: list[int],
        label: str,
    ) -> torch.Tensor:
        indices = torch.as_tensor(atom_indices, dtype=torch.int64)

        if indices.ndim != 1 or indices.numel() == 0:
            raise ValueError(
                f"{label} atom indices must be a nonempty one-dimensional sequence."
            )

        if torch.any(indices < 0) or torch.any(indices >= self.n_atoms):
            raise ValueError(
                f"{label} atom indices must lie between 0 and {self.n_atoms - 1}."
            )

        if torch.unique(indices).numel() != indices.numel():
            raise ValueError(f"{label} atom indices must not contain duplicates.")

        return indices

    def energies(
        self,
        coordinates: torch.Tensor,
        parameters: D3Parameters | None = None,
    ) -> torch.Tensor:
        """Return one external D3 energy per fragment."""
        fragment_energies = []
        full_cn = self._full_coordination_numbers(coordinates)

        for fragment_number, (
            fragment_indices,
            inverted_indices,
            fragment_d3,
            inverted_d3,
        ) in enumerate(
            zip(
                self.fragment_indices,
                self.inverted_fragment_indices,
                self.fragment_d3,
                self.inverted_fragment_d3,
            )
        ):
            fragment_atom_indices = fragment_indices.to(coordinates.device)
            inverted_atom_indices = inverted_indices.to(coordinates.device)
            populations = self._populations_for(fragment_number, coordinates)

            total_energy = self.total_d3.energy(
                coordinates,
                parameters=parameters,
                atom_populations=populations,
                coordination_numbers=full_cn,
            )

            fragment_energy = fragment_d3.energy(
                coordinates[fragment_atom_indices],
                parameters=parameters,
                atom_populations=(
                    None if populations is None else populations[fragment_atom_indices]
                ),
                coordination_numbers=None
                if full_cn is None
                else full_cn[fragment_atom_indices],
            )
            inverted_energy = inverted_d3.energy(
                coordinates[inverted_atom_indices],
                parameters=parameters,
                atom_populations=(
                    None if populations is None else populations[inverted_atom_indices]
                ),
                coordination_numbers=None
                if full_cn is None
                else full_cn[inverted_atom_indices],
            )

            fragment_energies.append(total_energy - fragment_energy - inverted_energy)

        return torch.stack(fragment_energies)

    def _full_coordination_numbers(
        self, coordinates: torch.Tensor
    ) -> torch.Tensor | None:
        """Compute full-system CNs once without detaching their coordinate graph."""
        if self.coordination_mode == "fragment":
            return None
        self.total_d3._validate_coordinates(coordinates)
        distances = self.total_d3._pairwise_distances(coordinates)
        return self.total_d3._coordination_numbers(coordinates, distances)

    def _populations_for(
        self,
        fragment_number: int,
        coordinates: torch.Tensor,
    ) -> torch.Tensor | None:
        """Return the full-system population vector for one embedding fragment."""
        if self.fragment_atom_populations is None:
            return None
        return self.fragment_atom_populations[fragment_number].to(
            dtype=coordinates.dtype,
            device=coordinates.device,
        )

    def full_minus_fragment_gradients(
        self,
        coordinates: torch.Tensor,
        parameters: D3Parameters | None = None,
        *,
        create_graph: bool = False,
    ) -> list[torch.Tensor]:
        """Return external-D3 gradients on each fragment's own atoms.

        For fragment A, this evaluates d/dR_A [E_total - E_A].
        This deliberately omits the complement energy. With full-system CNs,
        its derivative is generally nonzero, so these gradients differ from
        the gradients of the energies returned by ``energies``.
        """
        if not coordinates.requires_grad:
            coordinates = coordinates.detach().clone().requires_grad_(True)

        fragment_gradients: list[torch.Tensor] = []
        full_cn = self._full_coordination_numbers(coordinates)

        for fragment_number, (fragment_indices, fragment_d3) in enumerate(
            zip(
                self.fragment_indices,
                self.fragment_d3,
            )
        ):
            fragment_atom_indices = fragment_indices.to(coordinates.device)
            fragment_coordinates = coordinates[fragment_atom_indices]
            populations = self._populations_for(fragment_number, coordinates)

            total_energy = self.total_d3.energy(
                coordinates,
                parameters=parameters,
                atom_populations=populations,
                coordination_numbers=full_cn,
            )

            fragment_energy = fragment_d3.energy(
                fragment_coordinates,
                parameters=parameters,
                atom_populations=(
                    None if populations is None else populations[fragment_atom_indices]
                ),
                coordination_numbers=None
                if full_cn is None
                else full_cn[fragment_atom_indices],
            )
            full_gradient = torch.autograd.grad(
                total_energy - fragment_energy,
                coordinates,
                create_graph=create_graph,
                retain_graph=full_cn is not None or create_graph,
            )[0]

            external_gradient = full_gradient[fragment_atom_indices]
            fragment_gradients.append(external_gradient)

        return fragment_gradients

    def external_energies_and_gradients(
        self,
        coordinates: torch.Tensor,
        parameters: D3Parameters | None = None,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return external D3 energies and their gradients for each fragment.

        For fragment A, the energy is

            E_external = E_total - E_A - E_complement.

        The returned gradient is the derivative of that energy with respect
        to the coordinates of the atoms in A. Each gradient has shape
        (n_fragment_atoms, 3).

        With full-system coordination numbers, this gradient can differ
        from the result of full_minus_fragment_gradients(), because the
        complement energy can depend on the coordinates of atoms in A.
        """
        if not coordinates.requires_grad:
            coordinates = coordinates.detach().clone().requires_grad_(True)

        external_energies = []
        fragment_gradients = []

        # Compute the full-system CNs once, keeping them connected to
        # coordinates so their response contributes to the gradients.
        full_cn = self._full_coordination_numbers(coordinates)

        for fragment_number, (
            fragment_indices,
            inverted_indices,
            fragment_d3,
            inverted_d3,
        ) in enumerate(
            zip(
                self.fragment_indices,
                self.inverted_fragment_indices,
                self.fragment_d3,
                self.inverted_fragment_d3,
            )
        ):
            fragment_atom_indices = fragment_indices.to(coordinates.device)
            inverted_atom_indices = inverted_indices.to(coordinates.device)
            populations = self._populations_for(fragment_number, coordinates)

            total_energy = self.total_d3.energy(
                coordinates,
                parameters=parameters,
                atom_populations=populations,
                coordination_numbers=full_cn,
            )

            fragment_energy = fragment_d3.energy(
                coordinates[fragment_atom_indices],
                parameters=parameters,
                atom_populations=(
                    None if populations is None else populations[fragment_atom_indices]
                ),
                coordination_numbers=(
                    None if full_cn is None else full_cn[fragment_atom_indices]
                ),
            )

            inverted_energy = inverted_d3.energy(
                coordinates[inverted_atom_indices],
                parameters=parameters,
                atom_populations=(
                    None if populations is None else populations[inverted_atom_indices]
                ),
                coordination_numbers=(
                    None if full_cn is None else full_cn[inverted_atom_indices]
                ),
            )

            external_energy = total_energy - fragment_energy - inverted_energy

            # The full-system CN graph is shared by the fragments, so keep it
            # until the last fragment has been differentiated. Also keep the
            # graph when higher-order derivatives have been requested.
            retain_graph = create_graph or (
                full_cn is not None and fragment_number < len(self.fragment_indices) - 1
            )

            full_gradient = torch.autograd.grad(
                external_energy,
                coordinates,
                create_graph=create_graph,
                retain_graph=retain_graph,
            )[0]

            external_energies.append(external_energy)
            fragment_gradients.append(full_gradient[fragment_atom_indices])

        return torch.stack(external_energies), fragment_gradients
