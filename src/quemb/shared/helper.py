import atexit
import functools
import inspect
import logging
import shutil
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from inspect import signature
from itertools import islice
from pathlib import Path
from typing import Any, ParamSpec, TypeVar, overload

import numba as nb
import numpy as np
import numpy.typing as npt
from attrs import define, field
from ordered_set import OrderedSet
from pyscf import lib

from quemb.shared.typing import Integral, Matrix, SupportsRichComparison, T

_Function = TypeVar("_Function", bound=Callable)
_T_Integral = TypeVar("_T_Integral", bound=Integral)
_T_int_dtype = TypeVar("_T_int_dtype", bound=np.integer)
_T = TypeVar("_T")
_R = TypeVar("_R")
_P = ParamSpec("_P")
logger = logging.getLogger(__name__)


# Note that we have once Callable and once Function.
# This is **intentional**.
# The inner function `update_doc` takes a function
# and returns a function **with** the exact same signature.
def add_docstring(doc: str | None) -> Callable[[_Function], _Function]:
    """Add a docstring to a function as decorator.

    Is useful for programmatically generating docstrings.

    Parameters
    ----------
    doc: str
        A docstring.

    Example
    ----------
    >>> @add_docstring("Returns 'asdf'")
    >>> def f():
    >>>     return 'asdf'
    is equivalent to
    >>> def f():
    >>>     "Returns 'asdf'"
    >>>     return 'asdf'
    """

    def update_doc(f: _Function) -> _Function:
        f.__doc__ = doc
        return f

    return update_doc


def ensure(condition: bool, message: str = "") -> None:
    """This function can be used instead of :python:`assert`,
    if the test should be always executed.
    """
    if not condition:
        message = message if message else "Invariant condition was violated."
        raise ValueError(message)


def copy_docstring(f: Callable) -> Callable[[_Function], _Function]:
    """Copy docstring from another function as decorator."""
    return add_docstring(f.__doc__)


def _get_init_docstring(obj: type) -> str:
    sig = signature(obj.__init__)  # type: ignore[misc]
    docstring = """Initialization

Parameters
----------
"""
    # we want to skip `self`
    for var in islice(sig.parameters.values(), 1, None):
        docstring += f"{var.name}: {var.annotation}\n"
    return docstring


def add_init_docstring(obj: type) -> type:
    """Add a sensible docstring to the __init__ method of an attrs class

    Makes only sense if the attributes are type-annotated.
    Is a stopgap measure until https://github.com/sphinx-doc/sphinx/issues/10682
    is solved.
    """
    obj.__init__.__doc__ = _get_init_docstring(obj)  # type: ignore[misc]
    return obj


def unused(*args: Any) -> None:
    pass


def with_omp_threads(func: Callable[_P, _R], n_threads: int) -> Callable[_P, _R]:
    """Return :python:`func` wrapped to run with :python:`n_threads` OpenMP threads.

    Setting the environment variable :python:`OMP_NUM_THREADS`
    after the start of the process has no effect!
    The previous number of threads is restored after each call.
    Note that this does not limit the threads of a BLAS library
    that does not use OpenMP, such as OpenBLAS with pthreads.
    """

    @functools.wraps(func)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with lib.with_omp_threads(n_threads):
            return func(*args, **kwargs)

    return wrapped


def ncore_(z: int) -> int:
    if 1 <= z <= 2:
        nc = 0
    elif 2 <= z <= 5:
        nc = 1
    elif 5 <= z <= 12:
        nc = 1
    elif 12 <= z <= 30:
        nc = 5
    elif 31 <= z <= 38:
        nc = 9
    elif 39 <= z <= 48:
        nc = 14
    elif 49 <= z <= 56:
        nc = 18
    else:
        raise ValueError("Ncore not computed in helper.ncore(), add it yourself!")
    return nc


def delete_multiple_files(*args: Iterable[Path]) -> None:
    for files in args:
        for file in files:
            file.unlink()


@define
class FunctionTimer:
    stats: dict = field(factory=lambda: defaultdict(lambda: {"time": 0.0, "calls": 0}))

    def reset(self) -> None:
        self.stats = defaultdict(lambda: {"time": 0.0, "calls": 0})

    def timeit(self, func: Callable[_P, _R]) -> Callable[_P, _R]:
        """Decorator to time a function and record stats using Timer."""

        @functools.wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            timer = Timer(message=f"Timing {func.__module__}.{func.__qualname__}")
            result = func(*args, **kwargs)
            duration = timer.elapsed()

            key = f"{func.__module__}.{func.__qualname__}"
            self.stats[key]["time"] += duration
            self.stats[key]["calls"] += 1

            logger.info(
                "Called %s: duration=%.4fs, calls=%d",
                key,
                duration,
                self.stats[key]["calls"],
            )
            return result

        return wrapper

    def print_top(self, n: int = 10) -> None:
        """Print the top-n functions by total accumulated time."""
        sorted_stats = sorted(
            self.stats.items(), key=lambda item: item[1]["time"], reverse=True
        )
        print(f"{'Function':60} {'Calls':>10} {'Total Time (s)':>15}")
        print("-" * 90)
        for name, data in sorted_stats[:n]:
            print(f"{name:60} {data['calls']:10d} {data['time']:15.6f}")


timer = FunctionTimer()


@define(frozen=True)
class Timer:
    """Simple class to time code execution"""

    message: str = "Elapsed time"
    start: float = field(init=False, factory=time.perf_counter)

    def __attrs_post_init__(self) -> None:
        logger.info(f"Timer with message '{self.message}' started.")

    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def str_elapsed(self, message: str | None = None) -> str:
        return f"{self.message if message is None else message}: {self.elapsed():.5f}"


@overload
def njit(f: _Function, *, nogil: bool) -> _Function: ...
@overload
def njit(*, nogil: bool, **kwargs: Any) -> Callable[[_Function], _Function]: ...


def njit(
    f: _Function | None = None, *, nogil: bool, **kwargs: Any
) -> _Function | Callable[[_Function], _Function]:
    """Type-safe jit wrapper that caches the compiled function

    With this jit wrapper, you can actually use static typing together with numba.
    The crucial declaration is that the decorated function's interface is preserved,
    i.e. mapping :class:`Function` to :class:`Function`.
    Otherwise the following example would not raise a type error:

    .. code-block:: python

        @numba.njit
        def f(x: int) -> int:
            return x

        f(2.0)   # No type error for numba < 0.68

    While the same example, using this custom :func:`njit` would raise a type error.
    Since numba 0.68, :code:`numba.njit` is typed itself and also raises the type error,
    but this wrapper is kept because it also sets :code:`cache=True` by default.
    """
    if f is None:
        return nb.njit(cache=True, nogil=nogil, **kwargs)
    else:
        return nb.njit(f, cache=True, nogil=nogil, **kwargs)


@overload
def gauss_sum(n: _T_Integral) -> _T_Integral: ...
@overload
def gauss_sum(n: npt.NDArray[_T_int_dtype]) -> npt.NDArray[_T_int_dtype]: ...
@njit(nogil=True)
def gauss_sum(
    n: _T_Integral | npt.NDArray[_T_int_dtype],
) -> _T_Integral | npt.NDArray[_T_int_dtype]:
    r"""Return the sum :math:`\sum_{i=1}^n i`

    Parameters
    ----------
    n :
    """
    return (n * (n + 1)) // 2  # type: ignore[return-value]


@overload
def ravel_symmetric(a: _T_Integral, b: _T_Integral) -> _T_Integral: ...
@overload
def ravel_symmetric(
    a: npt.NDArray[_T_int_dtype], b: npt.NDArray[_T_int_dtype]
) -> npt.NDArray[_T_int_dtype]: ...
@njit(nogil=True)
def ravel_symmetric(
    a: _T_Integral | npt.NDArray[_T_int_dtype],
    b: _T_Integral | npt.NDArray[_T_int_dtype],
) -> _T_Integral | npt.NDArray[_T_int_dtype]:
    """Flatten the index a, b assuming symmetry.

    The resulting indexation for a matrix looks like this::

        0
        1   2
        3   4   5
        6   7   8   9

    Works element-wise for scalars and for arrays of indices.

    Parameters
    ----------
    a :
    b :
    """
    return gauss_sum(np.maximum(a, b)) + np.minimum(a, b)


@njit(nogil=True)
def n_symmetric(n: _T_Integral) -> _T_Integral:
    "The number if symmetry-equivalent pairs i <= j, for i <= n and j <= n"
    return ravel_symmetric(n - 1, n - 1) + 1  # type: ignore[return-value]


@njit(nogil=True)
def unravel_symmetric(i: Integral) -> tuple[int, int]:
    a = int((np.sqrt(8 * i + 1) - 1) // 2)
    return a, i - gauss_sum(a)


@overload
def ravel_eri_idx(
    a: _T_Integral, b: _T_Integral, c: _T_Integral, d: _T_Integral
) -> _T_Integral: ...
@overload
def ravel_eri_idx(
    a: npt.NDArray[_T_int_dtype],
    b: npt.NDArray[_T_int_dtype],
    c: npt.NDArray[_T_int_dtype],
    d: npt.NDArray[_T_int_dtype],
) -> npt.NDArray[_T_int_dtype]: ...
@njit(nogil=True)
def ravel_eri_idx(
    a: _T_Integral | npt.NDArray[_T_int_dtype],
    b: _T_Integral | npt.NDArray[_T_int_dtype],
    c: _T_Integral | npt.NDArray[_T_int_dtype],
    d: _T_Integral | npt.NDArray[_T_int_dtype],
) -> _T_Integral | npt.NDArray[_T_int_dtype]:
    """Return compound index given four indices using Yoshimine sort and
    assuming 8-fold permutational symmetry

    Works element-wise for scalars and for arrays of indices.
    """
    # the union of the arguments matches no single overload of ravel_symmetric
    return ravel_symmetric(ravel_symmetric(a, b), ravel_symmetric(c, d))  # type: ignore[type-var]


@njit(nogil=True)
def unravel_eri_idx(i: _T_Integral) -> tuple[int, int, int, int]:
    """Invert :func:`ravel_eri_idx`"""
    ab, cd = unravel_symmetric(i)
    a, b = unravel_symmetric(ab)
    c, d = unravel_symmetric(cd)
    return a, b, c, d


@njit(nogil=True)
def n_eri(n: _T_Integral) -> _T_Integral:
    return ravel_eri_idx(n - 1, n - 1, n - 1, n - 1) + 1  # type: ignore[return-value]


@overload
def ravel_C(a: _T_Integral, b: _T_Integral, n_cols: _T_Integral) -> _T_Integral: ...
@overload
def ravel_C(
    a: npt.NDArray[_T_int_dtype], b: npt.NDArray[_T_int_dtype], n_cols: Integral
) -> npt.NDArray[_T_int_dtype]: ...
@njit(nogil=True)
def ravel_C(
    a: _T_Integral | npt.NDArray[_T_int_dtype],
    b: _T_Integral | npt.NDArray[_T_int_dtype],
    n_cols: Integral,
) -> _T_Integral | npt.NDArray[_T_int_dtype]:
    """Flatten the index a, b assuming row-mayor/C indexing

    The resulting indexation for a 3 by 4 matrix looks like this::

        0   1   2   3
        4   5   6   7
        8   9  10  11

    Works element-wise for scalars and for arrays of indices.

    Parameters
    ----------
    a :
    b :
    n_cols :
    """
    assert np.all(b < n_cols)  # type: ignore[operator]
    return (a * n_cols) + b  # type: ignore[return-value,operator]


@overload
def ravel_Fortran(
    a: _T_Integral, b: _T_Integral, n_rows: _T_Integral
) -> _T_Integral: ...
@overload
def ravel_Fortran(
    a: npt.NDArray[_T_int_dtype], b: npt.NDArray[_T_int_dtype], n_rows: Integral
) -> npt.NDArray[_T_int_dtype]: ...
@njit(nogil=True)
def ravel_Fortran(
    a: _T_Integral | npt.NDArray[_T_int_dtype],
    b: _T_Integral | npt.NDArray[_T_int_dtype],
    n_rows: Integral,
) -> _T_Integral | npt.NDArray[_T_int_dtype]:
    """Flatten the index a, b assuming column-mayor/Fortran indexing

    The resulting indexation for a 3 by 4 matrix looks like this::

        0   3   6   9
        1   4   7  10
        2   5   8  11

    Works element-wise for scalars and for arrays of indices.

    Parameters
    ----------
    a :
    b :
    n_rows :
    """
    assert np.all(a < n_rows)  # type: ignore[operator]
    return a + (b * n_rows)  # type: ignore[return-value,operator]


@overload
def symmetric_different_size(m: _T_Integral, n: _T_Integral) -> _T_Integral: ...
@overload
def symmetric_different_size(
    m: npt.NDArray[_T_int_dtype], n: npt.NDArray[_T_int_dtype]
) -> npt.NDArray[_T_int_dtype]: ...
@njit(nogil=True)
def symmetric_different_size(
    m: _T_Integral | npt.NDArray[_T_int_dtype],
    n: _T_Integral | npt.NDArray[_T_int_dtype],
) -> _T_Integral | npt.NDArray[_T_int_dtype]:
    r"""Return the number of unique elements in a symmetric matrix of different row
    and column length

    This is for example the situation for pairs :math:`\mu, i` where :math:`\mu`
    is an AO and :math:`i` is a fragment orbital.

    The assumed structure of the symmetric matrix is::

        *   *   *   *
        *   *   *   *
        *   *   0   0
        *   *   0   0

    where the stars denote non-zero elements.

    Works element-wise for scalars and for arrays of indices.

    Parameters
    ----------
    m:
    n:
    """
    lo, hi = np.minimum(m, n), np.maximum(m, n)
    return gauss_sum(lo) + lo * (hi - lo)  # type: ignore[operator,return-value]


@njit(nogil=True)
def get_flexible_n_eri(
    p_max: _T_Integral, q_max: _T_Integral, r_max: _T_Integral, s_max: _T_Integral
) -> _T_Integral:
    r"""Return the number of unique ERIs but allowing different number of orbitals.

    This is for example the situation for a tuple :math:`\mu, \nu, \kappa, i`,
    where :math:`\mu, \nu, \kappa` are AOs and :math:`i` is a fragment orbital.
    This function returns the number of unique ERIs :math:`g_{\mu, \nu, \kappa, i}`.

    Parameters
    ----------
    p_max:
    q_max:
    r_max:
    s_max:
    """

    return symmetric_different_size(
        symmetric_different_size(p_max, q_max), symmetric_different_size(r_max, s_max)
    )


def union_of_seqs(*seqs: Sequence[T]) -> OrderedSet[T]:
    """Merge multiple sequences into a single :class:`OrderedSet`.

    This preserves the order of the elements in each sequence,
    and of the arguments to this function, but removes duplicates.
    (Always the first occurrence of an element is kept.)

    .. code-block:: python

        merge_seq([1, 2], [2, 3], [1, 4]) -> OrderedSet([1, 2, 3, 4])
    """
    # mypy wrongly complains that the arg type is not valid, which it is.
    return OrderedSet().union(*seqs)  # type: ignore[arg-type]


def get_calling_function_name() -> str:
    """Do stack inspection shenanigan to obtain the name
    of the calling function"""
    return inspect.stack()[1][3]


def clean_overlap(M: Matrix[np.float64], epsilon: float = 1e-12) -> Matrix[np.int64]:
    """We assume that M is a (not necessarily square) overlap matrix
    between ortho-normal vectors. We clean for floating point noise and return
    an integer matrix with only 0s and 1s."""
    M = M.copy()
    very_small = np.abs(M) < epsilon
    M[very_small] = 0
    assert (np.abs(1 - M[~very_small]) < epsilon).all()
    M[~very_small] = 1
    return M.astype(np.int64)


_T_comparable = TypeVar("_T_comparable", bound=SupportsRichComparison)


def argsort(
    seq: Sequence[_T_comparable],
    key: Callable[[_T_comparable], SupportsRichComparison] | None = None,
) -> list[int]:
    """Returns the index that sorts a sequence.

    Parameters
    ----------
    seq:
        The sequence to be sorted.
    key:
        Apply function before comparing.
        Behaves exactly as the same argument to :func:`sorted`.
    """
    if key is None:
        return sorted(range(len(seq)), key=lambda i: seq[i])  # type: ignore[arg-type]
    else:
        return sorted(range(len(seq)), key=lambda i: key(seq[i]))


def normalize_column_signs(
    arr: Matrix[np.floating], epsilon: float = 1e-5
) -> Matrix[np.float64]:
    """
    Divide each column by the sign of its first non-zero entry (if any).

    Can be used to compare two MO matrices for (near-)equality, because it fixes
    the sign factor for both.

    Parameters
    ----------
    arr :
        A 2D numpy array.

    Returns
    -------
        New array with columns divided by the sign of their first non-zero element.
    """
    # Get a mask of non-zero entries
    nonzero_mask = abs(arr) > epsilon

    # Get row indices for first non-zero in each column
    first_nonzero_idx = np.where(nonzero_mask.any(0), nonzero_mask.argmax(0), -1)

    # Extract the first non-zero value per column, defaulting to 1.0 if none exist
    signs = np.ones(arr.shape[1])
    valid = first_nonzero_idx != -1
    signs[valid] = np.sign(
        arr[first_nonzero_idx[valid], np.arange(arr.shape[1])[valid]]
    )
    return arr / signs


def clear_directory(path: Path) -> None:
    """Clean the **contents** of a directory, including subdirectories,
    but not the directory itself."""
    for item in path.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def register_clean_exit(
    func: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
) -> Callable[_P, _T]:
    """Execute a function upon clean exits.

    Does the same as :func:`atexit.register`, but **only** executes the function
    if a clean exit happened.
    The function is not executed if the program terminates with an error.
    Can be used as a decorator.
    """

    def inner(*args: _P.args, **kwargs: _P.kwargs) -> None:
        if not hasattr(sys, "last_exc"):
            func(*args, **kwargs)

    atexit.register(inner, *args, **kwargs)
    return func
