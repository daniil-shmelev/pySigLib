# Copyright 2026 Daniil Shmelev
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

from typing import Union, List, Tuple, Optional
import numpy as np
import torch

from .._core.param_checks import check_type, check_n_jobs
from ..basis.sig_length import sig_length, log_sig_length
from ..sig.sig_join import sig_join
from ..sig.sig import sig_combine, sig, _check_sig_method
from ..log_sig.log_sig_join import log_sig_join
from ..log_sig.log_sig_combine import log_sig_combine
from ..log_sig.log_sig import log_sig
from ..branched.branched_sig import branched_sig, branched_sig_combine, branched_sig_length
from ..branched.branched_log_sig import (branched_sig_to_log_sig,
                                _resolve_branched_log_sig_method)
from ._utils import (
    _make_zero,
    _make_identity_sig,
    _stack,
    _validate_push_point,
    _validate_push_batch,
    _cat_time,
    _expand_time,
    _flip_time,
    _last_time_step,
    _copy_sig,
    _word_reversal,
    _reorder,
)


class _CumulativeStream:
    """Shared base for cumulative signature and log-signature streams."""

    def __init__(self, dimension: int, degree: int):
        self._dimension = dimension
        self._degree = degree
        self._entries = []
        self._last_point = None
        self._start = 0
        self._batch_shape = None  # locked in by the first push

    def _init_first_point(self, batch, point):
        raise NotImplementedError

    def _push_displacement(self, displacement):
        raise NotImplementedError

    def _push_batch_path(self, batch_path):
        raise NotImplementedError

    def _pop_front_extra(self):
        pass

    def _interval_from_entries(self, si: int, ei: int):
        raise NotImplementedError

    def push(self, point: Union[np.ndarray, torch.Tensor]) -> None:
        batch = _validate_push_point(point, self._dimension, self._batch_shape)
        if self._last_point is None:
            self._batch_shape = batch
            self._last_point = point
            self._init_first_point(batch, point)
            return
        self._push_displacement(point - self._last_point)
        self._last_point = point

    def push_batch(self, points: Union[np.ndarray, torch.Tensor]) -> None:
        batch, n_points = _validate_push_batch(points, self._dimension, self._batch_shape)
        if n_points == 0:
            return
        if self._last_point is None:
            self.push(points[..., 0, :])
            if n_points == 1:
                return
            points = points[..., 1:, :]
            n_points -= 1

        batch_path = _cat_time(_expand_time(self._last_point), points)
        self._push_batch_path(batch_path)
        self._last_point = _last_time_step(points)

    def pop_front(self) -> None:
        if len(self._entries) <= 1:
            raise ValueError("Cannot pop_front: stream has 1 or fewer entries")
        self._entries.pop(0)
        self._pop_front_extra()
        self._start += 1

    def sig(self, start: int, end: int) -> Union[np.ndarray, torch.Tensor]:
        si = start - self._start
        ei = end - self._start
        if si < 0 or ei < 0 or si >= len(self._entries) or ei >= len(self._entries):
            raise IndexError(
                f"Indices [{start}, {end}] out of range "
                f"[{self._start}, {self._start + len(self._entries) - 1}]"
            )
        # Fast path: no pops + si==0 means combine is a no-op. Return a fresh
        # copy so the caller can't mutate internal state.
        if si == 0 and self._start == 0:
            return _copy_sig(self._entries[ei])
        return self._interval_from_entries(si, ei)

    def sig_batch(self, intervals: List[Tuple[int, int]]) -> Union[np.ndarray, torch.Tensor]:
        results = [self.sig(s, e) for s, e in intervals]
        return _stack(results, self._entries[0])

    def sig_all(self) -> Union[np.ndarray, torch.Tensor]:
        return _stack(self._entries, self._entries[0])

    @property
    def size(self) -> int:
        """Number of checkpoints currently in the stream."""
        return len(self._entries)

    @property
    def start_index(self) -> int:
        """Absolute index of the first checkpoint in the stream."""
        return self._start

    @property
    def end_index(self) -> int:
        """Absolute index of the last checkpoint in the stream."""
        return self._start + len(self._entries) - 1

    @property
    def batch_shape(self) -> Union[tuple, None]:
        """Batch shape locked in by the first push, or ``None`` if nothing has been pushed."""
        return self._batch_shape


class SigStream(_CumulativeStream):
    """
    A stateful stream that maintains precomputed cumulative signatures over a growing
    path, supporting efficient push/pop operations and O(1) arbitrary interval queries.

    The stream stores cumulative signatures ``S(0, t)`` at checkpoints. Any interval
    signature is computed via Chen's identity: ``S(a, b) = S(0, a)^{-1} * S(0, b)``.
    The inverse is computed when it is needed.

    Each ``push`` stores one checkpoint. Each non-empty ``push_batch`` stores
    its endpoint. If the stream is empty, it also stores the first point when
    the batch contains more than one point. Query indices refer to these
    checkpoints. For the signature of every prefix of a known path, use
    :func:`sig` with ``stream=True``.

    Supports numpy arrays, torch tensors (with autograd via ``pysiglib.torch_api``),
    and JAX arrays (via ``pysiglib.jax_api``). Accepts a single path or a batch of
    independent paths - the batch shape is inferred from the first ``push`` /
    ``push_batch`` call and locked in for the rest of the stream's lifetime. A single
    ``SigStream`` instance can therefore track many independent paths in parallel.

    :param dimension: Dimension of the underlying space, :math:`d`.
    :type dimension: int
    :param degree: Truncation level of the signature, :math:`N`.
    :type degree: int
    :param scalar_term: If True, stored signatures include the leading constant
        1 at index 0. If False (default), the leading element is stripped.
    :type scalar_term: bool
    :param method: Signature algorithm for ``push_batch``: ``"auto"`` (default),
        ``"horner"``, or ``"ps"`` (prefix-suffix factorisation). Single-point
        updates use ``sig_join``.
    :type method: str
    :param ps_split: Optional maximum degree of a prefix in the prefix-suffix
        algorithm for ``method="ps"``.
        See :func:`sig`. ``None`` selects the split automatically.
    :type ps_split: int | None
    :param n_jobs: Number of threads to run in parallel in the internal ``sig``,
        ``sig_join`` and ``sig_combine`` calls. If ``n_jobs = 1`` the computation is
        serial. If ``-1``, all available threads are used. For ``n_jobs < -1``,
        ``max_threads + 1 + n_jobs`` threads are used.
    :type n_jobs: int

    Example::

        import pysiglib
        import numpy as np

        # Single path, one checkpoint per point
        stream = pysiglib.SigStream(dimension=3, degree=4)
        path = np.random.randn(50, 3)
        for point in path:
            stream.push(point)
        s = stream.sig(10, 30)  # signature of path[10:31], shape (sig_length,)

        # Batch of 8 independent paths, one checkpoint per chunk of 10 points
        stream = pysiglib.SigStream(dimension=3, degree=4)
        paths = np.random.randn(8, 50, 3)
        stream.push(paths[:, 0])
        for i in range(0, 50, 10):
            stream.push_batch(paths[:, max(i, 1):i + 10])
        s = stream.sig(1, 3)  # signature of paths[:, 9:30], shape (8, sig_length)
    """

    def __init__(self, dimension: int, degree: int,
                 *,
                 scalar_term: bool = False, method="auto", ps_split=None, n_jobs: int = 1,
                 _sig_join=None, _sig_combine=None, _sig=None, _sig_length=None,
                 _use_sig_method=True):
        check_n_jobs(n_jobs)
        if _use_sig_method:
            _check_sig_method(method, ps_split, degree)
        super().__init__(dimension, degree)
        self._scalar_term = scalar_term
        self._sig_len = (_sig_length or sig_length)(dimension, degree, scalar_term=scalar_term)
        raw_sig = _sig or sig
        raw_sig_join = _sig_join or sig_join
        raw_sig_combine = _sig_combine or sig_combine
        sig_options = dict(method=method, ps_split=ps_split) if _use_sig_method else {}
        self._sig_fn = lambda path, deg: raw_sig(
            path, deg, scalar_term=scalar_term, n_jobs=n_jobs, **sig_options)
        self._sig_combine_fn = lambda s1, s2, dim, deg: raw_sig_combine(
            s1, s2, dim, deg, n_jobs=n_jobs)
        self._sig_join_fn = lambda s, disp, dim, deg, prepend=False: raw_sig_join(
            s, disp, dim, deg, prepend=prepend, n_jobs=n_jobs)
        self._reversals = {}  # word reversal by array type, dtype and device

    def _init_first_point(self, batch, point):
        self._entries.append(_make_identity_sig(self._sig_len, batch, point, self._scalar_term))

    def _push_displacement(self, displacement):
        self._entries.append(self._sig_join_fn(
            self._entries[-1], displacement, self._dimension, self._degree))

    def _push_batch_path(self, batch_path):
        batch_sig = self._sig_fn(batch_path, self._degree)
        self._entries.append(self._sig_combine_fn(
            self._entries[-1], batch_sig, self._dimension, self._degree))

    def _inverse(self, i: int):
        """Return the inverse of the cumulative signature at entry ``i``."""
        s = self._entries[i]
        is_torch = isinstance(s, torch.Tensor)
        key = (s.dtype, s.device) if is_torch else None
        if key not in self._reversals:
            index, sign = _word_reversal(self._dimension, self._degree, self._scalar_term)
            if is_torch:
                # Normal tensors, so that autograd can use them after a query in inference mode.
                with torch.inference_mode(False):
                    index = torch.from_numpy(index).to(s.device)
                    sign = torch.from_numpy(sign).to(s.device, s.dtype)
            self._reversals[key] = index, sign
        return _reorder(s, *self._reversals[key])

    def _interval_from_entries(self, si: int, ei: int):
        return self._sig_combine_fn(
            self._inverse(si), self._entries[ei], self._dimension, self._degree)

    def push(self, point: Union[np.ndarray, torch.Tensor]) -> None:
        """
        Append a single point (or batch of points, one per tracked path) and update
        the cumulative signature.

        :param point: Shape ``(..., dimension)``. The leading batch dimensions are
            either empty (single-path stream) or match the batch shape locked in by
            the first push.
        :type point: numpy.ndarray | torch.Tensor
        """
        super().push(point)

    def push_batch(self, points: Union[np.ndarray, torch.Tensor]) -> None:
        """
        Append multiple points to the stream and store one checkpoint, at the last
        point. Computes the batch signature in a single batched call rather than
        per-point sequential joins.

        :param points: Shape ``(..., n_points, dimension)``. The leading batch
            dimensions are either empty (single-path stream) or match the batch
            shape locked in by the first push.
        :type points: numpy.ndarray | torch.Tensor
        """
        super().push_batch(points)

    def pop_front(self) -> None:
        """Remove the oldest cumulative signature from the stream."""
        super().pop_front()

    def sig(self, start: int, end: int) -> Union[np.ndarray, torch.Tensor]:
        """
        Query the signature over an interval via Chen's identity.

        :param start: Start checkpoint index (absolute, inclusive).
        :type start: int
        :param end: End checkpoint index (absolute, inclusive).
        :type end: int
        :return: The signature of shape ``(..., sig_length)`` of the path between
            the two checkpoints.
        :rtype: numpy.ndarray | torch.Tensor
        """
        return super().sig(start, end)

    def sig_batch(self, intervals: List[Tuple[int, int]]) -> Union[np.ndarray, torch.Tensor]:
        """
        Query signatures over multiple intervals at once.

        :param intervals: List of ``(start, end)`` pairs.
        :type intervals: list[tuple[int, int]]
        :return: Stacked signatures of shape ``(K, ..., sig_length)``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        return super().sig_batch(intervals)

    def sig_all(self) -> Union[np.ndarray, torch.Tensor]:
        """
        Return the cumulative signatures at all retained checkpoints.

        :return: Stacked signatures of shape ``(n, ..., sig_length)``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        return super().sig_all()


class BranchedSigStream(SigStream):
    """
    A stateful stream of cumulative branched signatures with push/pop operations
    and interval queries via the branched Chen identity.

    Supports numpy arrays, torch tensors (with autograd via ``pysiglib.torch_api``),
    and JAX arrays (via ``pysiglib.jax_api``). The batch shape is inferred from
    the first ``push`` / ``push_batch`` call and must stay the same.

    Each ``push`` stores one checkpoint. Each non-empty ``push_batch`` stores
    its endpoint. If the stream is empty, it also stores the first point when
    the batch contains more than one point. Query indices refer to these
    checkpoints. The lift uses piecewise linear path segments without correction
    terms.

    Call ``prepare_branched_sig(dimension, degree, planar=planar)`` before use.

    :param dimension: Dimension of the underlying path.
    :type dimension: int
    :param degree: Maximum order (number of nodes).
    :type degree: int
    :param planar: If True, use the planar MKW ordered forest basis.
        If False (default), use the non-planar BCK rooted tree basis.
    :type planar: bool
    :param scalar_term: If True, include the leading constant 1.
        If False (default), omit this term.
    :type scalar_term: bool
    :param n_jobs: Number of threads for internal branched signature operations.
        ``-1`` uses all available threads.
    :type n_jobs: int

    Example::

        import numpy as np
        import pysiglib

        pysiglib.prepare_branched_sig(2, 3)
        stream = pysiglib.BranchedSigStream(2, 3)
        path = np.random.randn(20, 2)
        for point in path:
            stream.push(point)
        result = stream.sig(5, 15)
    """

    def __init__(self, dimension: int, degree: int,
                 *,
                 planar: bool = False, scalar_term: bool = False, n_jobs: int = 1,
                 _branched_sig=None, _branched_sig_combine=None):
        check_type(planar, "planar", bool)
        raw_sig = _branched_sig or branched_sig
        raw_combine = _branched_sig_combine or branched_sig_combine
        sig_fn = lambda path, deg, **kwargs: raw_sig(path, deg, planar=planar, **kwargs)
        combine_fn = lambda s1, s2, dim, deg, **kwargs: raw_combine(
            s1, s2, dim, deg, planar=planar, **kwargs)
        length_fn = lambda dim, deg, **kwargs: branched_sig_length(
            dim, deg, planar=planar, **kwargs)

        def join_fn(s, displacement, dim, deg, *, prepend=False, n_jobs=1):
            zero = _make_zero(dim, displacement.shape[:-1], displacement)
            segment = _cat_time(_expand_time(zero), _expand_time(displacement))
            segment_sig = sig_fn(segment, deg, scalar_term=scalar_term, n_jobs=n_jobs)
            if prepend:
                return combine_fn(segment_sig, s, dim, deg, n_jobs=n_jobs)
            return combine_fn(s, segment_sig, dim, deg, n_jobs=n_jobs)

        super().__init__(dimension, degree, scalar_term=scalar_term, n_jobs=n_jobs,
                         _sig_join=join_fn, _sig_combine=combine_fn, _sig=sig_fn,
                         _sig_length=length_fn, _use_sig_method=False)
        self._inv_entries = []  # cumulative inverse sigs at each checkpoint

    def _init_first_point(self, batch, point):
        super()._init_first_point(batch, point)
        self._inv_entries.append(self._entries[0])

    def _push_displacement(self, displacement):
        super()._push_displacement(displacement)
        self._inv_entries.append(self._sig_join_fn(
            self._inv_entries[-1], -displacement, self._dimension, self._degree, prepend=True))

    def _push_batch_path(self, batch_path):
        super()._push_batch_path(batch_path)
        batch_sig_rev = self._sig_fn(_flip_time(batch_path), self._degree)
        self._inv_entries.append(self._sig_combine_fn(
            batch_sig_rev, self._inv_entries[-1], self._dimension, self._degree))

    def _pop_front_extra(self):
        self._inv_entries.pop(0)

    def _inverse(self, i: int):
        return self._inv_entries[i]


class BranchedLogSigStream(BranchedSigStream):
    """
    A stateful stream of branched log signatures with push/pop operations and
    interval queries. Cumulative branched signatures and their inverses are
    stored; query results are converted to branched log signatures.

    Supports numpy arrays, torch tensors (with autograd via ``pysiglib.torch_api``),
    and JAX arrays (via ``pysiglib.jax_api``). The batch shape is inferred from
    the first ``push`` / ``push_batch`` call and must stay the same.

    Each ``push`` stores one checkpoint. Each non-empty ``push_batch`` stores
    its endpoint. If the stream is empty, it also stores the first point when
    the batch contains more than one point. Query indices refer to these
    checkpoints. The lift uses piecewise linear segments without corrections.

    Call ``prepare_branched_log_sig(dimension, degree, method, planar=planar)``
    before use. This also prepares the branched-signature cache.

    :param dimension: Dimension of the underlying path.
    :type dimension: int
    :param degree: Maximum order (number of nodes).
    :type degree: int
    :param planar: If True, use the planar MKW basis. If False (default),
        use the non-planar BCK basis.
    :type planar: bool
    :param scalar_term: If True, method 0 includes the leading scalar zero.
        Methods 1 and 2 are scalar-free.
    :type scalar_term: bool
    :param method: Conversion method (0, 1, or 2). Method 0 returns expanded
        coordinates. Methods 1 and 2 return compressed MKW coordinates and
        require ``planar=True``. Defaults to 0 for non-planar streams and 1
        for planar streams. Method 3 requires path-based BCH computation and
        is not available for interval queries.
    :type method: int | None
    :param n_jobs: Number of threads for internal operations.
        ``-1`` uses all available threads.
    :type n_jobs: int

    Example::

        import numpy as np
        import pysiglib

        pysiglib.prepare_branched_log_sig(2, 3, 0)
        stream = pysiglib.BranchedLogSigStream(2, 3)
        for point in np.random.randn(20, 2):
            stream.push(point)
        result = stream.sig(5, 15)
    """

    def __init__(self, dimension: int, degree: int,
                 *,
                 planar: bool = False, scalar_term: bool = False,
                 method: Optional[int] = None, n_jobs: int = 1,
                 _branched_sig=None, _branched_sig_combine=None,
                 _branched_sig_to_log_sig=None):
        method = _resolve_branched_log_sig_method(method, planar)
        if method == 3:
            raise ValueError(
                "BranchedLogSigStream supports method=0, 1 or 2. "
                "Method 3 requires path-based BCH computation; "
                "use method=2 for the same coordinate basis.")
        super().__init__(dimension, degree, planar=planar, scalar_term=scalar_term,
                         n_jobs=n_jobs, _branched_sig=_branched_sig,
                         _branched_sig_combine=_branched_sig_combine)
        raw_convert = _branched_sig_to_log_sig or branched_sig_to_log_sig
        self._to_log_sig_fn = lambda s: raw_convert(
            s, dimension, degree, planar=planar, method=method, n_jobs=n_jobs)

    def sig(self, start: int, end: int) -> Union[np.ndarray, torch.Tensor]:
        """
        Query the branched log signature between two checkpoints.

        :param start: Start checkpoint index (absolute, inclusive).
        :type start: int
        :param end: End checkpoint index (absolute, inclusive).
        :type end: int
        :return: Branched log signature of shape ``(..., length)``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        return self._to_log_sig_fn(super().sig(start, end))

    def sig_all(self) -> Union[np.ndarray, torch.Tensor]:
        """
        Return cumulative branched log signatures at all retained checkpoints.

        :return: Array of shape ``(n, ..., length)``. Each entry starts at the
            original first point, including after ``pop_front``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        return self._to_log_sig_fn(super().sig_all())


class LogSigStream(_CumulativeStream):
    """
    A stateful stream that maintains precomputed cumulative log-signatures over a growing
    path, supporting efficient push/pop operations and O(1) arbitrary interval queries.

    The stream stores cumulative log-signatures at checkpoints. Any interval log-signature
    is computed via BCH: ``L(a, b) = BCH(-L(0, a), L(0, b))``, since the inverse of a
    log-signature is its negation.

    Each ``push`` stores one checkpoint. Each non-empty ``push_batch`` stores
    its endpoint. If the stream is empty, it also stores the first point when
    the batch contains more than one point. Query indices refer to these
    checkpoints. For the log-signature of every prefix of a known path, use
    :func:`log_sig` with ``stream=True``.

    Supports numpy arrays, torch tensors (with autograd via ``pysiglib.torch_api``),
    and JAX arrays (via ``pysiglib.jax_api``). Accepts a single path or a batch of
    independent paths - the batch shape is inferred from the first ``push`` /
    ``push_batch`` call and locked in for the rest of the stream's lifetime.

    .. note::

        The operations of this class require a call to
        ``pysiglib.prepare_log_sig(dimension, degree, method=3)``.

    :param dimension: Dimension of the underlying space, :math:`d`.
    :type dimension: int
    :param degree: Truncation level of the log-signature, :math:`N`.
    :type degree: int
    :param method: Method to use for internal log-signature computation
        (``2`` or ``3``). Method ``2`` uses the Lyndon bracket basis via the
        signature-to-log-signature projection; method ``3`` computes log-sigs
        directly from the path via BCH.
    :type method: int
    :param sig_method: Signature algorithm for ``push_batch`` with ``method=2``:
        ``"auto"`` (default), ``"horner"``, or ``"ps"`` (prefix-suffix
        factorisation). Ignored for method ``3``. Single-point updates use ``log_sig_join``.
    :type sig_method: str
    :param ps_split: Optional maximum degree of a prefix in the prefix-suffix
        algorithm for ``sig_method="ps"``.
        See :func:`sig`. ``None`` selects the split automatically. Ignored for method ``3``.
    :type ps_split: int | None
    :param n_jobs: Number of threads to run in parallel in internal ``log_sig``,
        ``log_sig_join`` and ``log_sig_combine`` calls. ``-1`` uses all
        available threads; for ``n_jobs < -1``, ``max_threads + 1 + n_jobs``
        threads are used.
    :type n_jobs: int

    Example::

        import pysiglib
        import numpy as np

        pysiglib.prepare_log_sig(3, 4, method=2)
        pysiglib.prepare_log_sig(3, 4, method=3)

        # Single path, one checkpoint per point
        stream = pysiglib.LogSigStream(dimension=3, degree=4)
        path = np.random.randn(50, 3)
        for point in path:
            stream.push(point)
        ls = stream.sig(10, 30)  # log-signature of path[10:31], shape (log_sig_length,)

        # Batch of 8 independent paths, one checkpoint per chunk of 10 points
        stream = pysiglib.LogSigStream(dimension=3, degree=4)
        paths = np.random.randn(8, 50, 3)
        stream.push(paths[:, 0])
        for i in range(0, 50, 10):
            stream.push_batch(paths[:, max(i, 1):i + 10])
        ls = stream.sig(1, 3)  # log-signature of paths[:, 9:30], shape (8, log_sig_length)
    """

    def __init__(self, dimension: int, degree: int,
                 *,
                 method: int = 2, sig_method="auto", ps_split=None, n_jobs: int = 1,
                 _log_sig_join=None, _log_sig_combine=None, _log_sig=None):
        if method not in (2, 3):
            raise ValueError(
                f"LogSigStream requires method=2 or method=3 (Lyndon basis); "
                f"got method={method}. Method 1 uses the Hall basis which is "
                f"incompatible with log_sig_combine/log_sig_join.")
        check_n_jobs(n_jobs)
        if method != 3:
            _check_sig_method(sig_method, ps_split, degree)
        super().__init__(dimension, degree)
        self._ls_len = log_sig_length(dimension, degree)
        raw_log_sig = _log_sig or log_sig
        raw_log_sig_join = _log_sig_join or log_sig_join
        raw_log_sig_combine = _log_sig_combine or log_sig_combine
        sig_options = {} if method == 3 else dict(sig_method=sig_method, ps_split=ps_split)
        self._log_sig_fn = lambda path, deg: raw_log_sig(
            path, deg, method=method, n_jobs=n_jobs, **sig_options)
        self._log_sig_combine_fn = lambda s1, s2, dim, deg: raw_log_sig_combine(
            s1, s2, dim, deg, n_jobs=n_jobs)
        self._log_sig_join_fn = lambda ls, disp, dim, deg: raw_log_sig_join(
            ls, disp, dim, deg, n_jobs=n_jobs)

    def _init_first_point(self, batch, point):
        self._entries.append(_make_zero(self._ls_len, batch, point))

    def _push_displacement(self, displacement):
        new_ls = self._log_sig_join_fn(
            self._entries[-1], displacement, self._dimension, self._degree)
        self._entries.append(new_ls)

    def _push_batch_path(self, batch_path):
        batch_ls = self._log_sig_fn(batch_path, self._degree)
        new_cumulative = self._log_sig_combine_fn(
            self._entries[-1], batch_ls, self._dimension, self._degree)
        self._entries.append(new_cumulative)

    def _interval_from_entries(self, si: int, ei: int):
        return self._log_sig_combine_fn(
            -self._entries[si], self._entries[ei], self._dimension, self._degree)

    def push(self, point: Union[np.ndarray, torch.Tensor]) -> None:
        """
        Append a single point (or batch of points, one per tracked path) and update
        the cumulative log-signature.

        :param point: Shape ``(..., dimension)``.
        :type point: numpy.ndarray | torch.Tensor
        """
        super().push(point)

    def push_batch(self, points: Union[np.ndarray, torch.Tensor]) -> None:
        """
        Append multiple points to the stream and store one checkpoint, at the last
        point. Computes the batch log-signature in a single batched call rather than
        per-point sequential joins.

        :param points: Shape ``(..., n_points, dimension)``.
        :type points: numpy.ndarray | torch.Tensor
        """
        super().push_batch(points)

    def pop_front(self) -> None:
        """Remove the oldest cumulative log-signature from the stream."""
        super().pop_front()

    def sig(self, start: int, end: int) -> Union[np.ndarray, torch.Tensor]:
        """
        Query the log-signature over an interval via BCH.

        :param start: Start checkpoint index (absolute, inclusive).
        :type start: int
        :param end: End checkpoint index (absolute, inclusive).
        :type end: int
        :return: The log-signature of shape ``(..., log_sig_length)`` of the path
            between the two checkpoints.
        :rtype: numpy.ndarray | torch.Tensor
        """
        return super().sig(start, end)

    def sig_batch(self, intervals: List[Tuple[int, int]]) -> Union[np.ndarray, torch.Tensor]:
        """
        Query log-signatures over multiple intervals at once.

        :param intervals: List of ``(start, end)`` pairs.
        :type intervals: list[tuple[int, int]]
        :return: Stacked log-signatures of shape ``(K, ..., log_sig_length)``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        return super().sig_batch(intervals)

    def sig_all(self) -> Union[np.ndarray, torch.Tensor]:
        """
        Return the cumulative log-signatures at all retained checkpoints.

        :return: Stacked log-signatures of shape ``(n, ..., log_sig_length)``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        return super().sig_all()
