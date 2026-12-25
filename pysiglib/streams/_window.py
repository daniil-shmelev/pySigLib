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

from typing import Union, Optional
import numpy as np
import torch

from .._core.param_checks import check_pos, check_type, check_n_jobs
from ..sig.sig import sig, _check_sig_method
from ..log_sig.log_sig import log_sig
from ..branched.branched_sig import branched_sig, branched_sig_length
from ..branched.branched_log_sig import branched_log_sig, _resolve_branched_log_sig_method
from ._utils import (
    _is_jax,
    _jnp,
    _stack,
    _validate_push_point,
    _validate_push_batch,
    _cat_time,
)


class _WindowStream:
    """Base class for windowed stream classes. Buffers points (along the time axis)
    and computes each window's (log-)signature directly from the path slice.
    Supports arbitrary leading batch dimensions; batch shape is locked in on first push.
    """

    def __init__(self, sig_fn, dimension: int, degree: int, window_size: int, stride: int):
        self._sig_fn = sig_fn
        self._dimension = dimension
        self._degree = degree
        self._window_size = window_size
        self._stride = stride
        self._pending = []   # unbatched points awaiting consolidation
        self._buffer = None  # consolidated array of points, shape (..., buf_len, dim)
        self._buf_len = 0
        # Set when `stride > window_size` creates a gap between windows
        # wider than the buffer currently holds; counts points to drop.
        self._skip_next = 0
        self._windows = []
        self._next_window_end = window_size - 1
        self._batch_shape = None

    def push(self, point: Union[np.ndarray, torch.Tensor]) -> None:
        """
        Append a single point (or batch of points). If a new window is completed,
        its (log-)signature is computed and stored.

        :param point: Shape ``(..., dimension)``.
        :type point: numpy.ndarray | torch.Tensor
        """
        batch = _validate_push_point(point, self._dimension, self._batch_shape)
        if self._batch_shape is None:
            self._batch_shape = batch
        if self._skip_next > 0:
            self._skip_next -= 1
            return
        self._pending.append(point)
        self._buf_len += 1
        self._emit_windows()

    def push_batch(self, points: Union[np.ndarray, torch.Tensor]) -> None:
        """
        Append multiple points, emitting windows as they become complete.

        :param points: Shape ``(..., n_points, dimension)``.
        :type points: numpy.ndarray | torch.Tensor
        """
        batch, n_points = _validate_push_batch(points, self._dimension, self._batch_shape)
        if n_points == 0:
            return
        if self._batch_shape is None:
            self._batch_shape = batch
        if self._skip_next > 0:
            skip_count = min(self._skip_next, n_points)
            self._skip_next -= skip_count
            points = points[..., skip_count:, :]
            n_points -= skip_count
            if n_points == 0:
                return
        self._flush_pending()
        if self._buffer is None:
            self._buffer = points
        else:
            self._buffer = _cat_time(self._buffer, points)
        self._buf_len += n_points
        self._emit_windows()

    def _flush_pending(self):
        """Consolidate pending single-point pushes into the buffer."""
        if not self._pending:
            return
        first = self._pending[0]
        if isinstance(first, torch.Tensor):
            batch = torch.stack(self._pending, dim=-2)
        elif _is_jax(first):
            batch = _jnp().stack(self._pending, axis=-2)
        else:
            batch = np.stack(self._pending, axis=-2)
        if self._buffer is None:
            self._buffer = batch
        else:
            self._buffer = _cat_time(self._buffer, batch)
        self._pending.clear()

    def _emit_windows(self):
        self._flush_pending()
        if self._buffer is None:
            return
        while self._buf_len - 1 >= self._next_window_end:
            w_start = self._next_window_end - self._window_size + 1
            w_end = self._next_window_end + 1
            window_path = self._buffer[..., w_start:w_end, :]
            self._windows.append(self._sig_fn(window_path, self._degree))
            self._next_window_end += self._stride

        # When `stride > window_size`, `earliest_needed` can exceed `_buf_len`;
        # drop the whole buffer and defer the remainder to `_skip_next`.
        earliest_needed = self._next_window_end - self._window_size + 1
        if earliest_needed > 0:
            if earliest_needed > self._buf_len:
                self._skip_next += earliest_needed - self._buf_len
                trim = self._buf_len
            else:
                trim = earliest_needed
            self._buffer = self._buffer[..., trim:, :]
            self._buf_len -= trim
            self._next_window_end -= earliest_needed

    def sig(self) -> Union[np.ndarray, torch.Tensor]:
        """
        Return the stacked (log-)signatures of all complete windows.

        :return: Array of shape ``(num_windows, ..., sig_length)``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        if not self._windows:
            raise ValueError("No complete windows yet")
        return _stack(self._windows, self._windows[0])

    @property
    def num_windows(self) -> int:
        """Number of complete windows emitted so far."""
        return len(self._windows)

    @property
    def batch_shape(self) -> Union[tuple, None]:
        """Batch shape locked in by the first push, or ``None`` if nothing has been pushed."""
        return self._batch_shape


class SigWindowStream(_WindowStream):
    """
    A fixed-width sliding window over a stream of incoming points that emits
    windowed signatures. A new window is emitted every ``stride`` points once
    enough points have been accumulated to fill the window.

    Accepts a single path or a batch of independent paths - the batch shape is
    inferred from the first ``push`` / ``push_batch`` call. Windows are extracted
    along the time axis only; each batch element is windowed independently.

    :param dimension: Dimension of the underlying space, :math:`d`.
    :type dimension: int
    :param degree: Truncation level of the signature, :math:`N`.
    :type degree: int
    :param window_size: Number of points per window.
    :type window_size: int
    :param stride: Number of points between successive window starts. Default 1.
    :type stride: int
    :param scalar_term: If True, each emitted window signature includes the leading
        constant 1. If False (default), the leading element is stripped.
    :type scalar_term: bool
    :param method: Per-window signature algorithm: ``"auto"`` (default),
        ``"horner"``, or ``"ps"`` (prefix-suffix factorisation).
    :type method: str
    :param ps_split: Optional maximum degree of a prefix in the prefix-suffix
        algorithm for ``method="ps"``.
        See :func:`sig`. ``None`` selects the split automatically.
    :type ps_split: int | None
    :param n_jobs: Number of threads to run in parallel in the internal per-window
        ``sig`` calls. ``-1`` uses all available threads.
    :type n_jobs: int

    Example::

        import pysiglib
        import numpy as np

        ws = pysiglib.SigWindowStream(dimension=3, degree=4, window_size=20, stride=5)

        # Single path
        path = np.random.randn(100, 3)
        ws.push_batch(path)
        window_sigs = ws.sig()  # shape (num_windows, sig_length)

        # Batch of 8 independent paths
        ws = pysiglib.SigWindowStream(dimension=3, degree=4, window_size=20, stride=5)
        paths = np.random.randn(8, 100, 3)
        ws.push_batch(paths)
        window_sigs = ws.sig()  # shape (num_windows, 8, sig_length)
    """

    def __init__(self, dimension: int, degree: int, window_size: int,
                 *,
                 stride: int = 1, scalar_term: bool = False,
                 method="auto", ps_split=None, n_jobs: int = 1, _sig=None):
        check_type(window_size, "window_size", int)
        check_type(stride, "stride", int)
        check_pos(window_size, "window_size")
        check_pos(stride, "stride")
        check_n_jobs(n_jobs)
        _check_sig_method(method, ps_split, degree)
        raw_sig = _sig or sig
        sig_options = dict(method=method, ps_split=ps_split)
        sig_fn = lambda path, deg: raw_sig(
            path, deg, scalar_term=scalar_term, n_jobs=n_jobs, **sig_options)
        super().__init__(sig_fn, dimension, degree, window_size, stride)


class BranchedSigWindowStream(_WindowStream):
    """
    A fixed-width sliding window that emits branched signatures every ``stride``
    points once a complete window is available.

    Supports numpy arrays, torch tensors (with autograd via ``pysiglib.torch_api``),
    and JAX arrays (via ``pysiglib.jax_api``). The batch shape is inferred from
    the first ``push`` / ``push_batch`` call. Each batch item is windowed
    independently along the time axis. The lift uses piecewise linear path
    segments without correction terms.

    Call ``prepare_branched_sig(dimension, degree, planar=planar)`` before use.

    :param dimension: Dimension of the underlying path.
    :type dimension: int
    :param degree: Maximum order (number of nodes).
    :type degree: int
    :param window_size: Number of points per window.
    :type window_size: int
    :param stride: Number of points between successive window starts. Default 1.
    :type stride: int
    :param planar: If True, use the planar MKW ordered forest basis.
        If False (default), use the non-planar BCK rooted tree basis.
    :type planar: bool
    :param scalar_term: If True, include the leading constant 1 in each window.
        If False (default), omit this term.
    :type scalar_term: bool
    :param n_jobs: Number of threads for internal branched signature operations.
        ``-1`` uses all available threads.
    :type n_jobs: int

    Example::

        import numpy as np
        import pysiglib

        pysiglib.prepare_branched_sig(2, 3)
        stream = pysiglib.BranchedSigWindowStream(2, 3, window_size=10, stride=5)
        stream.push_batch(np.random.randn(4, 50, 2))
        result = stream.sig()  # shape (num_windows, 4, branched_sig_length)
    """

    def __init__(self, dimension: int, degree: int, window_size: int,
                 *,
                 stride: int = 1, planar: bool = False, scalar_term: bool = False,
                 n_jobs: int = 1, _branched_sig=None):
        check_type(window_size, "window_size", int)
        check_type(stride, "stride", int)
        check_type(planar, "planar", bool)
        check_pos(window_size, "window_size")
        check_pos(stride, "stride")
        check_n_jobs(n_jobs)
        branched_sig_length(dimension, degree, planar=planar, scalar_term=scalar_term)
        raw_sig = _branched_sig or branched_sig
        sig_fn = lambda path, deg: raw_sig(
            path, deg, planar=planar, scalar_term=scalar_term, n_jobs=n_jobs)
        super().__init__(sig_fn, dimension, degree, window_size, stride)


class BranchedLogSigWindowStream(_WindowStream):
    """
    A fixed-width sliding window that emits branched log signatures every
    ``stride`` points once a complete window is available.

    Supports numpy arrays, torch tensors (with autograd via ``pysiglib.torch_api``),
    and JAX arrays (via ``pysiglib.jax_api``). The batch shape is inferred from
    the first ``push`` / ``push_batch`` call. Each batch item is windowed
    independently along the time axis. The lift uses piecewise linear segments
    without corrections.

    Call ``prepare_branched_log_sig(dimension, degree, method, planar=planar)``
    before use.

    :param dimension: Dimension of the underlying path.
    :type dimension: int
    :param degree: Maximum order (number of nodes).
    :type degree: int
    :param window_size: Number of points per window.
    :type window_size: int
    :param stride: Number of points between successive window starts. Default 1.
    :type stride: int
    :param planar: If True, use the planar MKW basis. If False (default),
        use the non-planar BCK basis.
    :type planar: bool
    :param scalar_term: If True, method 0 includes the leading scalar zero.
        Methods 1, 2, and 3 are scalar-free.
    :type scalar_term: bool
    :param method: Computation method (0, 1, 2, or 3). Method 0 returns expanded
        coordinates. Methods 1, 2, and 3 return compressed MKW coordinates and
        require ``planar=True``. Method 3 uses direct BCH updates. Defaults
        to 0 for non-planar streams and 1 for planar streams.
    :type method: int | None
    :param n_jobs: Number of threads for internal operations.
        ``-1`` uses all available threads.
    :type n_jobs: int

    Example::

        import numpy as np
        import pysiglib

        pysiglib.prepare_branched_log_sig(2, 3, 0)
        stream = pysiglib.BranchedLogSigWindowStream(2, 3, window_size=10, stride=5)
        stream.push_batch(np.random.randn(4, 50, 2))
        result = stream.sig()
    """

    def __init__(self, dimension: int, degree: int, window_size: int,
                 *,
                 stride: int = 1, planar: bool = False, scalar_term: bool = False,
                 method: Optional[int] = None, n_jobs: int = 1, _branched_log_sig=None):
        check_type(window_size, "window_size", int)
        check_type(stride, "stride", int)
        check_pos(window_size, "window_size")
        check_pos(stride, "stride")
        check_n_jobs(n_jobs)
        method = _resolve_branched_log_sig_method(method, planar)
        branched_sig_length(dimension, degree, planar=planar, scalar_term=scalar_term)
        raw_log_sig = _branched_log_sig or branched_log_sig
        sig_fn = lambda path, deg: raw_log_sig(
            path, deg, planar=planar, scalar_term=scalar_term, method=method, n_jobs=n_jobs)
        super().__init__(sig_fn, dimension, degree, window_size, stride)


class LogSigWindowStream(_WindowStream):
    """
    A fixed-width sliding window over a stream of incoming points that emits
    windowed log-signatures. A new window is emitted every ``stride`` points once
    enough points have been accumulated to fill the window.

    Accepts a single path or a batch of independent paths - the batch shape is
    inferred from the first ``push`` / ``push_batch`` call.

    .. note::

        Prepare the selected method before use. The default method 2 requires
        ``prepare_log_sig(dimension, degree, method=2)``.

    :param dimension: Dimension of the underlying space, :math:`d`.
    :type dimension: int
    :param degree: Truncation level of the log-signature, :math:`N`.
    :type degree: int
    :param window_size: Number of points per window.
    :type window_size: int
    :param stride: Number of points between successive window starts. Default 1.
    :type stride: int
    :param method: Method used for per-window log-signature computation. See :func:`log_sig`.
    :type method: int
    :param sig_method: Per-window signature algorithm for methods ``0``, ``1``
        and ``2``: ``"auto"`` (default), ``"horner"``, or ``"ps"``
        (prefix-suffix factorisation). Ignored for method ``3``.
    :type sig_method: str
    :param ps_split: Optional maximum degree of a prefix in the prefix-suffix
        algorithm for ``sig_method="ps"``.
        See :func:`sig`. ``None`` selects the split automatically. Ignored for method ``3``.
    :type ps_split: int | None
    :param n_jobs: Number of threads to run in parallel in the internal per-window
        ``log_sig`` calls. ``-1`` uses all available threads.
    :type n_jobs: int

    Example::

        import pysiglib
        import numpy as np

        pysiglib.prepare_log_sig(3, 4, method=2)
        ws = pysiglib.LogSigWindowStream(dimension=3, degree=4, window_size=20, stride=5)

        path = np.random.randn(100, 3)
        ws.push_batch(path)
        window_logsigs = ws.sig()  # shape (num_windows, log_sig_length)
    """

    def __init__(self, dimension: int, degree: int, window_size: int,
                 *,
                 stride: int = 1, method: int = 2,
                 sig_method="auto", ps_split=None, n_jobs: int = 1, _log_sig=None):
        check_type(window_size, "window_size", int)
        check_type(stride, "stride", int)
        check_pos(window_size, "window_size")
        check_pos(stride, "stride")
        check_n_jobs(n_jobs)
        if method != 3:
            _check_sig_method(sig_method, ps_split, degree)
        raw_log_sig = _log_sig or log_sig
        sig_options = {} if method == 3 else dict(sig_method=sig_method, ps_split=ps_split)
        sig_fn = lambda path, deg: raw_log_sig(path, deg, method=method, n_jobs=n_jobs, **sig_options)
        super().__init__(sig_fn, dimension, degree, window_size, stride)
