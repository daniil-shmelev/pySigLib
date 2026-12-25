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

from ._cumulative import (
    SigStream as _SigStream,
    LogSigStream as _LogSigStream,
    BranchedSigStream as _BranchedSigStream,
    BranchedLogSigStream as _BranchedLogSigStream,
)
from ._window import (
    SigWindowStream as _SigWindowStream,
    LogSigWindowStream as _LogSigWindowStream,
    BranchedSigWindowStream as _BranchedSigWindowStream,
    BranchedLogSigWindowStream as _BranchedLogSigWindowStream,
)


def _make_backend_streams(
    *,
    sig,
    sig_join,
    sig_combine,
    log_sig,
    log_sig_join,
    log_sig_combine,
    branched_sig,
    branched_sig_combine,
    branched_sig_to_log_sig,
    branched_log_sig,
    module: str,
):
    """Build the 8 stream classes bound to a backend's differentiable ops."""

    class SigStream(_SigStream):
        __doc__ = _SigStream.__doc__

        def __init__(self, dimension: int, degree: int, *, scalar_term: bool = False,
                     method="auto", ps_split=None, n_jobs: int = 1):
            super().__init__(dimension, degree, scalar_term=scalar_term, n_jobs=n_jobs,
                             method=method, ps_split=ps_split,
                             _sig_join=sig_join, _sig_combine=sig_combine, _sig=sig)

    class LogSigStream(_LogSigStream):
        __doc__ = _LogSigStream.__doc__

        def __init__(self, dimension: int, degree: int, *, method: int = 2,
                     sig_method="auto", ps_split=None, n_jobs: int = 1):
            super().__init__(dimension, degree, method=method, n_jobs=n_jobs,
                             sig_method=sig_method, ps_split=ps_split,
                             _log_sig_join=log_sig_join, _log_sig_combine=log_sig_combine,
                             _log_sig=log_sig)

    class SigWindowStream(_SigWindowStream):
        __doc__ = _SigWindowStream.__doc__

        def __init__(self, dimension: int, degree: int, window_size: int,
                     *,
                     stride: int = 1, scalar_term: bool = False,
                     method="auto", ps_split=None, n_jobs: int = 1):
            super().__init__(dimension, degree, window_size, stride=stride,
                             scalar_term=scalar_term, n_jobs=n_jobs,
                             method=method, ps_split=ps_split, _sig=sig)

    class LogSigWindowStream(_LogSigWindowStream):
        __doc__ = _LogSigWindowStream.__doc__

        def __init__(self, dimension: int, degree: int, window_size: int,
                     *,
                     stride: int = 1, method: int = 2,
                     sig_method="auto", ps_split=None, n_jobs: int = 1):
            super().__init__(dimension, degree, window_size, stride=stride,
                             method=method, n_jobs=n_jobs,
                             sig_method=sig_method, ps_split=ps_split, _log_sig=log_sig)

    class BranchedSigStream(_BranchedSigStream):
        __doc__ = _BranchedSigStream.__doc__

        def __init__(self, dimension: int, degree: int,
                     *,
                     planar: bool = False, scalar_term: bool = False, n_jobs: int = 1):
            super().__init__(dimension, degree, planar=planar, scalar_term=scalar_term,
                             n_jobs=n_jobs, _branched_sig=branched_sig,
                             _branched_sig_combine=branched_sig_combine)

    class BranchedSigWindowStream(_BranchedSigWindowStream):
        __doc__ = _BranchedSigWindowStream.__doc__

        def __init__(self, dimension: int, degree: int, window_size: int,
                     *,
                     stride: int = 1, planar: bool = False, scalar_term: bool = False,
                     n_jobs: int = 1):
            super().__init__(dimension, degree, window_size, stride=stride, planar=planar,
                             scalar_term=scalar_term, n_jobs=n_jobs, _branched_sig=branched_sig)

    class BranchedLogSigStream(_BranchedLogSigStream):
        __doc__ = _BranchedLogSigStream.__doc__

        def __init__(self, dimension: int, degree: int,
                     *,
                     planar: bool = False, scalar_term: bool = False,
                     method=None, n_jobs: int = 1):
            super().__init__(dimension, degree, planar=planar, scalar_term=scalar_term,
                             method=method, n_jobs=n_jobs, _branched_sig=branched_sig,
                             _branched_sig_combine=branched_sig_combine,
                             _branched_sig_to_log_sig=branched_sig_to_log_sig)

    class BranchedLogSigWindowStream(_BranchedLogSigWindowStream):
        __doc__ = _BranchedLogSigWindowStream.__doc__

        def __init__(self, dimension: int, degree: int, window_size: int,
                     *,
                     stride: int = 1, planar: bool = False, scalar_term: bool = False,
                     method=None, n_jobs: int = 1):
            super().__init__(dimension, degree, window_size, stride=stride, planar=planar,
                             scalar_term=scalar_term, method=method, n_jobs=n_jobs,
                             _branched_log_sig=branched_log_sig)

    classes = (
        SigStream,
        LogSigStream,
        SigWindowStream,
        LogSigWindowStream,
        BranchedSigStream,
        BranchedSigWindowStream,
        BranchedLogSigStream,
        BranchedLogSigWindowStream,
    )
    for cls in classes:
        cls.__module__ = module
        cls.__qualname__ = cls.__name__
    return classes
