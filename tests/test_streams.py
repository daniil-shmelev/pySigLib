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

import numpy as np
import torch
import pytest
import pysiglib
from conftest import DEVICES, require_jax_ffi


# ---- Fixtures ----

@pytest.fixture(params=[3, 5])
def dimension(request):
    return request.param

@pytest.fixture(params=[2, 4])
def degree(request):
    return request.param

@pytest.fixture(params=[(), (4,), (2, 3)], ids=["single", "flat4", "2x3"])
def batch_shape(request):
    return request.param


# ---- SigStream tests (numpy) ----

class TestSigStream:
    def test_full_path_matches_sig(self, dimension, degree, batch_shape):
        """push_batch endpoint should match pysiglib.sig of the full path."""
        path = np.random.randn(*batch_shape, 20, dimension)
        stream = pysiglib.SigStream(dimension, degree)
        stream.push_batch(path)
        # push_batch stores [identity, endpoint] at indices [0, 1]
        stream_sig = stream.sig(0, 1)
        direct_sig = pysiglib.sig(path, degree)
        np.testing.assert_allclose(stream_sig, direct_sig, rtol=1e-3, atol=1e-10)

    def test_interval_via_push(self, dimension, degree, batch_shape):
        """Per-point push allows querying arbitrary sub-intervals."""
        path = np.random.randn(*batch_shape, 30, dimension)
        stream = pysiglib.SigStream(dimension, degree)
        for i in range(path.shape[-2]):
            stream.push(path[..., i, :])
        for start, end in [(5, 15), (0, 10), (10, 29)]:
            stream_sig = stream.sig(start, end)
            direct_sig = pysiglib.sig(path[..., start:end + 1, :], degree)
            np.testing.assert_allclose(stream_sig, direct_sig, rtol=1e-3, atol=1e-10)

    def test_multiple_batches(self, dimension, degree, batch_shape):
        """Multiple push_batch calls accumulate correctly."""
        path = np.random.randn(*batch_shape, 30, dimension)
        stream = pysiglib.SigStream(dimension, degree)
        stream.push_batch(path[..., :10, :])
        stream.push_batch(path[..., 10:20, :])
        stream.push_batch(path[..., 20:, :])
        # 4 cumulative sigs: identity + 3 batch endpoints
        assert stream.size == 4
        full_sig = stream.sig(0, 3)
        direct = pysiglib.sig(path, degree)
        np.testing.assert_allclose(full_sig, direct, rtol=1e-3, atol=1e-10)

    def test_sig_all(self, dimension, degree, batch_shape):
        """sig_all should return cumulative signatures at batch boundaries."""
        path = np.random.randn(*batch_shape, 10, dimension)
        stream = pysiglib.SigStream(dimension, degree)
        stream.push_batch(path)
        all_sigs = stream.sig_all()
        assert all_sigs.shape[0] == 2
        # First entry corresponds to a zero-length path: identity sig is all zeros
        # (scalar_term=False default; no leading 1 to check).
        np.testing.assert_allclose(all_sigs[0], 0.0, atol=1e-15)

    def test_pop_front(self, dimension, degree, batch_shape):
        """After pop_front, earlier indices are invalid but later queries still work."""
        np.random.seed(0)
        path = np.random.randn(*batch_shape, 20, dimension)
        stream = pysiglib.SigStream(dimension, degree)
        for i in range(path.shape[-2]):
            stream.push(path[..., i, :])
        stream.pop_front()
        stream.pop_front()
        assert stream.start_index == 2
        assert stream.size == 18
        sig_5_15 = stream.sig(5, 15)
        direct = pysiglib.sig(path[..., 5:16, :], degree)
        np.testing.assert_allclose(sig_5_15, direct, rtol=1e-3, atol=1e-10)

    def test_push_incremental_matches_batch(self, dimension, degree, batch_shape):
        """Per-point push and push_batch should give same endpoint signature."""
        path = np.random.randn(*batch_shape, 15, dimension)
        stream1 = pysiglib.SigStream(dimension, degree)
        stream1.push_batch(path)
        stream2 = pysiglib.SigStream(dimension, degree)
        for i in range(path.shape[-2]):
            stream2.push(path[..., i, :])
        # Compare full-path signature: batch stores at index 1, per-point at index 14
        np.testing.assert_allclose(stream1.sig(0, 1), stream2.sig(0, 14), rtol=1e-3, atol=1e-10)


# ---- LogSigStream tests (numpy) ----

class TestLogSigStream:
    def test_full_path_matches_log_sig(self, dimension, degree, batch_shape):
        """push_batch endpoint should match pysiglib.log_sig of the full path."""
        pysiglib.prepare_log_sig(dimension, degree, method=2)
        pysiglib.prepare_log_sig(dimension, degree, method=3)
        path = np.random.randn(*batch_shape, 20, dimension)
        stream = pysiglib.LogSigStream(dimension, degree)
        stream.push_batch(path)
        stream_ls = stream.sig(0, 1)
        direct_ls = pysiglib.log_sig(path, degree, method=2)
        np.testing.assert_allclose(stream_ls, direct_ls, rtol=1e-3, atol=1e-10)

    def test_interval_via_push(self, dimension, degree, batch_shape):
        """Per-point push allows querying arbitrary sub-intervals."""
        pysiglib.prepare_log_sig(dimension, degree, method=2)
        pysiglib.prepare_log_sig(dimension, degree, method=3)
        path = np.random.randn(*batch_shape, 30, dimension)
        stream = pysiglib.LogSigStream(dimension, degree)
        for i in range(path.shape[-2]):
            stream.push(path[..., i, :])
        for start, end in [(5, 15), (0, 10), (10, 29)]:
            stream_ls = stream.sig(start, end)
            direct_ls = pysiglib.log_sig(path[..., start:end + 1, :], degree, method=2)
            np.testing.assert_allclose(stream_ls, direct_ls, rtol=1e-3, atol=1e-10)

    def test_sig_all(self, dimension, degree, batch_shape):
        """sig_all should return cumulative log-signatures at batch boundaries."""
        pysiglib.prepare_log_sig(dimension, degree, method=2)
        pysiglib.prepare_log_sig(dimension, degree, method=3)
        path = np.random.randn(*batch_shape, 10, dimension)
        stream = pysiglib.LogSigStream(dimension, degree)
        stream.push_batch(path)
        all_ls = stream.sig_all()
        assert all_ls.shape[0] == 2
        np.testing.assert_allclose(all_ls[0], 0.0, atol=1e-15)

    def test_pop_front(self, dimension, degree, batch_shape):
        pysiglib.prepare_log_sig(dimension, degree, method=2)
        pysiglib.prepare_log_sig(dimension, degree, method=3)
        path = np.random.randn(*batch_shape, 20, dimension)
        stream = pysiglib.LogSigStream(dimension, degree)
        for i in range(path.shape[-2]):
            stream.push(path[..., i, :])
        stream.pop_front()
        stream.pop_front()
        ls_5_15 = stream.sig(5, 15)
        direct = pysiglib.log_sig(path[..., 5:16, :], degree, method=2)
        np.testing.assert_allclose(ls_5_15, direct, rtol=1e-3, atol=1e-10)


# ---- SigWindowStream tests ----

class TestSigWindowStream:
    def test_windows_match_direct(self, dimension, degree, batch_shape):
        """Each emitted window should match direct sig on the sub-path."""
        path = np.random.randn(*batch_shape, 50, dimension)
        window_size = 10
        stride = 5
        ws = pysiglib.SigWindowStream(dimension, degree, window_size=window_size, stride=stride)
        ws.push_batch(path)
        window_sigs = ws.sig()
        path_len = path.shape[-2]
        expected_n = (path_len - window_size) // stride + 1
        assert ws.num_windows == expected_n
        for i in range(ws.num_windows):
            w_start = i * stride
            w_end = w_start + window_size
            direct = pysiglib.sig(path[..., w_start:w_end, :], degree)
            np.testing.assert_allclose(window_sigs[i], direct, rtol=1e-3, atol=1e-10)

    def test_stride_1(self, dimension, degree, batch_shape):
        """stride=1 should produce a window starting at every point."""
        path = np.random.randn(*batch_shape, 15, dimension)
        window_size = 5
        ws = pysiglib.SigWindowStream(dimension, degree, window_size=window_size, stride=1)
        ws.push_batch(path)
        assert ws.num_windows == path.shape[-2] - window_size + 1


# ---- LogSigWindowStream tests ----

class TestLogSigWindowStream:
    def test_windows_match_direct(self, dimension, degree, batch_shape):
        """Each emitted window should match direct log_sig on the sub-path."""
        pysiglib.prepare_log_sig(dimension, degree, method=2)
        pysiglib.prepare_log_sig(dimension, degree, method=3)
        path = np.random.randn(*batch_shape, 50, dimension)
        window_size = 10
        stride = 5
        ws = pysiglib.LogSigWindowStream(dimension, degree, window_size=window_size, stride=stride)
        ws.push_batch(path)
        window_ls = ws.sig()
        path_len = path.shape[-2]
        expected_n = (path_len - window_size) // stride + 1
        assert ws.num_windows == expected_n
        for i in range(ws.num_windows):
            w_start = i * stride
            w_end = w_start + window_size
            direct = pysiglib.log_sig(path[..., w_start:w_end, :], degree, method=3)
            np.testing.assert_allclose(window_ls[i], direct, rtol=1e-8)


# ---- Torch tensor tests (no autograd - base API is forward-only) ----

class TestTorchTensors:
    def test_sig_stream_torch(self, batch_shape):
        """SigStream should work with torch tensors (forward-only)."""
        dim, deg = 3, 3
        path = torch.randn(*batch_shape, 15, dim, dtype=torch.float64)
        stream = pysiglib.SigStream(dim, deg)
        stream.push_batch(path)
        result = stream.sig(0, 1)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (*batch_shape, pysiglib.sig_length(dim, deg))

    def test_log_sig_stream_torch(self, batch_shape):
        """LogSigStream should work with torch tensors (forward-only)."""
        dim, deg = 3, 3
        pysiglib.prepare_log_sig(dim, deg, method=2)
        pysiglib.prepare_log_sig(dim, deg, method=3)
        path = torch.randn(*batch_shape, 15, dim, dtype=torch.float64)
        stream = pysiglib.LogSigStream(dim, deg)
        stream.push_batch(path)
        result = stream.sig(0, 1)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (*batch_shape, pysiglib.log_sig_length(dim, deg))


# ---- Torch autograd tests (via torch_api) ----

class TestTorchAutograd:
    def test_sig_stream_backward(self):
        """Gradients should flow through torch_api.SigStream (per-point push)."""
        from pysiglib.torch_api import SigStream
        dim, deg = 3, 3
        path = torch.randn(15, dim, dtype=torch.float64, requires_grad=True)
        stream = SigStream(dim, deg)
        for i in range(path.shape[0]):
            stream.push(path[i])
        result = stream.sig(0, 14)
        loss = result.sum()
        loss.backward()
        assert path.grad is not None
        assert not torch.all(path.grad == 0)

    def test_sig_stream_interval_backward(self):
        """Gradients should flow through interval queries."""
        from pysiglib.torch_api import SigStream
        dim, deg = 3, 3
        path = torch.randn(20, dim, dtype=torch.float64, requires_grad=True)
        stream = SigStream(dim, deg)
        for i in range(path.shape[0]):
            stream.push(path[i])
        result = stream.sig(5, 15)
        loss = result.sum()
        loss.backward()
        assert path.grad is not None

    def test_log_sig_stream_backward(self):
        """Gradients should flow through torch_api.LogSigStream (per-point push)."""
        from pysiglib.torch_api import LogSigStream
        dim, deg = 3, 3
        pysiglib.prepare_log_sig(dim, deg, method=2)
        pysiglib.prepare_log_sig(dim, deg, method=3)
        path = torch.randn(15, dim, dtype=torch.float64, requires_grad=True)
        stream = LogSigStream(dim, deg)
        for i in range(path.shape[0]):
            stream.push(path[i])
        result = stream.sig(0, 14)
        loss = result.sum()
        loss.backward()
        assert path.grad is not None
        assert not torch.all(path.grad == 0)


# ---- Batched-only behaviour (not covered by the parametrised tests) ----

class TestBatchShapeLocking:
    def test_push_then_mismatched_push(self):
        stream = pysiglib.SigStream(dimension=3, degree=3)
        stream.push(np.random.randn(4, 3))
        assert stream.batch_shape == (4,)
        with pytest.raises(ValueError, match="locked in"):
            stream.push(np.random.randn(5, 3))

    def test_push_batch_then_mismatched_push(self):
        stream = pysiglib.SigStream(dimension=3, degree=3)
        stream.push_batch(np.random.randn(3, 5, 3))
        assert stream.batch_shape == (3,)
        stream.push(np.random.randn(3, 3))
        with pytest.raises(ValueError, match="locked in"):
            stream.push(np.random.randn(4, 3))
        with pytest.raises(ValueError, match="locked in"):
            stream.push_batch(np.random.randn(4, 5, 3))

    def test_window_stream_shape_locking(self):
        ws = pysiglib.SigWindowStream(dimension=3, degree=3, window_size=5, stride=1)
        ws.push_batch(np.random.randn(2, 10, 3))
        assert ws.batch_shape == (2,)
        with pytest.raises(ValueError, match="locked in"):
            ws.push(np.random.randn(3, 3))

    def test_wrong_dimension_rejected(self):
        stream = pysiglib.SigStream(dimension=3, degree=3)
        with pytest.raises(ValueError, match="push expects"):
            stream.push(np.random.randn(4))  # 4 != dimension=3
        with pytest.raises(ValueError, match="push_batch expects"):
            stream.push_batch(np.random.randn(5, 4))  # trailing axis 4 != dimension=3


class TestBatchedIndependence:
    """A batched stream of K paths must produce the same results as K separate
    single-path streams, proving the parallel paths stay independent."""

    def test_sig_stream_batched_matches_single(self):
        np.random.seed(0)
        paths = np.random.randn(4, 20, 3)
        batched = pysiglib.SigStream(3, 3)
        batched.push_batch(paths)
        batched_sig = batched.sig(0, 1)
        assert batched_sig.shape == (4, pysiglib.sig_length(3, 3))
        for k in range(4):
            single_sig = pysiglib.sig(paths[k], 3)
            np.testing.assert_allclose(batched_sig[k], single_sig, rtol=1e-5)

    def test_sig_stream_batched_per_point_matches_single(self):
        np.random.seed(1)
        paths = np.random.randn(4, 15, 3)
        batched = pysiglib.SigStream(3, 3)
        for i in range(paths.shape[-2]):
            batched.push(paths[..., i, :])
        batched_sig = batched.sig(0, 14)
        for k in range(4):
            single_sig = pysiglib.sig(paths[k], 3)
            np.testing.assert_allclose(batched_sig[k], single_sig, rtol=1e-5)

    def test_log_sig_stream_batched_matches_single(self):
        pysiglib.prepare_log_sig(3, 3, method=2)
        pysiglib.prepare_log_sig(3, 3, method=3)
        np.random.seed(2)
        paths = np.random.randn(4, 15, 3)
        batched = pysiglib.LogSigStream(3, 3)
        batched.push_batch(paths)
        batched_ls = batched.sig(0, 1)
        for k in range(4):
            single_ls = pysiglib.log_sig(paths[k], 3, method=2)
            np.testing.assert_allclose(batched_ls[k], single_ls, rtol=1e-5)


class TestBatchedWindowStream:
    def test_sig_window_stream_batched_matches_single(self):
        np.random.seed(3)
        paths = np.random.randn(4, 50, 3)
        ws = pysiglib.SigWindowStream(3, 3, window_size=10, stride=5)
        ws.push_batch(paths)
        window_sigs = ws.sig()  # (num_windows, 4, sig_len)
        num_windows = (50 - 10) // 5 + 1
        assert window_sigs.shape[0] == num_windows
        assert window_sigs.shape[1] == 4
        for i in range(num_windows):
            for k in range(4):
                direct = pysiglib.sig(paths[k, i * 5:i * 5 + 10, :], 3)
                np.testing.assert_allclose(window_sigs[i, k], direct, rtol=1e-3, atol=1e-10)


class TestEmptyPushBatch:
    def test_empty_push_batch_does_not_lock_shape(self):
        stream = pysiglib.SigStream(3, 3)
        stream.push_batch(np.zeros((4, 0, 3)))
        assert stream.batch_shape is None
        # Next push can then lock a different batch shape
        stream.push_batch(np.random.randn(2, 5, 3))
        assert stream.batch_shape == (2,)

    def test_empty_push_batch_noop_single(self):
        stream = pysiglib.SigStream(3, 3)
        stream.push_batch(np.zeros((0, 3)))
        assert stream.batch_shape is None
        assert stream.size == 0


class TestSinglePathBackwardCompat:
    """Sanity check that the single-path (batch_shape == ()) mode still produces
    1-D outputs, not something accidentally promoted to 2-D."""

    def test_sig_stream_single_path_1d_outputs(self):
        sig_len = pysiglib.sig_length(3, 3)
        stream = pysiglib.SigStream(3, 3)
        stream.push_batch(np.random.randn(10, 3))
        assert stream.sig(0, 1).shape == (sig_len,)
        assert stream.sig_all().shape == (2, sig_len)
        assert stream.batch_shape == ()

    def test_log_sig_stream_single_path_1d_outputs(self):
        pysiglib.prepare_log_sig(3, 3, method=2)
        pysiglib.prepare_log_sig(3, 3, method=3)
        ls_len = pysiglib.log_sig_length(3, 3)
        stream = pysiglib.LogSigStream(3, 3)
        stream.push_batch(np.random.randn(10, 3))
        assert stream.sig(0, 1).shape == (ls_len,)
        assert stream.sig_all().shape == (2, ls_len)


class TestBatchedGradients:
    """Per-batch gradients must not leak into other batch entries."""

    def test_sig_stream_grad_isolated_per_batch(self):
        from pysiglib.torch_api import SigStream
        torch.manual_seed(0)
        paths = torch.randn(4, 10, 3, dtype=torch.float64, requires_grad=True)
        stream = SigStream(3, 3)
        for i in range(paths.shape[-2]):
            stream.push(paths[..., i, :])
        result = stream.sig(0, 9)
        loss = result[0].sum()
        loss.backward()
        assert paths.grad is not None
        assert not torch.all(paths.grad[0] == 0)
        for k in range(1, 4):
            assert torch.all(paths.grad[k] == 0), f"gradient leaked to batch element {k}"

    def test_sig_stream_batched_push_batch_grad(self):
        from pysiglib.torch_api import SigStream
        torch.manual_seed(1)
        paths = torch.randn(3, 12, 3, dtype=torch.float64, requires_grad=True)
        stream = SigStream(3, 3)
        stream.push_batch(paths)
        result = stream.sig(0, 1)
        loss = result.sum()
        loss.backward()
        assert paths.grad is not None
        # Every batch element was summed into the loss, so every batch element's grad is non-zero.
        for k in range(3):
            assert not torch.all(paths.grad[k] == 0)


# ---- scalar_term flag tests ----

class TestScalarTermFlag:
    def test_sig_stream_scalar_term_false_push_batch(self):
        dim, deg = 3, 3
        path = np.random.randn(20, dim)
        stream_true = pysiglib.SigStream(dim, deg, scalar_term=True)
        stream_false = pysiglib.SigStream(dim, deg, scalar_term=False)
        stream_true.push_batch(path)
        stream_false.push_batch(path)
        full_true = stream_true.sig(0, 1)
        full_false = stream_false.sig(0, 1)
        assert full_true.shape[-1] == full_false.shape[-1] + 1
        np.testing.assert_allclose(full_true[..., 1:], full_false, rtol=1e-10)
        direct = pysiglib.sig(path, deg, scalar_term=False)
        np.testing.assert_allclose(full_false, direct, rtol=1e-3, atol=1e-10)

    def test_sig_stream_scalar_term_false_push(self):
        dim, deg = 3, 3
        path = np.random.randn(15, dim)
        stream = pysiglib.SigStream(dim, deg, scalar_term=False)
        for i in range(len(path)):
            stream.push(path[i])
        result = stream.sig(0, len(path) - 1)
        direct = pysiglib.sig(path, deg, scalar_term=False)
        assert result.shape == direct.shape
        np.testing.assert_allclose(result, direct, rtol=1e-3, atol=1e-10)

    def test_sig_stream_scalar_term_false_interval(self):
        dim, deg = 3, 3
        path = np.random.randn(30, dim)
        stream = pysiglib.SigStream(dim, deg, scalar_term=False)
        for i in range(len(path)):
            stream.push(path[i])
        result = stream.sig(5, 15)
        direct = pysiglib.sig(path[5:16], deg, scalar_term=False)
        np.testing.assert_allclose(result, direct, rtol=1e-3, atol=1e-10)

    def test_sig_window_stream_scalar_term_false(self):
        dim, deg = 3, 3
        path = np.random.randn(50, dim)
        ws = pysiglib.SigWindowStream(dim, deg, window_size=10, stride=5,
                                      scalar_term=False)
        ws.push_batch(path)
        windows = ws.sig()
        for i in range(ws.num_windows):
            direct = pysiglib.sig(path[i * 5:i * 5 + 10], deg, scalar_term=False)
            np.testing.assert_allclose(windows[i], direct, rtol=1e-3, atol=1e-10)


# ---- n_jobs flag tests ----

class TestNJobsFlag:
    """n_jobs is a performance knob; correctness is identical across values.
    Verify the flag is accepted and produces matching numerical results."""

    def test_sig_stream_n_jobs_matches_serial(self):
        path = np.random.randn(30, 3)
        stream_serial = pysiglib.SigStream(3, 3, n_jobs=1)
        stream_parallel = pysiglib.SigStream(3, 3, n_jobs=-1)
        stream_serial.push_batch(path)
        stream_parallel.push_batch(path)
        np.testing.assert_allclose(stream_serial.sig(0, 1),
                                   stream_parallel.sig(0, 1),
                                   rtol=1e-10, atol=1e-12)

    def test_log_sig_stream_n_jobs_accepted(self):
        pysiglib.prepare_log_sig(3, 3, method=2)
        pysiglib.prepare_log_sig(3, 3, method=3)
        path = np.random.randn(20, 3)
        stream = pysiglib.LogSigStream(3, 3, n_jobs=-1)
        stream.push_batch(path)
        result = stream.sig(0, 1)
        direct = pysiglib.log_sig(path, 3, method=2)
        np.testing.assert_allclose(result, direct, rtol=1e-3, atol=1e-10)

    def test_sig_window_stream_n_jobs_accepted(self):
        path = np.random.randn(30, 3)
        ws = pysiglib.SigWindowStream(3, 3, window_size=10, stride=5, n_jobs=-1)
        ws.push_batch(path)
        assert ws.num_windows == 5

    def test_log_sig_window_stream_n_jobs_accepted(self):
        pysiglib.prepare_log_sig(3, 3, method=2)
        pysiglib.prepare_log_sig(3, 3, method=3)
        path = np.random.randn(30, 3)
        ws = pysiglib.LogSigWindowStream(3, 3, window_size=10, stride=5, n_jobs=-1)
        ws.push_batch(path)
        assert ws.num_windows == 5

    @pytest.mark.parametrize("factory", [
        lambda: pysiglib.SigStream(3, 3, n_jobs=0),
        lambda: pysiglib.LogSigStream(3, 3, n_jobs=0),
        lambda: pysiglib.SigWindowStream(3, 3, window_size=5, n_jobs=0),
        lambda: pysiglib.LogSigWindowStream(3, 3, window_size=5, n_jobs=0),
    ], ids=["SigStream", "LogSigStream", "SigWindowStream", "LogSigWindowStream"])
    def test_n_jobs_zero_rejected(self, factory):
        with pytest.raises(ValueError, match="n_jobs cannot be 0"):
            factory()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["SigStream", "LogSigStream", "SigWindowStream", "LogSigWindowStream"])
@pytest.mark.parametrize("method,split", [("horner", None), ("ps", None), ("ps", 1), ("ps", 3), ("auto", None)])
def test_ps_stream_forward_and_backward(device, dtype, kind, method, split):
    import pysiglib.torch_api as api

    is_log = kind.startswith("Log")
    windowed = "Window" in kind
    if is_log:
        api.prepare_log_sig(2, 3, 2, device=device)
        api.prepare_log_sig(2, 3, 3, device=device)
    options = dict(sig_method=method, ps_split=split) if is_log else dict(method=method, ps_split=split, scalar_term=True)
    if windowed:
        options.update(window_size=5, stride=3)
    stream = getattr(api, kind)(2, 3, **options)
    path = torch.tensor(np.random.default_rng(25).normal(scale=0.05, size=(2, 1, 22, 2)),
                        device=device, dtype=dtype)[..., ::2, :].detach().requires_grad_()
    stream.push_batch(path[..., :0, :])
    stream.push_batch(path[..., :4, :])
    stream.push(path[..., 4, :])
    stream.push_batch(path[..., 5:, :])
    operation = api.log_sig if is_log else api.sig
    reference_options = dict(method=2, sig_method="horner") if is_log else dict(scalar_term=True, method="horner")
    if windowed:
        actual = stream.sig()
        expected = torch.stack([operation(path[..., i:i + 5, :], 3, **reference_options) for i in (0, 3, 6)])
    else:
        actual = stream.sig(0, 3)
        expected = operation(path, 3, **reference_options)
    seeds = torch.linspace(-0.5, 0.5, actual.numel(), device=device, dtype=dtype).reshape(actual.shape)
    gradient, = torch.autograd.grad(actual, path, seeds)
    reference, = torch.autograd.grad(expected, path, seeds)
    tolerance = 2e-5 if dtype == torch.float32 else 2e-11
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(gradient, reference, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("kind", ["SigStream", "LogSigStream", "SigWindowStream", "LogSigWindowStream"])
def test_ps_stream_routes_options(kind):
    calls = []
    is_log = kind.startswith("Log")
    operation = pysiglib.log_sig if is_log else pysiglib.sig

    def record(path, degree, **kwargs):
        calls.append(kwargs.copy())
        return operation(path, degree, **kwargs)

    options = dict(sig_method="ps", ps_split=3, _log_sig=record) if is_log else dict(method="ps", ps_split=3, _sig=record)
    if is_log:
        pysiglib.prepare_log_sig(2, 3, 2)
        pysiglib.prepare_log_sig(2, 3, 3)
    if "Window" in kind:
        options["window_size"] = 4
    stream = getattr(pysiglib, kind)(2, 3, **options)
    stream.push_batch(np.random.default_rng(26).normal(scale=0.05, size=(7, 2)))
    assert calls
    for call in calls:
        assert call["sig_method" if is_log else "method"] == "ps"
        assert call["ps_split"] == 3


@pytest.mark.parametrize("kind", ["SigStream", "LogSigStream", "SigWindowStream", "LogSigWindowStream"])
@pytest.mark.parametrize("method,split", [("invalid", None), (None, None), ("horner", 2), ("auto", 2), ("ps", 0)])
def test_ps_stream_rejects_invalid_options(kind, method, split):
    import pysiglib.torch_api as torch_api

    options = dict(sig_method=method, ps_split=split) if kind.startswith("Log") else dict(method=method, ps_split=split)
    if "Window" in kind:
        options["window_size"] = 4
    for api in (pysiglib, torch_api):
        with pytest.raises(ValueError):
            getattr(api, kind)(2, 3, **options)


@pytest.mark.parametrize("kind", ["LogSigStream", "LogSigWindowStream"])
@pytest.mark.parametrize("sig_method,split", [("ps", None), ("auto", None), ("horner", 2), ("invalid", 99)])
def test_log_stream_method3_ignores_signature_options(kind, sig_method, split):
    options = dict(method=3, sig_method=sig_method, ps_split=split)
    if "Window" in kind:
        options["window_size"] = 4
    pysiglib.prepare_log_sig(2, 3, 3)
    path = np.random.default_rng(31).normal(scale=0.05, size=(7, 2))
    expected = getattr(pysiglib, kind)(2, 3, method=3, **({"window_size": 4} if "Window" in kind else {}))
    actual = getattr(pysiglib, kind)(2, 3, **options)
    expected.push_batch(path)
    actual.push_batch(path)
    if "Window" in kind:
        np.testing.assert_allclose(actual.sig(), expected.sig())
    else:
        np.testing.assert_allclose(actual.sig(0, 1), expected.sig(0, 1))


# ---- Checkpoint indexing and inverses ----

@pytest.mark.parametrize("kind", ["SigStream", "LogSigStream"])
def test_checkpoint_indices_of_push_and_push_batch(kind):
    """The class docstring examples: push stores every point, push_batch only its endpoint."""
    pysiglib.prepare_log_sig(3, 4, method=2)
    pysiglib.prepare_log_sig(3, 4, method=3)
    direct = pysiglib.sig if kind == "SigStream" else lambda p, n: pysiglib.log_sig(p, n, method=2)
    rng = np.random.default_rng(3)

    path = rng.normal(size=(50, 3))
    stream = getattr(pysiglib, kind)(3, 4)
    for point in path:
        stream.push(point)
    assert stream.size == 50
    np.testing.assert_allclose(stream.sig(10, 30), direct(path[10:31], 4), rtol=1e-6, atol=1e-6)

    paths = rng.normal(size=(8, 50, 3))
    stream = getattr(pysiglib, kind)(3, 4)
    stream.push(paths[:, 0])
    for i in range(0, 50, 10):
        stream.push_batch(paths[:, max(i, 1):i + 10])
    assert stream.size == 6
    np.testing.assert_allclose(stream.sig(1, 3), direct(paths[:, 9:30], 4), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("dim,deg", [(1, 5), (2, 6), (3, 1), (4, 3)])
def test_inverse_is_sig_of_reversed_path(dim, deg, scalar_term):
    path = np.random.default_rng(5).normal(size=(2, 9, dim))
    stream = pysiglib.SigStream(dim, deg, scalar_term=scalar_term)
    for i in range(9):
        stream.push(path[:, i])
    expected = pysiglib.sig(path[:, 6::-1].copy(), deg, scalar_term=scalar_term)
    np.testing.assert_allclose(stream._inverse(6), expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_interval_gradient_matches_sig(device, dtype):
    path = torch.randn(3, 12, 2, dtype=dtype, device=device, requires_grad=True)
    stream = pysiglib.torch_api.SigStream(2, 4)
    for i in range(12):
        stream.push(path[:, i])
    # The first query must not affect whether later ones are differentiable.
    with torch.inference_mode():
        stream.sig(4, 9)
    actual, expected = stream.sig(4, 9), pysiglib.torch_api.sig(path[:, 4:10], 4)
    weights = torch.randn_like(expected)
    grad, = torch.autograd.grad((actual * weights).sum(), path)
    expected_grad, = torch.autograd.grad((expected * weights).sum(), path)
    tol = 1e-3 if dtype == torch.float32 else 1e-9
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(grad, expected_grad, atol=tol, rtol=tol)


# ---- Single-point pushes against batch signatures, for every cumulative stream ----

PUSH_CASES = [
    ("SigStream", dict(method=method, ps_split=split, scalar_term=scalar_term))
    for method, split in [("auto", None), ("horner", None), ("ps", 1)] for scalar_term in (False, True)
] + [
    ("LogSigStream", dict(method=2, sig_method=method)) for method in ("auto", "horner", "ps")
] + [
    ("LogSigStream", dict(method=3)),
] + [
    ("BranchedSigStream", dict(planar=planar, scalar_term=scalar_term))
    for planar in (False, True) for scalar_term in (False, True)
] + [
    ("BranchedLogSigStream", dict(planar=planar, method=method, scalar_term=scalar_term))
    for planar, method, scalar_term in [(False, 0, False), (False, 0, True), (True, 0, False), (True, 1, False),
                                        (True, 2, False)]
]


def _push_case_functions(api, kind, options, degree):
    """A function streaming a path point by point, and its batch counterpart."""
    operation = {"SigStream": "sig", "LogSigStream": "log_sig",
                 "BranchedSigStream": "branched_sig", "BranchedLogSigStream": "branched_log_sig"}[kind]
    if kind == "LogSigStream":
        pysiglib.prepare_log_sig(2, degree, 2)
        pysiglib.prepare_log_sig(2, degree, 3)
    elif kind == "BranchedSigStream":
        pysiglib.prepare_branched_sig(2, degree, planar=options["planar"])
    elif kind == "BranchedLogSigStream":
        pysiglib.prepare_branched_log_sig(2, degree, options["method"], planar=options["planar"])

    def stream(path):
        result = getattr(api, kind)(2, degree, **options)
        for i in range(path.shape[-2]):
            result.push(path[..., i, :])
        return result

    return stream, lambda path: getattr(api, operation)(path, degree, **options)


@pytest.mark.parametrize("kind,options", PUSH_CASES)
@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("backend", ["numpy", *DEVICES])
def test_single_point_pushes_match_batch(kind, options, degree, dtype, backend, batch_shape):
    import pysiglib.torch_api as torch_api

    if options.get("ps_split", 0) and degree == 1:
        pytest.skip("ps_split must be below the degree")
    tolerance = dict(rtol=5e-5, atol=5e-5) if dtype == torch.float32 else dict(rtol=1e-10, atol=1e-10)
    path = torch.tensor(np.random.default_rng(91).normal(scale=0.3, size=(*batch_shape, 8, 2)), dtype=dtype)
    if backend == "numpy":
        path = path.numpy()
        push_all, direct = _push_case_functions(pysiglib, kind, options, degree)
        stream = push_all(path)
        for start, end in [(0, 7), (2, 6), (3, 4)]:
            np.testing.assert_allclose(stream.sig(start, end), direct(path[..., start:end + 1, :]), **tolerance)
        for length, value in enumerate(stream.sig_all()[1:], start=2):
            np.testing.assert_allclose(value, direct(path[..., :length, :]), **tolerance)
        return

    path = path.to(backend).requires_grad_()
    push_all, direct = _push_case_functions(torch_api, kind, options, degree)
    stream = push_all(path)
    for start, end in [(0, 7), (2, 6)]:
        actual, expected = stream.sig(start, end), direct(path[..., start:end + 1, :])
        assert actual.device == path.device
        torch.testing.assert_close(actual, expected, **tolerance)
        seeds = torch.linspace(-1, 1, actual.numel(), dtype=dtype, device=backend).reshape(actual.shape)
        actual_grad, = torch.autograd.grad(actual, path, seeds, retain_graph=True)
        expected_grad, = torch.autograd.grad(expected, path, seeds)
        torch.testing.assert_close(actual_grad, expected_grad, **tolerance)


@pytest.mark.parametrize("kind,options", PUSH_CASES)
def test_jax_single_point_pushes_match_batch(kind, options):
    jax, jnp, jax_api = require_jax_ffi(enable_x64=True)
    push_all, direct = _push_case_functions(jax_api, kind, options, 3)
    path = jnp.asarray(np.random.default_rng(92).normal(scale=0.3, size=(3, 8, 2)))

    def streamed(x):
        return push_all(x).sig(2, 6)

    def reference(x):
        return direct(x[:, 2:7])

    expected = reference(path)
    np.testing.assert_allclose(jax.jit(streamed)(path), expected, rtol=1e-10, atol=1e-10)
    weights = jnp.linspace(-1, 1, expected.size).reshape(expected.shape)
    actual_grad = jax.jit(jax.grad(lambda x: jnp.sum(streamed(x) * weights)))(path)
    expected_grad = jax.grad(lambda x: jnp.sum(reference(x) * weights))(path)
    np.testing.assert_allclose(actual_grad, expected_grad, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kind", ["SigStream", "LogSigStream", "BranchedSigStream", "BranchedLogSigStream"])
@pytest.mark.parametrize("batched", [False, True])
def test_jax_stream_from_numpy_origin(kind, batched):
    """A constant NumPy first point can be followed by traced points."""
    jax, jnp, jax_api = require_jax_ffi(enable_x64=True)
    options = {"method": 3} if kind == "LogSigStream" else {"method": 0} if kind == "BranchedLogSigStream" else {}
    _, direct = _push_case_functions(jax_api, kind, {"planar": False, **options} if "Branched" in kind else options, 3)
    points = jnp.asarray(np.random.default_rng(93).normal(scale=0.3, size=(5, 2)))

    def streamed(x):
        stream = getattr(jax_api, kind)(2, 3, **options)
        stream.push(np.zeros(2))
        if batched:
            stream.push_batch(x)
            return stream.sig(0, 1)
        for point in x:
            stream.push(point)
        return stream.sig(0, 5)

    expected = direct(jnp.concatenate([jnp.zeros((1, 2)), points]))
    np.testing.assert_allclose(jax.jit(streamed)(points), expected, rtol=1e-10, atol=1e-10)


# ---- SigStream.push takes a shorter route for plain CPU arrays ----

def _two_step_push(stream):
    """Make ``stream`` compute the segment signature and the product in separate calls."""
    stream._push_options = None
    return stream


@pytest.mark.parametrize("options", [dict(), dict(method="horner"), dict(method="ps", ps_split=1),
                                     dict(scalar_term=True), dict(n_jobs=2)])
@pytest.mark.parametrize("dimension,degree,batch_shape", [
    (1, 3, ()), (2, 2, (3,)), (3, 4, (0,)), (3, 4, (2, 50)), (4, 6, (5,))])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("backend", ["numpy", "torch", "torch_api"])
def test_sig_stream_direct_push(options, dimension, degree, batch_shape, dtype, backend):
    from pysiglib import torch_api

    points = np.random.default_rng(94).normal(size=(5, *batch_shape, 2 * dimension)).astype(dtype)[..., ::2]
    if backend != "numpy":
        points = torch.from_numpy(points.copy())
    api = torch_api if backend == "torch_api" else pysiglib
    direct = api.SigStream(dimension, degree, **options)
    two_step = _two_step_push(api.SigStream(dimension, degree, **options))
    direct._sig_fn = None  # the short route must not need it
    for point in points:
        direct.push(point)
        two_step.push(point)
    actual, expected = direct.sig_all(), two_step.sig_all()
    assert type(actual) is type(expected) and actual.dtype == expected.dtype and actual.shape == expected.shape
    tolerance = 1e-5 if dtype == np.float32 else 1e-13
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def test_sig_stream_push_mixed_dtypes_and_degree_zero():
    first, second = np.zeros(2, dtype=np.float32), np.ones(2)
    for degree, points in [(3, (first, second)), (0, (second, second)), (3, (second.astype(int),) * 2)]:
        outcomes = []
        for stream in (pysiglib.SigStream(2, degree), _two_step_push(pysiglib.SigStream(2, degree))):
            try:
                for point in points:
                    stream.push(point)
                outcomes.append(stream.sig_all().tolist())
            except (TypeError, ValueError) as error:
                outcomes.append(type(error))
        assert outcomes[0] == outcomes[1]


def test_sig_stream_push_overflow_warns():
    stream = pysiglib.SigStream(2, 4)
    stream.push(np.zeros(2))
    with pytest.warns(RuntimeWarning, match="NaN or Inf"):
        stream.push(np.full(2, 1e200))


def test_torch_sig_stream_push_rejects_forward_ad():
    import torch.autograd.forward_ad as forward_ad
    from pysiglib import torch_api

    stream = torch_api.SigStream(2, 3)
    stream.push(torch.zeros(2))
    with forward_ad.dual_level(), pytest.raises(NotImplementedError, match="forward-mode"):
        stream.push(forward_ad.make_dual(torch.ones(2), torch.ones(2)))


def test_torch_sig_stream_gradient_after_plain_pushes():
    """Tracking can start part way through a stream, and covers only the tracked points."""
    from pysiglib import torch_api

    path = torch.randn(6, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(95))
    tail = path[3:].clone().requires_grad_()
    stream = torch_api.SigStream(2, 3)
    for point in (*path[:3], *tail):
        stream.push(point)
    actual, = torch.autograd.grad(stream.sig(0, 5).sum(), tail)
    expected, = torch.autograd.grad(torch_api.sig(torch.cat([path[:3], tail]), 3).sum(), tail)
    torch.testing.assert_close(actual, expected)
