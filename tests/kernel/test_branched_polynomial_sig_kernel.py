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

"""Full-depth references, invariances, domain checks and reverse-mode integration."""
import ctypes as ct
import numpy as np
import pytest
import torch

import pysiglib as ps
import pysiglib.torch_api as pt
from conftest import DEVICES, force_highway_target, highway_targets


def paths(device="cpu", dtype=torch.float64, batch=()):
    rng = np.random.default_rng(6201)
    result = []
    for n in (4, 5):
        dx = rng.normal(size=(*batch, n-1, 3))
        dx *= .8/np.linalg.norm(dx, axis=-1).sum(axis=-1, keepdims=True)[..., None]
        x = np.concatenate([np.zeros((*batch, 1, 3)), dx.cumsum(axis=-2)], axis=-2)
        result.append(torch.tensor(x, dtype=dtype, device=device))
    return result


def _integrate(x, y, grid=False):
    """Independent high-order product integration of K_{m+1}=exp(V K_m)."""
    from numpy.polynomial.legendre import leggauss, legvander, legint, legval
    gram = np.diff(x, axis=0) @ np.diff(y, axis=0).T
    nx, ny = gram.shape
    q = 12
    nodes, weights = leggauss(q)
    weights /= 2
    coefficients = np.linalg.inv(legvander(nodes, q-1))
    local = np.column_stack([(legval(nodes, legint(c))-legval(-1, legint(c)))/2
                             for c in coefficients.T])
    def integral(n):
        return np.kron(np.eye(n), local) + np.kron(np.tril(np.ones((n,n)), -1), np.tile(weights, (q,1)))
    ax, ay = integral(nx), integral(ny)
    c = np.repeat(np.repeat(gram, q, axis=0), q, axis=1)
    values = np.ones_like(c)
    for _ in range(40):
        values = np.exp(ax @ (c*values) @ ay.T)
    cells = np.einsum("a,b,iajb->ij", weights, weights, (c*values).reshape(nx,q,ny,q))
    result = np.ones((nx+1, ny+1), dtype=gram.dtype)
    result[1:,1:] = np.exp(cells.cumsum(0).cumsum(1))
    return result if grid else result[-1,-1]


def quadrature_reference(x, y, grid=False):
    # Independent secant solve for the small paths used in the complex-step test.
    def scaled(path):
        def residual(a):
            diag = _integrate(a*path, a*path, True).diagonal()
            return diag[diag.real.argmax()] - 4 + 3*a*a

        lo, hi = 0., 1.
        flo, fhi = -3., residual(hi)
        for _ in range(16):
            root = hi - fhi*(hi-lo)/(fhi-flo)
            lo, flo, hi, fhi = hi, fhi, root, residual(root)
            if abs(fhi) < 1e-14:
                break
        return hi*path

    return _integrate(scaled(x), scaled(y), grid)


def scalar_reference(x, y):
    # In one dimension the running maximum depends only on the largest excursion.
    def scaled(path):
        z = path - path[..., :1, :]
        q = z.square().amax(dim=-2, keepdim=True)
        t = torch.ones_like(q)
        for _ in range(12):
            v = (4 - 3*t).rsqrt()
            t = t + (1 - q*t/2 - v)/(q/2 + 1.5*v**3)
        return z * t.sqrt()

    return (1 - scaled(x) @ scaled(y).transpose(-1, -2)/2).pow(-2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("grid", [False, True])
def test_quadrature_and_reverse(device, dtype, grid):
    x, y = paths(device, dtype)
    xn, yn = x.cpu().numpy().astype(float), y.cpu().numpy().astype(float)
    value, state = ps.branched_sig_kernel(x, y, method="polynomial", return_grid=grid, _return_state=True)
    tol = 4e-6 if dtype == torch.float32 else 3e-12
    np.testing.assert_allclose(value.cpu(), quadrature_reference(xn,yn,grid), atol=tol, rtol=tol)
    weights = torch.linspace(.2,.8,value.numel(), device=device, dtype=dtype).reshape(value.shape)
    opts = dict(method="polynomial", return_grid=grid, right_deriv=True)
    cached = ps.branched_sig_kernel_backprop(weights,x,y,_state=state,**opts)
    recomputed = ps.branched_sig_kernel_backprop(weights,x,y,**opts)
    for a,b in zip(cached,recomputed):
        torch.testing.assert_close(a,b,atol=tol,rtol=tol)
    for side, actual in enumerate(cached):
        target = (xn,yn)[side]
        expected = np.zeros_like(target)
        for index in np.ndindex(target.shape):
            xc, yc = xn.astype(complex), yn.astype(complex)
            (xc,yc)[side][index] += 1e-25j
            expected[index] = np.imag((quadrature_reference(xc,yc,grid)*weights.cpu().numpy()).sum())/1e-25
        np.testing.assert_allclose(actual.cpu().reshape(target.shape),expected,atol=tol,rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("product", [.3, 1.8, 1.99])
def test_scalar_closed_form_and_subdivision(device, product):
    x = torch.linspace(0,1,33,device=device,dtype=torch.float64)[:,None]
    y = product*torch.linspace(0,1,19,device=device,dtype=torch.float64)[:,None]
    value = ps.branched_sig_kernel(x,y,method="polynomial",return_grid=True)
    torch.testing.assert_close(value, scalar_reference(x, y), rtol=3e-11, atol=3e-11)
    x,y = paths(device)
    def refine(x):
        pairs = torch.stack([x[:-1], .7*x[:-1]+.3*x[1:]],dim=1).flatten(0,1)
        return torch.cat([pairs,x[-1:]])
    grid = ps.branched_sig_kernel(x,y,method="polynomial",return_grid=True)
    refined = ps.branched_sig_kernel(refine(x),refine(y),method="polynomial",return_grid=True)
    transposed = ps.branched_sig_kernel(y,x,method="polynomial",return_grid=True)
    torch.testing.assert_close(grid,refined[::2,::2],rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(grid,transposed.T,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_domain_and_nonfinite(device):
    x = torch.tensor([[0.],[1.]],device=device,dtype=torch.float64)
    for product in [2., 3., -3., 1e6]:
        actual = ps.branched_sig_kernel(x, product*x, method="polynomial", return_grid=True)
        torch.testing.assert_close(actual, scalar_reference(x, product*x))
        assert actual.min() >= .25 and actual.max() <= 4.
    for bad in [float("nan"),float("inf")]:
        y = x.clone(); y[-1] = bad
        with pytest.raises(ValueError,match="finite static-kernel increments"):
            ps.branched_sig_kernel(x,y,method="polynomial")
        with pytest.raises(ValueError, match="finite static-kernel increments"):
            ps.branched_sig_kernel(x, y, static_kernel=ps.RBFKernel(3.), method="polynomial")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", [False,True])
def test_autograd_static_kernel_and_transforms(device,grid):
    x,y = [v.requires_grad_() for v in paths(device)]
    opts = dict(method="polynomial",return_grid=grid,static_kernel=ps.RBFKernel(sigma=3.),
                time_aug=True,lead_lag=True,end_time=.1)
    assert torch.autograd.gradcheck(lambda a,b: pt.branched_sig_kernel(a,b,**opts).sum(),
                                   (x,y),atol=2e-6,rtol=2e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("symmetric", [False,True])
@pytest.mark.parametrize("grid", [False,True])
def test_gram_batches_and_normalization(device,symmetric,grid):
    x,y = [v.requires_grad_() for v in paths(device,batch=(1,2))]
    if symmetric: y=x
    actual = pt.branched_sig_kernel_gram(x,y,method="polynomial",return_grid=grid,max_batch=1)
    expected = torch.stack([torch.stack([pt.branched_sig_kernel(a,b,method="polynomial",return_grid=grid)
                for b in y.flatten(0,1)]) for a in x.flatten(0,1)]).reshape(actual.shape)
    torch.testing.assert_close(actual,expected,atol=2e-12,rtol=2e-12)
    inputs = (x,) if symmetric else (x,y)
    for a,b in zip(torch.autograd.grad(actual.sum(),inputs),torch.autograd.grad(expected.sum(),inputs)):
        torch.testing.assert_close(a,b,atol=2e-11,rtol=2e-11)
    if not grid:
        normalized = ps.branched_sig_kernel_gram(x.detach(),x.detach(),method="polynomial",normalize=True).reshape(2,2)
        torch.testing.assert_close(normalized.diag(),torch.ones(2,dtype=x.dtype,device=device))
        assert torch.linalg.eigvalsh(normalized).min() >= -1e-12


@pytest.mark.parametrize("device", DEVICES)
def test_empty_single_vertex_and_boundary_gradients(device):
    x = torch.zeros((2,1,3),device=device,dtype=torch.float64,requires_grad=True)
    y = torch.ones((2,4,3),device=device,dtype=torch.float64,requires_grad=True)
    result = pt.branched_sig_kernel(x,y,method="polynomial",return_grid=True)
    torch.testing.assert_close(result,torch.ones_like(result))
    for g in torch.autograd.grad(result.sum(),(x,y)): assert torch.count_nonzero(g) == 0
    assert ps.branched_sig_kernel(x[:0],y[:0],method="polynomial").shape == (0,)
    a,b = [v.requires_grad_() for v in paths(device)]
    grid = pt.branched_sig_kernel(a,b,method="polynomial",return_grid=True)
    for g in torch.autograd.grad(grid[0,:].sum()+grid[:,0].sum(),(a,b)):
        assert torch.count_nonzero(g) == 0


@pytest.mark.parametrize("kwargs", [{"depth":2},{"depth":0},{"order":-1},{"dyadic_order":0}])
def test_reject_truncation_parameters(kwargs):
    x,y=paths()
    with pytest.raises((ValueError, TypeError)): ps.branched_sig_kernel(x,y,method="polynomial",**kwargs)


@pytest.mark.parametrize("api", ["base", "torch", "jax"])
@pytest.mark.parametrize("name", ["branched_sig_kernel", "branched_sig_kernel_gram", "branched_sig_score",
                                 "expected_branched_sig_score", "branched_sig_mmd"])
def test_former_polynomial_calls_are_rejected(api, name):
    x, y = paths(batch=(3,))
    module = ps if api == "base" else pt
    if api == "jax":
        pytest.importorskip("jax")
        import pysiglib.jax_api as module
        x, y = x.numpy(), y.numpy()
    with pytest.raises(ValueError, match="omit depth"):
        getattr(module, name)(x, y, depth=2, method="polynomial", order=3)
    with pytest.raises(ValueError, match="method must be 'polynomial' or 'finite_difference'"):
        getattr(module, name)(x, y, method="exact")


def test_numpy_threading_and_noncontiguous_paths():
    x, y = paths(batch=(2, 3))
    x, y = x[..., ::2], y[..., ::2]
    opts = dict(method="polynomial", return_grid=True)
    expected = ps.branched_sig_kernel(x, y, n_jobs=1, **opts)
    actual = ps.branched_sig_kernel(x.numpy(), y.numpy(), n_jobs=2, **opts)
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-12, rtol=1e-12)
    seeds = np.ones_like(actual)
    numpy_grads = ps.branched_sig_kernel_backprop(seeds, x.numpy(), y.numpy(), right_deriv=True, n_jobs=2, **opts)
    torch_grads = ps.branched_sig_kernel_backprop(torch.from_numpy(seeds), x, y, right_deriv=True, **opts)
    for a, b in zip(numpy_grads, torch_grads):
        np.testing.assert_allclose(a, b.numpy(), atol=1e-12, rtol=1e-12)


def test_polynomial_path_inputs():
    from pysiglib.load_siglib import _pysiglib

    forward = _pysiglib.branched_sig_kernel_polynomial_paths
    x, y = paths(batch=(2,))
    out, gain = x.new_empty(2), x.new_ones(2)
    args = (out, None, 2, 3, 4, 5, False, 0, 1.)
    with pytest.raises(ValueError, match="same dtype"):
        forward(x, y.float(), *args, gain)
    with pytest.raises(ValueError, match="same array type"):
        forward(x, y.numpy(), *args, gain)
    with pytest.raises(ValueError, match="y must have shape"):
        forward(x, y[:, :-1], *args, gain)
    with pytest.raises(ValueError, match="gain must have shape"):
        forward(x, y, *args, gain[:1])


@pytest.mark.parametrize("device", DEVICES)
def test_polynomial_solver_inputs(device):
    from pysiglib.load_siglib import _pysiglib

    backward = _pysiglib.branched_sig_kernel_polynomial_backprop
    gram = torch.zeros((2, 3, 4), device=device, dtype=torch.float64)
    grad, derivs, state = torch.empty_like(gram), gram.new_ones(2), gram.new_zeros(2, 4, 5)
    with pytest.raises(ValueError, match="gram must have shape"):
        _pysiglib.branched_sig_kernel_polynomial_scale(gram, gram.new_empty(2, 2), 2, 3)
    with pytest.raises(ValueError, match="derivs must have shape"):
        backward(gram, grad, derivs, state, 2, 2, 4, 5, True)
    with pytest.raises(ValueError, match="same dtype"):
        backward(gram, grad, derivs, state.float(), 2, 2, 4, 5, False)
    with pytest.raises(ValueError, match="state must have shape"):
        backward(gram, grad, derivs, state[:, :-1], 2, 2, 4, 5, False)
    if gram.is_cuda:
        with pytest.raises(ValueError, match="same device"):
            backward(gram, grad, derivs.cpu(), state, 2, 2, 4, 5, False)

    corrected = _pysiglib.branched_sig_kernel_polynomial_corrected
    gen1, gen2 = gram.new_zeros(2, 3, 6), gram.new_zeros(2, 4, 6)
    with pytest.raises(ValueError, match="gen1 must have shape"):
        corrected(gen1[:, :, :-1], gen2, derivs, 2, 2, 2, 3, 4, 2, False)
    with pytest.raises(ValueError, match="same dtype"):
        corrected(gen1, gen2.float(), derivs, 2, 2, 2, 3, 4, 2, False)


def test_numpy_scale_output_storage():
    from pysiglib.load_siglib import _pysiglib

    scale = _pysiglib.branched_sig_kernel_polynomial_scale
    gram = np.broadcast_to(np.eye(3), (2, 3, 3))
    fit = np.full((3, 2), -1.)
    scale(gram, fit[1:], 2, 3, 1)
    assert np.all(fit[0] == -1.)
    assert np.all(fit[1:] > 0.)

    invalid = np.full((2, 2), -1.)
    with pytest.raises(ValueError, match="contiguous"):
        scale(gram, invalid.T, 2, 3, 1)
    invalid.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        scale(gram, invalid, 2, 3, 1)
    assert np.all(invalid == -1.)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_scale_output_storage(device):
    from pysiglib.load_siglib import _pysiglib

    scale = _pysiglib.branched_sig_kernel_polynomial_scale
    gram = torch.eye(3, device=device, dtype=torch.float64).expand(2, -1, -1)
    fit = gram.new_full((2, 2), -1.)
    with pytest.raises(ValueError, match="contiguous"):
        scale(gram, fit.T, 2, 3, 1)
    with pytest.raises(ValueError, match="dtype"):
        scale(gram, fit.float(), 2, 3, 1)
    with pytest.raises(ValueError, match="shape"):
        scale(gram, fit[:1], 2, 3, 1)
    scale(gram, fit, 2, 3, 1)
    assert torch.all(fit > 0.)


@pytest.mark.parametrize("device", DEVICES)
def test_native_argument_contract(device):
    from pysiglib.load_siglib import CPSIG,CUSIG
    lib = CPSIG if device=="cpu" else CUSIG
    backend = "" if device=="cpu" else "_cuda"
    for suffix in ["f", "d"]:
        assert not hasattr(lib, "branched_sig_kernel_poly"+backend+"_"+suffix)
        assert not hasattr(lib, "branched_sig_kernel_poly_backprop"+backend+"_"+suffix)
    forward = getattr(lib,"branched_sig_kernel_polynomial"+backend+"_d")
    backward = getattr(lib,"branched_sig_kernel_polynomial_backprop"+backend+"_d")
    ptr_d = ct.POINTER(ct.c_double)
    tail_types = [ct.c_int] if device == "cpu" else []
    forward.argtypes = [ptr_d, ptr_d, ptr_d, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_bool, *tail_types]
    forward.restype = ct.c_int
    backward.argtypes = [ptr_d, ptr_d, ptr_d, ptr_d, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_bool, *tail_types]
    backward.restype = ct.c_int
    tensor=torch.zeros(16,dtype=torch.float64,device=device)
    pointer=ct.cast(tensor.data_ptr(),ct.POINTER(ct.c_double))
    tail=[1] if device=="cpu" else []
    sizes=[1,2,3,3,False,*tail]
    for fn,ptrs,required in [(forward,[pointer,pointer,None],(0,1)),
                             (backward,[pointer,pointer,pointer,None],(0,1,2))]:
        for k in required:
            invalid=ptrs.copy(); invalid[k]=None
            assert fn(*invalid,*sizes)==2
        for k,v in [(1,0),(2,0),(3,0),(2,2**63)]:
            invalid=sizes.copy(); invalid[k]=v
            assert fn(*ptrs,*invalid)==2
        assert fn(*([None]*len(ptrs)),0,*sizes[1:])==0
    assert forward(None,pointer,None,1,2,1,3,True,*tail)==0
    torch.testing.assert_close(tensor[:3],torch.ones_like(tensor[:3]))
    assert backward(None,None,None,None,1,2,1,3,True,*tail)==0
    if device != "cpu":
        return
    # Only the CPU solver takes paths directly.
    paths_forward = lib.branched_sig_kernel_polynomial_paths_d
    paths_backward = lib.branched_sig_kernel_polynomial_paths_backprop_d
    paths_forward.argtypes = [ptr_d, ptr_d, ptr_d, ptr_d, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_bool, ct.c_int, ct.c_double, ptr_d, ct.c_int]
    paths_forward.restype = ct.c_int
    paths_backward.argtypes = [ptr_d, ptr_d, ptr_d, ptr_d, ptr_d, ptr_d, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_bool, ct.c_int, ct.c_double, ptr_d, ptr_d, ct.c_int]
    paths_backward.restype = ct.c_int
    for kind, param in [(2, 1.), (0, -1.), (1, 0.), (1, float("inf"))]:
        assert paths_forward(pointer, pointer, pointer, None, *sizes[:5], kind, param, pointer, *tail) == 2
    assert paths_forward(None, pointer, pointer, None, *sizes[:5], 0, 1., pointer, *tail) == 2
    assert paths_backward(pointer, pointer, pointer, None, None, None, *sizes[:5], 0, 1., pointer, pointer, *tail) == 2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_jax_jit_vmap_and_metrics(device, dtype):
    jax=pytest.importorskip("jax")
    jax.config.update("jax_enable_x64",True)
    import jax.numpy as jnp
    import pysiglib.jax_api as pj
    platform="gpu" if device=="cuda" else "cpu"
    try: target=jax.devices(platform)[0]
    except RuntimeError: pytest.skip("JAX backend unavailable: "+platform)
    x,y=paths(batch=(3,), dtype=dtype)
    tol = 4e-6 if dtype == torch.float32 else 1e-11
    with jax.default_device(target):
        xj,yj=jnp.array(x.numpy()),jnp.array(y.numpy())
        for grid in [False,True]:
            fun=lambda a,b: pj.branched_sig_kernel(a,b,return_grid=grid, method="polynomial")
            value,grads=jax.jit(jax.value_and_grad(lambda a,b: fun(a,b).sum(),argnums=(0,1)))(xj,yj)
            xt,yt=x.clone().requires_grad_(),y.clone().requires_grad_()
            expected=pt.branched_sig_kernel(xt,yt,return_grid=grid, method="polynomial").sum()
            np.testing.assert_allclose(value,expected.detach().numpy(),atol=tol, rtol=tol)
            for a,b in zip(grads,torch.autograd.grad(expected,(xt,yt))):
                np.testing.assert_allclose(a,b.numpy(),atol=tol, rtol=tol)
            np.testing.assert_allclose(jax.jit(jax.vmap(fun))(xj,yj),fun(xj,yj),atol=tol, rtol=tol)
        fun=lambda a: pj.branched_sig_mmd(a,yj,max_batch=2, method="polynomial")
        value,grad=jax.jit(jax.value_and_grad(fun))(xj)
        xt=x.clone().requires_grad_()
        expected=pt.branched_sig_mmd(xt,y, method="polynomial")
        np.testing.assert_allclose(value,expected.detach().numpy(),atol=tol, rtol=tol)
        np.testing.assert_allclose(grad,torch.autograd.grad(expected,xt)[0].numpy(),atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
def test_defaults_normalized_gradients_and_inference(device):
    x, y = [a.requires_grad_() for a in paths(device)]
    assert torch.autograd.gradcheck(
        lambda a, b: pt.branched_sig_kernel(a, b, normalize=True, method="polynomial"), (x, y))
    with torch.no_grad():
        value = pt.branched_sig_kernel(x, y, method="polynomial")
    torch.testing.assert_close(value, ps.branched_sig_kernel(x, y, method="polynomial"))
    with pytest.raises(ValueError, match="select method='finite_difference'"):
        ps.branched_sig_kernel(x, y, depth=2, method="polynomial")


@pytest.mark.parametrize("device", DEVICES)
def test_static_kernel_buffer_validation(device):
    class LayoutKernel(ps.LinearKernel):
        def __call__(self, ctx, x, y):
            gram = super().__call__(ctx, x, y)
            return gram.transpose(-1, -2).contiguous().transpose(-1, -2)

    class WrongDtypeKernel(ps.LinearKernel):
        def __call__(self, ctx, x, y):
            return super().__call__(ctx, x, y).float()

    class WrongShapeKernel(ps.LinearKernel):
        def __call__(self, ctx, x, y):
            return super().__call__(ctx, x, y)[..., :-1]

    x, y = [a.requires_grad_() for a in paths(device)]
    actual = pt.branched_sig_kernel(x, y, static_kernel=LayoutKernel(), method="polynomial")
    expected = pt.branched_sig_kernel(x, y, method="polynomial")
    torch.testing.assert_close(actual, expected)
    for a, b in zip(torch.autograd.grad(actual.sum(), (x, y)),
                    torch.autograd.grad(expected.sum(), (x, y))):
        torch.testing.assert_close(a, b)
    for kernel in (WrongDtypeKernel(), WrongShapeKernel()):
        with pytest.raises(ValueError, match="static_kernel returned"):
            ps.branched_sig_kernel(x, y, static_kernel=kernel, method="polynomial")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("kernel, args", [
    (ps.LinearKernel, ()), (ps.ScaledLinearKernel, (.7,)),
    (ps.ScaledLinearKernel, (0.,)), (ps.RBFKernel, (3.,)),
])
def test_builtin_kernels_match_explicit_increments(monkeypatch, device, dtype, grid, kernel, args):
    class Explicit(kernel):
        pass

    x, y = paths(device, dtype, batch=(3,))
    if grid:
        x, y = y, x
    opts = dict(method="polynomial", return_grid=grid, n_jobs=2)
    ref = Explicit(*args)
    value, state = ps.branched_sig_kernel(x, y, static_kernel=ref, _return_state=True, **opts)
    seed = torch.linspace(-.3, .7, value.numel(), device=device, dtype=dtype).reshape_as(value)
    grads = ps.branched_sig_kernel_backprop(seed, x, y, static_kernel=ref, right_deriv=True, **opts)

    evaluate = kernel.__call__

    def self_only(self, ctx, a, b):
        assert a is b, "cross increments should be evaluated inside the native solver"
        return evaluate(self, ctx, a, b)

    if device == "cpu":
        monkeypatch.setattr(kernel, "__call__", self_only)
    opts["static_kernel"] = kernel(*args)
    actual, saved = ps.branched_sig_kernel(x, y, _return_state=True, **opts)
    tol = 5e-6 if dtype == torch.float32 else 2e-12
    torch.testing.assert_close((actual, saved), (value, state), rtol=tol, atol=tol)
    for left, right, cache in [(True, True, saved), (True, False, None), (False, True, None)]:
        result = ps.branched_sig_kernel_backprop(
            seed, x, y, left_deriv=left, right_deriv=right, _state=cache, **opts)
        expected = (grads[0] if left else None, grads[1] if right else None)
        torch.testing.assert_close(result, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_backward_buffer_validation(device, dtype):
    x, y = paths(device, dtype)
    value, state = ps.branched_sig_kernel(x, y, _return_state=True, method="polynomial")
    other = torch.float64 if dtype == torch.float32 else torch.float32
    with pytest.raises(ValueError, match="same dtype"):
        ps.branched_sig_kernel_backprop(torch.ones_like(value, dtype=other), x, y, method="polynomial")
    with pytest.raises(ValueError, match="batch size"):
        ps.branched_sig_kernel_backprop(x.new_empty(0), x, y, method="polynomial")
    for index, bad in [((0, 0, 0), 2.), ((0, 1, 1), 0.), ((0, 1, 1), float("nan"))]:
        invalid = state.clone()
        invalid[index] = bad
        with pytest.raises(ValueError, match="invalid branched polynomial kernel state"):
            ps.branched_sig_kernel_backprop(torch.ones_like(value), x, y, _state=invalid, method="polynomial")


@pytest.mark.parametrize("device", DEVICES)
def test_empty_transformed_backward(device):
    x, y = paths(device, batch=(0,))
    dx, dy = ps.branched_sig_kernel_backprop(
        x.new_empty(0), x, y, right_deriv=True, time_aug=True, lead_lag=True, method="polynomial")
    assert dx.shape == x.shape and dy.shape == y.shape


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lengths", [(47, 65), (65, 47), (97, 268), (268, 97), (1025, 1027)])
def test_weighted_grid_reverse_with_and_without_saved_state(device, lengths):
    # Exercise both orientations, multiple warps, and more than 48 KiB of diagonals.
    x, y = [torch.linspace(0, end, n, dtype=torch.float64, device=device)[None, :, None].requires_grad_()
            for end, n in zip((.7, -.8), lengths)]
    expected = scalar_reference(x, y)
    weights = torch.sin(torch.arange(expected.numel(), dtype=x.dtype, device=device)).reshape_as(expected)
    reference = torch.autograd.grad(expected, (x, y), weights)
    value, state = ps.branched_sig_kernel(x.detach(), y.detach(), return_grid=True, _return_state=True, method="polynomial")
    torch.testing.assert_close(value, expected, atol=2e-10, rtol=2e-10)
    for saved in (state, None):
        gradients = ps.branched_sig_kernel_backprop(
            weights, x.detach(), y.detach(), return_grid=True, right_deriv=True, _state=saved, method="polynomial")
        for actual, target in zip(gradients, reference):
            torch.testing.assert_close(actual, target, atol=2e-9, rtol=2e-9)


def test_polynomial_highway_target_parity():
    x, y = paths(batch=(3,))
    seed = torch.tensor([.7, -.4, .5], dtype=x.dtype)

    def evaluate():
        value, state = ps.branched_sig_kernel(x, y, _return_state=True, method="polynomial")
        return value, *ps.branched_sig_kernel_backprop(seed, x, y, _state=state, right_deriv=True, method="polynomial")

    reference = evaluate()
    for target in highway_targets().values():
        with force_highway_target(target):
            torch.testing.assert_close(evaluate(), reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_auto_gram_chunks_preserve_weighted_gradients(monkeypatch, device):
    from importlib import import_module

    x, y = [v.requires_grad_() for v in paths(device, batch=(3,))]
    weights = x.new_tensor([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
    reference = pt.branched_sig_kernel_gram(x, y, max_batch=3, method="polynomial")
    gradients = torch.autograd.grad(reference, (x, y), weights)

    class SinglePairKernel(ps.LinearKernel):
        def __call__(self, ctx, a, b):
            assert len(a) == len(b) == 1
            return super().__call__(ctx, a, b)

    monkeypatch.setattr(import_module("pysiglib.kernels.sig_kernel"), "_AUTO_GRAM_BUDGET_BYTES", 1)
    actual = pt.branched_sig_kernel_gram(x, y, static_kernel=SinglePairKernel(), method="polynomial")
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, y), weights), gradients)


@pytest.mark.skipif("cuda" not in DEVICES, reason="CUDA unavailable")
def test_cuda_long_path_workspace_and_recomputation():
    # Odd vertex counts exercise float32 alignment and extended shared memory.
    x = torch.linspace(0., .5, 2305, device="cuda")[None, :, None]
    y = torch.linspace(0., .75, 2307, device="cuda")[None, :, None]
    value, state = ps.branched_sig_kernel(x, y, _return_state=True, method="polynomial")
    torch.testing.assert_close(value, scalar_reference(x[:, [0, -1]], y[:, [0, -1]])[:, -1, -1])
    seed = torch.ones_like(value)
    cached = ps.branched_sig_kernel_backprop(seed, x, y, _state=state, right_deriv=True, method="polynomial")
    recomputed = ps.branched_sig_kernel_backprop(seed, x, y, right_deriv=True, method="polynomial")
    torch.testing.assert_close(cached, recomputed)
    assert all(torch.isfinite(g).all() for g in cached)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lengths", [(2, 1025), (1025, 2), (1, 257), (257, 1)])
def test_rectangular_closed_form_and_gradients(device, lengths):
    x = torch.linspace(0., .7, lengths[0], dtype=torch.float64, device=device)[:, None].requires_grad_()
    y = torch.linspace(0., .8, lengths[1], dtype=torch.float64, device=device)[:, None].requires_grad_()
    actual = pt.branched_sig_kernel(x, y, return_grid=True, method="polynomial")
    expected = scalar_reference(x, y)
    torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-11)
    for a, b in zip(torch.autograd.grad(actual.sum(), (x, y)),
                    torch.autograd.grad(expected.sum(), (x, y))):
        torch.testing.assert_close(a, b, atol=2e-9, rtol=2e-9)


@pytest.mark.skipif("cuda" not in DEVICES, reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_nondefault_stream(dtype):
    x, y = [a.requires_grad_() for a in paths(dtype=dtype, batch=(3,))]
    expected = pt.branched_sig_kernel(x, y, method="polynomial")
    expected_grads = torch.autograd.grad(expected.sum(), (x, y))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        a, b = [v.detach().to("cuda", non_blocking=True).requires_grad_() for v in (x, y)]
        actual = pt.branched_sig_kernel(a, b, method="polynomial")
        grads = torch.autograd.grad(actual.sum(), (a, b))
        # Consume the outputs on the same stream before synchronizing.
        actual = actual.square()
    stream.synchronize()
    torch.testing.assert_close(actual.cpu(), expected.square())
    for a, b in zip(grads, expected_grads):
        torch.testing.assert_close(a.cpu(), b)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_cuda_noncurrent_device():
    with torch.cuda.device(0):
        x, y = paths("cuda:1")
        value = pt.branched_sig_kernel(x.requires_grad_(), y.requires_grad_(), method="polynomial")
        assert value.device == x.device
        assert torch.cuda.current_device() == 0
        for grad in torch.autograd.grad(value.sum(), (x, y)):
            assert grad.device == x.device
        with pytest.raises(ValueError, match="same device"):
            ps.branched_sig_kernel(x, y.to("cuda:0"), method="polynomial")


@pytest.mark.parametrize("device", DEVICES)
def test_jax_ffi_buffer_validation(device):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from pysiglib.jax_api._ffi import _make_ffi_call
    try:
        target = jax.devices("gpu" if device == "cuda" else "cpu")[0]
    except RuntimeError:
        pytest.skip("JAX backend unavailable")
    with jax.default_device(target):
        gram = jnp.zeros((2, 3), dtype=jnp.float32)
        kwargs = dict(dimension=np.int64(1), return_grid=np.bool_(False), n_jobs=np.int64(1))
        for out, state in [
            (jax.ShapeDtypeStruct((1,), gram.dtype), jax.ShapeDtypeStruct((3, 4), gram.dtype)),
            (jax.ShapeDtypeStruct((), gram.dtype), jax.ShapeDtypeStruct((3, 3), gram.dtype)),
            (jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((3, 4), gram.dtype)),
        ]:
            with pytest.raises(Exception, match="invalid shape|unsupported dtype"):
                values = _make_ffi_call("branched_sig_kernel_poly_pde", (gram,), (out, state), kwargs)
                jax.block_until_ready(values)


@pytest.mark.parametrize("device", DEVICES)
def test_empty_gram_and_gradients(device):
    x, y = [v.requires_grad_() for v in paths(device, batch=(3,))]
    for a, b in [(x[:0], y), (x, y[:0])]:
        for grid in (False, True):
            value = pt.branched_sig_kernel_gram(a, b, return_grid=grid, max_batch=1, method="polynomial")
            assert value.shape[:2] == (a.shape[0], b.shape[0])
            for grad in torch.autograd.grad(value.sum(), (x, y)):
                assert torch.count_nonzero(grad) == 0
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import pysiglib.jax_api as pj
    try:
        target = jax.devices("gpu" if device == "cuda" else "cpu")[0]
    except RuntimeError:
        pytest.skip("JAX backend unavailable")
    with jax.default_device(target):
        xj, yj = [jnp.asarray(v.detach().cpu().numpy()) for v in (x, y)]
        for a, b in [(xj[:0], yj), (xj, yj[:0])]:
            fun = lambda a, b: pj.branched_sig_kernel_gram(a, b, max_batch=1, method="polynomial").sum()
            value, grads = jax.jit(jax.value_and_grad(fun, argnums=(0, 1)))(a, b)
            assert float(value) == 0
            for grad in grads:
                assert np.count_nonzero(grad) == 0


@pytest.mark.skipif("cuda" not in DEVICES, reason="CUDA unavailable")
def test_cuda_batch_above_grid_limit():
    batch = 65536
    x = torch.zeros((batch, 2, 1), dtype=torch.float32, device="cuda")
    x[:, 1] = .5
    x.requires_grad_()
    value = pt.branched_sig_kernel(x, x, method="polynomial")
    reference = scalar_reference(x, x)[:, -1, -1]
    torch.testing.assert_close(value, reference)
    grad, = torch.autograd.grad(value.sum(), x)
    expected = torch.autograd.grad(reference.sum(), x)[0][:, 1]
    torch.testing.assert_close(grad[:, 1], expected)
    torch.testing.assert_close(grad[:, 0], -expected)

@pytest.mark.parametrize("device", DEVICES)
def test_large_paths_prefix_bound_and_psd(device):
    generator = torch.Generator(device=device).manual_seed(521)
    x = torch.randn(12, 65, 3, dtype=torch.float64, generator=generator, device=device).cumsum(1)
    x *= torch.logspace(-1, 3, len(x), dtype=x.dtype, device=device)[:, None, None]
    gram = ps.branched_sig_kernel_gram(x, x, max_batch=4, method="polynomial")
    assert gram.min() >= .25 - 1e-10 and gram.max() <= 4 + 1e-10
    assert torch.linalg.eigvalsh(gram).min() >= -1e-10
    torch.testing.assert_close(gram.diagonal(), ps.branched_sig_kernel(x, x, method="polynomial"))

    # The largest self value occurs before the endpoint on this retracing path.
    z = x.new_tensor([[0.], [9.], [-2.], [.5]]).requires_grad_()
    expected = scalar_reference(z, z)
    actual = pt.branched_sig_kernel(z, z, return_grid=True, method="polynomial")
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), z), torch.autograd.grad(expected.sum(), z))


@pytest.mark.parametrize("device", DEVICES)
def test_gram_reuses_each_fit_and_differentiates_transforms(device):
    class CountSelf(ps.LinearKernel):
        count = 0

        def __call__(self, ctx, x, y):
            if x is y:
                self.count += len(x)
            return super().__call__(ctx, x, y)

    x, y = [v.requires_grad_() for v in paths(device, batch=(3,))]
    kernel = CountSelf()
    opts = dict(method="polynomial", time_aug=True, lead_lag=True, end_time=2., static_kernel=kernel)
    gram = pt.branched_sig_kernel_gram(x, y, max_batch=2, **opts)
    assert kernel.count == len(x) + len(y)
    grads = torch.autograd.grad(gram.sum(), (x, y))
    assert kernel.count == 2 * (len(x) + len(y))
    expected = torch.stack([pt.branched_sig_kernel(v.expand_as(x), y, **opts) for v in x])
    torch.testing.assert_close(gram, expected)
    torch.testing.assert_close(grads, torch.autograd.grad(expected.sum(), (x, y)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype, amplitude", [(torch.float32, 1e30), (torch.float64, 1e300)])
def test_linear_products_beyond_dtype_range(device, dtype, amplitude):
    x = torch.tensor([[[0.], [amplitude]], [[0.], [-amplitude]]],
                     dtype=dtype, device=device, requires_grad=True)
    k = pt.branched_sig_kernel_gram(x, x, method="polynomial")
    expected = x.new_tensor([[4., 4/9], [4/9, 4.]])
    torch.testing.assert_close(k, expected)
    assert torch.isfinite(torch.autograd.grad(k.sum(), x)[0]).all()
    torch.testing.assert_close(ps.branched_sig_kernel(x, x, normalize=True, method="polynomial"), x.new_ones(2))
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import pysiglib.jax_api as pj
    try:
        target = jax.devices("gpu" if device == "cuda" else "cpu")[0]
    except RuntimeError:
        pytest.skip("JAX backend unavailable")
    with jax.default_device(target):
        v = jnp.array(x.detach().cpu().numpy())
        value, grad = jax.jit(jax.value_and_grad(lambda a: pj.branched_sig_kernel_gram(a, a, method="polynomial").sum()))(v)
        np.testing.assert_allclose(value, 8 + 8/9, rtol=1e-6)
        assert jnp.isfinite(grad).all()


def rbf_gram(api, path):
    """A normalized RBF Gram matrix and a gradient, which do not change if the paths are translated."""
    options = dict(method="polynomial", normalize=True)
    if api == "torch":
        path = path.clone().requires_grad_()
        gram = pt.branched_sig_kernel_gram(path, path, static_kernel=ps.RBFKernel(2.), **options)
        return gram.detach(), torch.autograd.grad(gram[0, 1], path)[0]
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import pysiglib.jax_api as pj
    kernel = lambda a: pj.branched_sig_kernel_gram(a, a, static_kernel=pj.RBFKernel(2.), **options)
    path = jax.numpy.asarray(path.numpy())
    return tuple(torch.tensor(np.asarray(a)) for a in (kernel(path), jax.grad(lambda a: kernel(a)[0, 1])(path)))


@pytest.mark.parametrize("api, device", [("jax", "cpu"), *(("torch", device) for device in DEVICES)])
@pytest.mark.parametrize("dtype, offset, tol", [(torch.float32, 2.**13, 5e-4), (torch.float64, 2.**27, 1e-11)])
@pytest.mark.parametrize("length", [4, 41])
def test_rbf_translation_invariance(api, device, dtype, offset, tol, length):
    generator = torch.Generator().manual_seed(7)
    # Multiples of 1/64, so that the translation is exact.
    path = torch.randint(-64, 65, (2, length, 2), generator=generator).to(device, dtype) / 64
    expected = rbf_gram("torch", path.double().cpu())
    for actual, value in zip(rbf_gram(api, path + offset), expected):
        torch.testing.assert_close(actual.double().cpu(), value, rtol=tol, atol=tol)
