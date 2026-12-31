/* Copyright 2026 Daniil Shmelev
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ========================================================================= */

#pragma once

#include "cusig.h"
#include "signature/cu_ew_signature_transform.cuh"

// Parallelism in time. For two consecutive spans u and v of a path,
//     S(uv) = (F_v S(u)) * S(v)
// where F_v is the decay over v. So the spans are computed side by side, each as if it were a path of its own,
// and joined in a binary tree.
namespace cuda_ew {

inline void check_call(int code) {
	if (code != 0) throw coded_runtime_error(code, cusig_last_error_message());
}

// The function of the C interface for T.
template<typename T, typename Float, typename Double>
auto for_type(Float f, Double d) {
	if constexpr (std::is_same_v<T, float>) return f;
	else return d;
}

template<typename T>
void combine(const T* left, const T* right, T* out, uint64_t count, uint64_t dimension, int degree, bool scalar_term) {
	check_call(for_type<T>(sig_combine_cuda_f, sig_combine_cuda_d)(left, right, out, count, dimension, degree, scalar_term));
}

// Writes the gradients of both factors.
template<typename T>
void pull_combine(const T* grads, T* left_grads, T* right_grads, const T* left, const T* right, uint64_t count, uint64_t dimension, int degree, bool scalar_term) {
	check_call(for_type<T>(sig_combine_backprop_cuda_f, sig_combine_backprop_cuda_d)(grads, left_grads, right_grads, left, right, count, dimension, degree, scalar_term));
}

// An array for each node of a tree. The nodes of the level with k nodes are k to 2k - 1. The children of node i
// are 2i and 2i + 1 in the usual numbering, but here node k + r has the children 2k + r and 3k + r, so that all
// first children come before all second ones.
template<typename T>
struct SpanTree {
	T* data;
	uint64_t node_size;

	T* at(uint64_t node) const { return data + node * node_size; }
	T* second(uint64_t k) const { return at(3 * k); }  // the second children of level k
};

// The signatures of a path as the product of those of its spans, without a decay in between.
template<typename T>
void multiply_spans(const SpanTree<T>& tree, const Spans& spans, T* out, uint64_t dimension, int degree, bool scalar_term) {
	for (uint64_t k = spans.count() / 2; k > 0; k /= 2)
		combine(tree.at(2 * k), tree.second(k), k == 1 ? out : tree.at(k), k * spans.paths, dimension, degree, scalar_term);
}

// The decay F over the span of every node, [2 * spans, groups, blocks, 2, block, block]. A group is a path, or all
// paths if they share a decay and a clock.
template<typename T>
struct NodeDecays {
	EwInputs<T> in;
	Spans spans;
	T* decays;
	uint64_t groups, offset;

	template<class Ops>
	__device__ void operator()(const Ops& ops, uint64_t row, uint64_t block, T* scratch) const {
		const EwLayout& layout = in.layout;
		const uint64_t node = row / groups, path = offset + row % groups;
		if (node == 0) return;
		const uint32_t depth = 63 - __clzll(node);  // 2^depth nodes on this level
		const uint64_t begin = spans.reversed(node - (uint64_t(1) << depth)) * spans.steps, end = begin + (spans.steps << (spans.bits - depth));
		ew_flow::forward(ops, in.decay + path * layout.decay_stride + block * layout.matrix(), elapsed(in, path, begin, end), 1,
			decays + (row * layout.blocks() + block) * 2 * layout.matrix(), scratch);
	}
};

// Leaf-span decay F over each leaf span s in 0..spans.count()-1, [spans, groups, blocks, 2, block, block].
template<typename T>
struct LeafDecays {
	EwInputs<T> in;
	Spans spans;
	T* decays;
	uint64_t groups, offset;

	template<class Ops>
	__device__ void operator()(const Ops& ops, uint64_t row, uint64_t block, T* scratch) const {
		const EwLayout& layout = in.layout;
		const uint64_t s = row / groups, path = offset + row % groups;
		const uint64_t begin = s * spans.steps, end = begin + spans.steps;
		ew_flow::forward(ops, in.decay + path * layout.decay_stride + block * layout.matrix(), elapsed(in, path, begin, end), 1,
			decays + (row * layout.blocks() + block) * 2 * layout.matrix(), scratch);
	}
};

template<typename T, int MAX_B, bool Transpose>
__device__ __forceinline__ void apply_fiber_smem_(T* fiber, const T* mat, int blk_sz, uint64_t trail) {
	T vals[MAX_B];
	for (int c = 0; c < blk_sz; ++c) vals[c] = fiber[c * trail];
	for (int i = 0; i < blk_sz; ++i) {
		T sum = T(0);
		for (int c = 0; c < blk_sz; ++c) sum = fma(mat[Transpose ? c * blk_sz + i : i * blk_sz + c], vals[c], sum);
		fiber[i * trail] = sum;
	}
}

template<typename T, bool Transpose>
__device__ __forceinline__ void apply_decay_smem_(
	T* cur, const T* dec, const uint64_t* off, const uint64_t* sz,
	int dim, int degree, int blk_sz, int num_blocks
) {
	const int tid = threadIdx.x, nthreads = blockDim.x;
	if (blk_sz == 1) {
		for (int L = 1; L <= degree; ++L) {
			const uint64_t szL = sz[L], offL = off[L];
			for (uint64_t idx = tid; idx < szL; idx += nthreads) {
				T scale = T(1);
				uint64_t w = idx;
				for (int a = L - 1; a >= 0; --a) {
					const uint64_t q = w / dim;
					scale *= dec[static_cast<uint32_t>(w - q * dim)];
					w = q;
				}
				cur[offL + idx] *= scale;
			}
		}
		__syncthreads();
		return;
	}
	for (int L = 1; L <= degree; ++L) {
		const uint64_t szL = sz[L], offL = off[L];
		T* const lvl = cur + offL;
		uint64_t trail = szL / dim;
		for (int a = 0; a < L; ++a, trail /= dim) {
			const uint64_t fibers = szL / blk_sz, block_span = static_cast<uint64_t>(blk_sz) * trail;
			for (uint64_t f = tid; f < fibers; f += nthreads) {
				const uint64_t lead_blk = f / trail, t = f - lead_blk * trail;
				const uint64_t blk = lead_blk % num_blocks, lead = lead_blk / num_blocks;
				T* const fiber = lvl + (lead * num_blocks + blk) * block_span + t;
				const T* const mat = dec + blk * blk_sz * blk_sz;
				if (blk_sz <= 8) apply_fiber_smem_<T, 8, Transpose>(fiber, mat, blk_sz, trail);
				else apply_fiber_smem_<T, 32, Transpose>(fiber, mat, blk_sz, trail);
			}
			__syncthreads();
		}
	}
}

template<typename T>
__device__ __forceinline__ void init_span_scan_smem_(
	uint64_t* off, uint64_t* sz, T* cur, int dim, int degree, uint64_t width
) {
	if (threadIdx.x == 0) {
		off[0] = 0; sz[0] = 1;
		uint64_t acc = 0, p = static_cast<uint64_t>(dim);
		for (int l = 1; l <= degree; ++l) { off[l] = acc; sz[l] = p; acc += p; p *= static_cast<uint64_t>(dim); }
		off[degree + 1] = acc;
	}
	for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) cur[i] = T(0);
	__syncthreads();
}

template<typename T>
__device__ __forceinline__ void load_span_step_smem_(
	T* rhs, T* dec, const T* src_sig, const T* leaf_decays, uint64_t decay_row,
	uint64_t width, uint64_t num_blocks, uint64_t mat_sz
) {
	for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) rhs[i] = src_sig[i];
	const T* const d_base = leaf_decays + decay_row * num_blocks * 2 * mat_sz;
	for (uint64_t i = threadIdx.x; i < num_blocks * mat_sz; i += blockDim.x) {
		const uint64_t b = i / mat_sz;
		dec[i] = d_base[b * 2 * mat_sz + (i - b * mat_sz)];
	}
	__syncthreads();
}

// Single-kernel fused forward span scan in shared memory: computes `edges` (states before each span)
// and optionally the final full-path signature (`final_out` when non-null).
template<typename T>
__global__ void ew_span_scan_fwd_ker(
	EwLayout layout, Spans spans, const T* __restrict__ span_sigs, const T* __restrict__ leaf_decays,
	T* __restrict__ edges, T* __restrict__ final_out, uint64_t groups, uint64_t width, int degree,
	bool final_scalar_term, uint64_t batch_offset, uint64_t count
) {
	const uint64_t local_p = cuda_batch_index();
	if (local_p >= count) return;
	const uint64_t path = batch_offset + local_p, mat_sz = layout.matrix();
	const int tid = threadIdx.x, nthreads = blockDim.x;
	const int dim = static_cast<int>(layout.dimension), blk_sz = static_cast<int>(layout.block), num_blocks = static_cast<int>(layout.blocks());

	__shared__ uint64_t off[17], sz[17];
	extern __shared__ double raw_smem[];
	T* const cur = reinterpret_cast<T*>(raw_smem), * const rhs = cur + width, * const dec = rhs + width;
	init_span_scan_smem_(off, sz, cur, dim, degree, width);

	const uint64_t C = spans.count(), g = groups == 1 ? 0 : path;
	for (uint64_t s = 0; s < C; ++s) {
		const uint64_t task = spans.reversed(s) * spans.paths + path;
		if (edges != nullptr) for (uint64_t i = tid; i < width; i += nthreads) edges[task * width + i] = cur[i];
		if (s + 1 == C && final_out == nullptr) break;
		load_span_step_smem_(rhs, dec, span_sigs + task * width, leaf_decays, s * groups + g, width, num_blocks, mat_sz);
		if (s > 0) {
			apply_decay_smem_<T, false>(cur, dec, off, sz, dim, degree, blk_sz, num_blocks);
			for (int L = degree; L >= 1; --L) {
				const uint64_t szL = sz[L], offL = off[L];
				for (uint64_t idx = tid; idx < szL; idx += nthreads) {
					T sum = cur[offL + idx] + rhs[offL + idx];
					for (int i = 1; i < L; ++i) {
						const uint64_t szj = sz[L - i], wi = idx / szj;
						sum = fma(cur[off[i] + wi], rhs[off[L - i] + (idx - wi * szj)], sum);
					}
					cur[offL + idx] = sum;
				}
				__syncthreads();
			}
		}
		else {
			for (uint64_t i = tid; i < width; i += nthreads) cur[i] = rhs[i];
			__syncthreads();
		}
	}
	if (final_out != nullptr) {
		const uint64_t sc = final_scalar_term ? 1 : 0;
		T* const dst = final_out + path * (width + sc);
		if (final_scalar_term && tid == 0) dst[0] = T(1);
		for (uint64_t i = tid; i < width; i += nthreads) dst[sc + i] = cur[i];
	}
}

// Single-kernel fused backward span scan in shared memory: computes `out` (gradients of states after each span).
template<typename T>
__global__ void ew_span_scan_bwd_ker(
	EwLayout layout, Spans spans, const T* __restrict__ span_sigs, const T* __restrict__ span_grads,
	const T* __restrict__ leaf_decays, T* __restrict__ out, uint64_t groups, uint64_t width, int degree,
	uint64_t batch_offset, uint64_t count
) {
	const uint64_t local_p = cuda_batch_index();
	if (local_p >= count) return;
	const uint64_t path = batch_offset + local_p, mat_sz = layout.matrix();
	const int tid = threadIdx.x, nthreads = blockDim.x;
	const int dim = static_cast<int>(layout.dimension), blk_sz = static_cast<int>(layout.block), num_blocks = static_cast<int>(layout.blocks());

	__shared__ uint64_t off[17], sz[17];
	extern __shared__ double raw_smem[];
	T* const cur = reinterpret_cast<T*>(raw_smem), * const rhs = cur + width, * const dec = rhs + width;
	init_span_scan_smem_(off, sz, cur, dim, degree, width);

	const uint64_t C = spans.count(), g = groups == 1 ? 0 : path;
	for (uint64_t s = C; s-- > 0;) {
		const uint64_t task = spans.reversed(s) * spans.paths + path;
		for (uint64_t i = tid; i < width; i += nthreads) out[task * width + i] = cur[i];
		if (s == 0) break;
		load_span_step_smem_(rhs, dec, span_sigs + task * width, leaf_decays, s * groups + g, width, num_blocks, mat_sz);
		for (int L = 1; L < degree; ++L) {
			const uint64_t szL = sz[L], offL = off[L];
			for (uint64_t wi = tid; wi < szL; wi += nthreads) {
				T acc = cur[offL + wi];
				for (int j = 1; j <= degree - L; ++j) {
					const uint64_t szj = sz[j];
					const T* const a_row = cur + off[L + j] + wi * szj, * const r_j = rhs + off[j];
					for (uint64_t wj = 0; wj < szj; ++wj) acc = fma(a_row[wj], r_j[wj], acc);
				}
				cur[offL + wi] = acc;
			}
			__syncthreads();
		}
		apply_decay_smem_<T, true>(cur, dec, off, sz, dim, degree, blk_sz, num_blocks);
		const T* const src_grd = span_grads + task * width;
		for (uint64_t i = tid; i < width; i += nthreads) cur[i] += src_grd[i];
		__syncthreads();
	}
}

// Finds the states before the spans of a path from the signatures of the spans, or the gradients of the states
// after the spans from those of the states before each of them, taking only this span into account. Both are
// scans over the tree, or a single fused shared-memory kernel when the state fits in shared memory.
// Signatures have no scalar term here.
template<typename T>
class SpanScan {
	const EwInputs<T>& in_;
	Spans spans_;
	uint64_t width_, groups_, offset_;
	bool fused_;
	size_t smem_bytes_;
	T *decays_, *scratch_, *product_, *unused_, *grads_;
	cudaStream_t stream_;

	// The decays of k nodes starting at `node`
	Transform<T> decay(uint64_t node) const {
		const EwLayout& layout = in_.layout;
		return { layout, decays_ + node * groups_ * layout.blocks() * 2 * layout.matrix(), 2 * layout.matrix(), 1, groups_ == 1 ? spans_.paths : 1, nullptr, false };
	}
	uint64_t size(uint64_t k) const { return k * spans_.paths * width_; }

	// out = (F_v S(u)) * S(v) for k pairs of `states` S(u) and nodes v
	void append(const T* states, uint64_t node, uint64_t k, T* out) const {
		const uint64_t count = k * spans_.paths;
		transform_rows<false>(decay(node), one_row<const T>(states, width_, count), one_row(product_, width_, count), in_.degree, stream_);
		combine(product_, signatures.at(node), out, count, in_.layout.dimension, in_.degree, false);
	}

	// Adds the gradients of S(u) in append() to `out`, given those of its output. These can be the same.
	void pull_append(const T* grads, uint64_t node, uint64_t k, T* out) const {
		const uint64_t count = k * spans_.paths;
		const T* const right = signatures.at(node);
		// The gradient of the first factor does not depend on it, and that of the second is not used
		pull_combine(grads, product_, unused_, right, right, count, in_.layout.dimension, in_.degree, false);
		transform_rows<true>(decay(node), one_row<const T>(product_, width_, count), one_row(product_, width_, count), in_.degree, stream_);
		add_values(product_, out, size(k), stream_);
	}

public:
	SpanTree<T> signatures;
	T* edges;  // a state or gradient per span, [tasks, width]

	// For the paths offset to offset + spans.paths. Takes no memory if there is a single span.
	SpanScan(const EwInputs<T>& in, uint64_t offset, const Spans& spans, bool backward, Arena<T>& arena, cudaStream_t stream) :
		in_(in), spans_(spans), width_(in.rows.size - 1), groups_(in.layout.batch_tables ? spans.paths : 1), offset_(offset), stream_(stream)
	{
		smem_bytes_ = (2 * width_ + in.layout.decay_size()) * sizeof(T);
		fused_ = spans.bits != 0 && in.layout.block <= 32 && smem_bytes_ <= CUDA_BASE_DYNAMIC_SMEM;
		const uint64_t used = spans.bits == 0 ? 0 : 1;
		if (fused_) {
			const uint64_t leaves = spans.count();
			scratch_ = arena.take(table_scratch<T>(in.layout, leaves * groups_, false));
			decays_ = arena.take(leaves * groups_, 2 * in.layout.decay_size());
			// Place leaf span signatures at offset 0 (span_signatures() returns signatures.data when fused)
			signatures = { arena.take(leaves * spans.paths, width_), spans.paths * width_ };
			product_ = unused_ = nullptr;
			grads_ = arena.take(backward * spans.tasks(), width_);
			edges = arena.take(spans.tasks(), width_);
		}
		else {
			const uint64_t nodes = used * 2 * spans.count();
			scratch_ = arena.take(used * table_scratch<T>(in.layout, nodes * groups_, false));
			decays_ = arena.take(nodes * groups_, 2 * in.layout.decay_size());
			signatures = { arena.take(nodes * spans.paths, width_), spans.paths * width_ };
			product_ = arena.take(nodes / 4 * spans.paths, width_);
			unused_ = arena.take(backward * nodes / 4 * spans.paths, width_);
			grads_ = arena.take(backward * used * spans.tasks(), width_);
			edges = arena.take(used * spans.tasks(), width_);
		}
	}

	static size_t values(const EwInputs<T>& in, uint64_t count, bool backward) {
		Arena<T> arena;
		SpanScan(in, 0, in.spans(count), backward, arena, nullptr);
		return arena.used;
	}

	T* span_signatures() const { return fused_ ? signatures.data : signatures.at(spans_.count()); }
	T* span_grads() const { return grads_; }

	// Joins the signatures of the spans, once those are in span_signatures().
	void join() const {
		if (fused_) {
			launch_tables<T, ew_flow::FORWARD_SCRATCH>(in_.layout, spans_.count() * groups_, scratch_, LeafDecays<T>{ in_, spans_, decays_, groups_, offset_ }, stream_);
			return;
		}
		launch_tables<T, ew_flow::FORWARD_SCRATCH>(in_.layout, 2 * spans_.count() * groups_, scratch_, NodeDecays<T>{ in_, spans_, decays_, groups_, offset_ }, stream_);
		for (uint64_t k = spans_.count() / 2; k > 1; k /= 2) append(signatures.at(2 * k), 3 * k, k, signatures.at(k));
	}

	// Writes the states before all spans to `edges` (and optionally the final signature to `final_out`).
	void starts(T* final_out = nullptr) const {
		if (fused_) {
			const unsigned int threads = static_cast<unsigned int>(std::clamp<uint64_t>((width_ + 31) / 32 * 32, 32, 256));
			for (uint64_t off = 0; off < spans_.paths;) {
				const auto chunk = make_cuda_batch_grid_chunk(1, spans_.paths, off);
				ew_span_scan_fwd_ker<T><<<chunk.grid, threads, smem_bytes_, stream_>>>(
					in_.layout, spans_, signatures.data, decays_, final_out ? nullptr : edges, final_out,
					groups_, width_, in_.degree, in_.rows.skip == 0, chunk.offset, chunk.size);
				off += chunk.size;
			}
			return;
		}
		fill_zero(edges, size(1), stream_);
		for (uint64_t k = 1; k < spans_.count(); k *= 2) append(edges, 2 * k, k, edges + size(k));
	}

	// Writes the gradients of the states after all spans, given span_grads(), which this overwrites.
	void ends(T* out) const {
		if (fused_) {
			const unsigned int threads = static_cast<unsigned int>(std::clamp<uint64_t>((width_ + 31) / 32 * 32, 32, 256));
			for (uint64_t off = 0; off < spans_.paths;) {
				const auto chunk = make_cuda_batch_grid_chunk(1, spans_.paths, off);
				ew_span_scan_bwd_ker<T><<<chunk.grid, threads, smem_bytes_, stream_>>>(
					in_.layout, spans_, signatures.data, grads_, decays_, out,
					groups_, width_, in_.degree, chunk.offset, chunk.size);
				off += chunk.size;
			}
			return;
		}
		// The gradients of k nodes replace those of their first children
		for (uint64_t k = spans_.count() / 2; k > 1; k /= 2) pull_append(grads_ + size(k), 2 * k, k, grads_);
		fill_zero(out, size(1), stream_);
		for (uint64_t k = 1; k < spans_.count(); k *= 2) {
			copy_values(out, out + size(k), size(k), stream_);
			copy_values(grads_ + size(k), out, size(k), stream_);
			pull_append(out + size(k), 3 * k, k, out);
		}
	}
};

}  // namespace cuda_ew
