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

// Finds the states before the spans of a path from the signatures of the spans, or the gradients of the states
// after the spans from those of the states before each of them, taking only this span into account. Both are
// scans over the tree. Signatures have no scalar term here.
template<typename T>
class SpanScan {
	const EwInputs<T>& in_;
	Spans spans_;
	uint64_t width_, groups_, offset_;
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
		const uint64_t used = spans.bits == 0 ? 0 : 1, nodes = used * 2 * spans.count();
		scratch_ = arena.take(used * table_scratch<T>(in.layout, nodes * groups_, false));
		decays_ = arena.take(nodes * groups_, 2 * in.layout.decay_size());
		signatures = { arena.take(nodes * spans.paths, width_), spans.paths * width_ };
		product_ = arena.take(nodes / 4 * spans.paths, width_);
		unused_ = arena.take(backward * nodes / 4 * spans.paths, width_);
		grads_ = arena.take(backward * used * spans.tasks(), width_);
		edges = arena.take(used * spans.tasks(), width_);
	}

	static size_t values(const EwInputs<T>& in, uint64_t count, bool backward) {
		Arena<T> arena;
		SpanScan(in, 0, in.spans(count), backward, arena, nullptr);
		return arena.used;
	}

	T* span_signatures() const { return signatures.at(spans_.count()); }
	T* span_grads() const { return grads_; }

	// Joins the signatures of the spans, once those are in span_signatures().
	void join() const {
		launch_tables<T, ew_flow::FORWARD_SCRATCH>(in_.layout, 2 * spans_.count() * groups_, scratch_, NodeDecays<T>{ in_, spans_, decays_, groups_, offset_ }, stream_);
		for (uint64_t k = spans_.count() / 2; k > 1; k /= 2) append(signatures.at(2 * k), 3 * k, k, signatures.at(k));
	}

	// Writes the states before all spans to `edges`.
	void starts() const {
		fill_zero(edges, size(1), stream_);
		for (uint64_t k = 1; k < spans_.count(); k *= 2) append(edges, 2 * k, k, edges + size(k));
	}

	// Writes the gradients of the states after all spans, given span_grads(), which this overwrites.
	void ends(T* out) const {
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
