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

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cpsig {

template<typename Elem, uint64_t StackCap>
struct SmallBuf {
	static constexpr uint64_t stack_cap = StackCap > 0 ? StackCap : 1;
	alignas(alignof(Elem) > 64 ? alignof(Elem) : 64) Elem stack[stack_cap];
	std::unique_ptr<Elem[]> heap;
	Elem* ptr = stack;

	explicit SmallBuf(uint64_t count) {
		if (count > stack_cap) {
			heap = std::make_unique<Elem[]>(count);
			ptr = heap.get();
		}
	}

	SmallBuf(const SmallBuf&) = delete;
	SmallBuf& operator=(const SmallBuf&) = delete;

	Elem* data() noexcept { return ptr; }
	const Elem* data() const noexcept { return ptr; }
	Elem& operator[](uint64_t i) noexcept { return ptr[i]; }
	const Elem& operator[](uint64_t i) const noexcept { return ptr[i]; }
};

template<typename Elem, uint64_t StackBytes>
using SmallByteBuf = SmallBuf<
	Elem,
	StackBytes >= sizeof(Elem) ? (StackBytes / sizeof(Elem)) : 1
>;

}  // namespace cpsig
