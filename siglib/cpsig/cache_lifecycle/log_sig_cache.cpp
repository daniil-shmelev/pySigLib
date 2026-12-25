/* Copyright 2025 Daniil Shmelev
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

#include "common/cppch.h"
#include "cpsig.h"
#include "common/macros.h"
#include "log_sig_cache.h"
#include "disk_cache.h"
#include "locked_cache_registry.h"
#include "cp_branched_cache.h"
#include "cp_branched_log_cache.h"
#include "cp_branched_sig_coef_cache.h"
#include "preparation/log_sig/bch_cache.h"
#include "preparation/log_sig/lyndon_words.h"

void clear_sig_poly_table_cache();
void clear_branched_poly_table_cache();

const char* cache_folder_name = "pysiglib_cache";

namespace {
using LogSigCacheRegistry = LockedCacheRegistry<
	std::pair<uint64_t, uint64_t>,
	LogSigCache,
	PairHash>;

LogSigCacheRegistry& log_sig_cache_registry() {
	static LogSigCacheRegistry r;
	return r;
}
void clear_log_sig_cache() {
	log_sig_cache_registry().clear();
}
}  // anonymous namespace

static std::filesystem::path cache_dir;
static std::shared_mutex cache_dir_mu;

std::filesystem::path get_cache_dir() {
	{
		std::shared_lock rlk(cache_dir_mu);
		if (!cache_dir.empty())
			return cache_dir;
	}
	set_default_cache_dir();
	std::shared_lock rlk(cache_dir_mu);
	return cache_dir;
}

void set_cache_dir_(const char* dir) {
	std::filesystem::path dir_path = dir;
	if (!std::filesystem::exists(dir_path)) {
		throw directory_not_found_error("Directory " + std::string(dir) + " does not exist.");
	}
	std::filesystem::path pysiglib_cache_path = dir_path / cache_folder_name;
	if (!std::filesystem::exists(pysiglib_cache_path)) {
		std::filesystem::create_directories(pysiglib_cache_path);
	}
	std::unique_lock lk(cache_dir_mu);
	cache_dir = dir_path;
}

void set_default_cache_dir() {
#ifdef _WIN32
	char* raw_dir = nullptr;
	size_t len = 0;

	const errno_t err = _dupenv_s(&raw_dir, &len, "LOCALAPPDATA");
	std::unique_ptr<char, decltype(&std::free)> dir_guard(raw_dir, &std::free);

	if (err || !dir_guard) {
		throw default_cache_dir_error("Failed to get default cache directory.");
	}

	std::filesystem::path dir_path = dir_guard.get();
#elif __APPLE__
	const char* home = std::getenv("HOME");
	if (!home)
		throw default_cache_dir_error("$HOME is not set; cannot determine default cache directory.");
	std::filesystem::path dir_path = std::string(home) + "/Library/Caches";
#else
	const char* home = std::getenv("HOME");
	if (!home)
		throw default_cache_dir_error("$HOME is not set; cannot determine default cache directory.");
	std::filesystem::path dir_path = std::string(home) + "/.cache";
#endif

	std::filesystem::path pysiglib_cache_path = dir_path / cache_folder_name;
	if (!std::filesystem::exists(pysiglib_cache_path)) {
		std::filesystem::create_directories(pysiglib_cache_path);
	}

	// Only install if still unset: don't clobber an explicit set_cache_dir_().
	{
		std::unique_lock lk(cache_dir_mu);
		if (cache_dir.empty())
			cache_dir = dir_path;
	}
}

void prepare_basis_cache(uint64_t dimension, uint64_t degree, LogSigMethod method, bool use_disk) {
	if (method == LogSigMethod::Expanded)
		return;
	const std::pair<uint64_t, uint64_t> key(dimension, degree);
	auto& reg = log_sig_cache_registry();
	if (reg.find_if(key, [method](const LogSigCache& cache) { return cache.supports(method); }))
		return;

	const auto cache_directory = use_disk
		? get_cache_dir() / cache_folder_name
		: std::filesystem::path{};
	auto built = std::make_shared<LogSigCache>(
		dimension, degree, method, cache_directory, use_disk);
	reg.insert_or_replace_if(
		key,
		std::move(built),
		[method](const LogSigCache& existing) { return !existing.supports(method); });
}

std::shared_ptr<const LogSigCache> get_log_sig_cache(
	uint64_t dimension,
	uint64_t degree,
	LogSigMethod method
) {
	const std::pair<uint64_t, uint64_t> key(dimension, degree);
	auto& reg = log_sig_cache_registry();
	if (auto cached = reg.find_if(
		key,
		[method](const LogSigCache& cache) { return cache.supports(method); }))
		return cached;

	if (method == LogSigMethod::DirectBCH)
		throw cache_not_found_error("Could not find BCH cache");

	BasisCache disk_basis;
	const auto cache_directory = get_cache_dir() / cache_folder_name;
	if (!read_log_sig_basis_cache(
		cache_directory, dimension, degree, disk_basis)
		|| !disk_basis.supports(method))
		throw cache_not_found_error("Could not find basis cache");
	const LogSigMethod loaded_method = disk_basis.method;
	auto cache = std::make_shared<LogSigCache>(
		dimension, degree, loaded_method, cache_directory, true);
	return reg.insert_or_replace_if(
		key,
		std::move(cache),
		[loaded_method](const LogSigCache& existing) {
			return !existing.supports(loaded_method);
		});
}

std::shared_ptr<const BasisCache> get_basis_cache(
	uint64_t dimension,
	uint64_t degree,
	LogSigMethod method
) {
	auto log_cache = get_log_sig_cache(dimension, degree, method);
	const BasisCache& basis = log_cache->basis(method);
	return std::shared_ptr<const BasisCache>(std::move(log_cache), &basis);
}

std::shared_ptr<const BchCache> get_bch_cache(
	uint64_t dimension,
	uint64_t degree
) {
	auto log_cache = get_log_sig_cache(dimension, degree, LogSigMethod::DirectBCH);
	const BchCache& bch = log_cache->bch();
	return std::shared_ptr<const BchCache>(std::move(log_cache), &bch);
}

void clear_cache_(bool use_disk) {
	clear_log_sig_cache();
	clear_branched_sig_coef_cache();
	clear_branched_log_sig_cache();
	clear_branched_sig_cache();
	clear_sig_poly_table_cache();
	clear_branched_poly_table_cache();

	if (use_disk) {
		auto dir = get_cache_dir();
		std::filesystem::remove_all(dir / cache_folder_name);
	}
}

extern "C" {
	CPSIG_API const char* cpsig_last_error_message() noexcept {
		return get_pysiglib_last_error();
	}

	CPSIG_API int set_cache_dir(const char* dir) noexcept {
		SAFE_CALL(set_cache_dir_(dir));
	}

	CPSIG_API int prepare_log_sig(uint64_t dimension, uint64_t degree, int method, bool use_disk) noexcept {
		SAFE_CALL(
			const LogSigMethod parsed = parse_log_sig_method(method);
			prepare_basis_cache(dimension, degree, parsed, use_disk);
		);
	}

	CPSIG_API int clear_cache(bool use_disk) noexcept {
		SAFE_CALL(clear_cache_(use_disk));
	}

	CPSIG_API void cpsig_shutdown() noexcept {
		try { clear_log_sig_cache();                                     } catch (...) {}
		try { clear_branched_sig_coef_cache();                            } catch (...) {}
		try { clear_branched_log_sig_cache();                             } catch (...) {}
		try { clear_branched_sig_cache();                                } catch (...) {}
		try { clear_branched_poly_table_cache(); } catch (...) {}
		try { clear_sig_poly_table_cache();                              } catch (...) {}
		try { std::unique_lock lk(cache_dir_mu);   cache_dir.clear();    } catch (...) {}
	}

}
