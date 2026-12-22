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

#include "../../shared/errors.h"
#include "preparation/cache_io.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

inline constexpr const char* cu_cache_folder_name = "pysiglib_cache";

std::filesystem::path& cuda_cache_dir_storage_();
std::shared_mutex& cuda_cache_dir_mu_();

inline std::filesystem::path get_cuda_cache_dir_() {
	std::shared_lock<std::shared_mutex> lock(cuda_cache_dir_mu_());
	return cuda_cache_dir_storage_();
}

inline void clear_cuda_cache_dir_() {
	std::unique_lock<std::shared_mutex> lock(cuda_cache_dir_mu_());
	cuda_cache_dir_storage_().clear();
}

inline void set_cache_dir_cuda_(const char* dir) {
	std::filesystem::path dir_path = dir;
	if (!std::filesystem::exists(dir_path))
		throw directory_not_found_error("Directory " + std::string(dir) + " does not exist.");
	std::filesystem::path cache_path = dir_path / cu_cache_folder_name;
	if (!std::filesystem::exists(cache_path))
		std::filesystem::create_directories(cache_path);
	std::unique_lock<std::shared_mutex> lock(cuda_cache_dir_mu_());
	cuda_cache_dir_storage_() = std::move(dir_path);
}

inline void set_default_cuda_cache_dir_() {
#ifdef _WIN32
	char* raw_dir = nullptr;
	size_t len = 0;
	const errno_t err = _dupenv_s(&raw_dir, &len, "LOCALAPPDATA");
	std::unique_ptr<char, decltype(&std::free)> dir_guard(raw_dir, &std::free);
	if (err || !dir_guard)
		throw default_cache_dir_error("Failed to get default cache directory.");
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
	std::filesystem::path cache_path = dir_path / cu_cache_folder_name;
	if (!std::filesystem::exists(cache_path))
		std::filesystem::create_directories(cache_path);
	std::unique_lock<std::shared_mutex> lock(cuda_cache_dir_mu_());
	if (cuda_cache_dir_storage_().empty())
		cuda_cache_dir_storage_() = std::move(dir_path);
}

inline void ensure_cuda_cache_dir_() {
	std::filesystem::path dir = get_cuda_cache_dir_();
	if (dir.empty()) {
		set_default_cuda_cache_dir_();
		dir = get_cuda_cache_dir_();
	}
	auto cache_path = dir / cu_cache_folder_name;
	if (!std::filesystem::exists(cache_path))
		std::filesystem::create_directories(cache_path);
}
