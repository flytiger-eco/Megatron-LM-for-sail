// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Reuse deterministic failures of the SAIL TE 2.18 grouped-GEMM specializations.
// Successful compilations and TE's fallback kernels stay in the installed library.
#include <dlfcn.h>
#include <nvrtc.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace {
template <class Fn>
Fn next_symbol(const char* name) {
    auto fn = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
    if (!fn) {
        std::fprintf(stderr, "Missing NVRTC symbol %s\n", name);
        std::abort();
    }
    return fn;
}

struct Program {
    std::string source;
    std::string replay_log;
};

struct Cache {
    std::mutex mutex;
    std::unordered_map<nvrtcProgram, Program> programs;
    std::unordered_map<std::string, std::string> failures;
    unsigned long long hits = 0;

    ~Cache() {
        if (!failures.empty()) {
            std::fprintf(stderr, "SAIL_TE_RTC_FAILURE_CACHE signatures=%zu repeats=%llu\n", failures.size(), hits);
        }
    }
};

Cache& cache() {
    static Cache value;
    return value;
}

bool known_failure(const std::string& log) {
    return log.find("nvte_grouped_tensor.hpp") != std::string::npos &&
           (log.find("no member named 'store_full_tile'") != std::string::npos ||
            log.find("no matching constructor") != std::string::npos);
}
}  // namespace

extern "C" nvrtcResult nvrtcCreateProgram(nvrtcProgram* program, const char* source, const char* name,
                                          int n, const char* const* headers, const char* const* includes) {
    static auto original = next_symbol<decltype(&nvrtcCreateProgram)>("nvrtcCreateProgram");
    auto result = original(program, source, name, n, headers, includes);
    if (result == NVRTC_SUCCESS && n == 0 && name && std::strcmp(name, "cutlass_grouped_gemm_rtc.cu") == 0 &&
        source && std::string_view(source).starts_with("#define NVTE_GG_KERNEL_NAME nvte_grouped_gemm3_")) {
        auto& state = cache();
        std::lock_guard guard(state.mutex);
        state.programs.emplace(*program, Program{source, {}});
    }
    return result;
}

extern "C" nvrtcResult nvrtcCompileProgram(nvrtcProgram program, int n, const char* const* options) {
    static auto original = next_symbol<decltype(&nvrtcCompileProgram)>("nvrtcCompileProgram");
    auto& state = cache();
    std::string key;
    {
        std::lock_guard guard(state.mutex);
        auto entry = state.programs.find(program);
        if (entry != state.programs.end()) {
            entry->second.replay_log.clear();
            key = entry->second.source;
            for (int i = 0; i < n; ++i) {
                key.push_back('\0');
                key += options[i];
            }
            auto failure = state.failures.find(key);
            if (failure != state.failures.end()) {
                entry->second.replay_log = failure->second;
                ++state.hits;
                return NVRTC_ERROR_COMPILATION;
            }
        }
    }
    auto result = original(program, n, options);
    if (key.empty() || result != NVRTC_ERROR_COMPILATION) {
        return result;
    }
    static auto log_size = next_symbol<decltype(&nvrtcGetProgramLogSize)>("nvrtcGetProgramLogSize");
    static auto get_log = next_symbol<decltype(&nvrtcGetProgramLog)>("nvrtcGetProgramLog");
    std::size_t size = 0;
    if (log_size(program, &size) == NVRTC_SUCCESS && size > 0) {
        std::string log(size, '\0');
        if (get_log(program, log.data()) == NVRTC_SUCCESS && known_failure(log)) {
            std::lock_guard guard(state.mutex);
            state.failures.emplace(key, log);
        }
    }
    return result;
}

extern "C" nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram program, std::size_t* size) {
    static auto original = next_symbol<decltype(&nvrtcGetProgramLogSize)>("nvrtcGetProgramLogSize");
    auto& state = cache();
    {
        std::lock_guard guard(state.mutex);
        auto entry = state.programs.find(program);
        if (size && entry != state.programs.end() && !entry->second.replay_log.empty()) {
            *size = entry->second.replay_log.size();
            return NVRTC_SUCCESS;
        }
    }
    return original(program, size);
}

extern "C" nvrtcResult nvrtcGetProgramLog(nvrtcProgram program, char* log) {
    static auto original = next_symbol<decltype(&nvrtcGetProgramLog)>("nvrtcGetProgramLog");
    auto& state = cache();
    {
        std::lock_guard guard(state.mutex);
        auto entry = state.programs.find(program);
        if (log && entry != state.programs.end() && !entry->second.replay_log.empty()) {
            const auto& replay = entry->second.replay_log;
            std::memcpy(log, replay.data(), replay.size());
            return NVRTC_SUCCESS;
        }
    }
    return original(program, log);
}

extern "C" nvrtcResult nvrtcDestroyProgram(nvrtcProgram* program) {
    static auto original = next_symbol<decltype(&nvrtcDestroyProgram)>("nvrtcDestroyProgram");
    if (program) {
        auto& state = cache();
        std::lock_guard guard(state.mutex);
        state.programs.erase(*program);
    }
    return original(program);
}
