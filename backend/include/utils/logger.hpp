#pragma once
#include <spdlog/spdlog.h>

namespace quantmuse {

class Logger {
public:
    static void init() {
        // Basic spdlog initialization
        spdlog::set_level(spdlog::level::info);
        spdlog::set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%l] %v");
    }
};

} // namespace quantmuse
