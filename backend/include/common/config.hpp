#pragma once
#include <string>
#include <vector>
#include "risk_manager.hpp"

namespace quantmuse {

class Config {
public:
    Config(const std::string& config_file) {
        // Initialize default configuration
        symbols_ = {"AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"};
        position_size_limit_ = 0.1; // 10% max position
        
        risk_limits_.max_position_size = 0.15;
        risk_limits_.max_drawdown = 0.20;
        risk_limits_.max_leverage = 2.0;
        risk_limits_.daily_loss_limit = 50000.0;
        risk_limits_.position_concentration = 0.25;
    }

    const std::vector<std::string>& getSymbols() const {
        return symbols_;
    }

    const RiskManager::RiskLimits& getRiskLimits() const {
        return risk_limits_;
    }

    double getPositionSizeLimit() const {
        return position_size_limit_;
    }

private:
    std::vector<std::string> symbols_;
    RiskManager::RiskLimits risk_limits_;
    double position_size_limit_;
};

} // namespace quantmuse
