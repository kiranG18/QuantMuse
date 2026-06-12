#include <gtest/gtest.h>
#include "risk_manager.hpp"

class RiskManagerTest : public ::testing::Test {
protected:
    void SetUp() override {
        quantmuse::RiskManager::RiskLimits limits{
            .max_position_size = 0.1,
            .max_drawdown = 0.2,
            .max_leverage = 2.0,
            .daily_loss_limit = 10000.0,
            .position_concentration = 0.3
        };
        risk_manager_ = std::make_unique<quantmuse::RiskManager>(limits);
    }

    std::unique_ptr<quantmuse::RiskManager> risk_manager_;
};

TEST_F(RiskManagerTest, CheckOrderRisk) {
    quantmuse::Order order("AAPL", quantmuse::OrderSide::BUY, 
                        quantmuse::OrderType::MARKET, 100);
    quantmuse::Portfolio portfolio;
    
    EXPECT_TRUE(risk_manager_->checkOrderRisk(order, portfolio));
} 