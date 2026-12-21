#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

namespace {

// Natska-Rule++: static aligned commissioning config, zero heap allocation.
struct alignas(64) CommissioningDroop {
    std::array<std::uint8_t, 124> pad_top{};
    double k1{1.0}; // Adjustable only by commissioning engineer
    std::array<std::uint8_t, 124> pad_bottom{};
};

constexpr double clamp_pct(double v) noexcept {
    return std::clamp(v, 0.0, 100.0);
}

constexpr double natska_from_pressure(double pressure_pct) noexcept {
    return clamp_pct(100.0 - pressure_pct);
}

constexpr double shed_pct_from_droop(double pressure_pct, double k1) noexcept {
    return clamp_pct(k1 * clamp_pct(pressure_pct));
}

constexpr double shed_factor_from_droop(double pressure_pct, double k1) noexcept {
    return clamp_pct(100.0 - shed_pct_from_droop(pressure_pct, k1));
}

} // namespace

int main() {
    constexpr std::array<CommissioningDroop, 3> cases{{
        CommissioningDroop{.k1 = 1.0},
        CommissioningDroop{.k1 = 2.0},
        CommissioningDroop{.k1 = 0.5},
    }};

    constexpr std::array<double, 11> pressures{{
        0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0
    }};

    for (const auto& cfg : cases) {
        std::printf("\n=== Case k1 = %.1f (commissioning-locked) ===\n", cfg.k1);
        std::printf("%10s %12s %12s %13s\n",
                    "Pressure%", "Natska%", "shed_pct%", "shed_factor");
        for (double p : pressures) {
            const double natska = natska_from_pressure(p);
            const double shed_pct = shed_pct_from_droop(p, cfg.k1);
            const double shed_factor = shed_factor_from_droop(p, cfg.k1);
            std::printf("%9.1f%% %11.1f%% %11.1f%% %13.1f\n",
                        p, natska, shed_pct, shed_factor);
        }
    }
    return 0;
}
