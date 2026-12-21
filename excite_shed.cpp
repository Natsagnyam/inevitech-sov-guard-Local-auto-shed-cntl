#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

namespace {

enum class DroopBand : std::uint8_t {
    NOMINAL, // < 10%
    MILD,    // 10-30%
    MID,     // ~50%
    HARD     // 90-100%
};

struct DroopPolicy {
    DroopBand band{DroopBand::NOMINAL};
    int batch_concurrency_cap{64};
    bool allow_retries_prefetch{true};
    bool reject_batch_at_edge{false};
};

// Maps normalized pressure [0..100] with hysteresis to avoid band chatter.
constexpr DroopPolicy evaluate_droop(int pressure_pct, DroopBand prev_band) noexcept {
    const int p = std::clamp(pressure_pct, 0, 100);
    DroopBand next = prev_band;

    if (p >= 90) {
        next = DroopBand::HARD;
    } else if (p >= 50 && !(prev_band == DroopBand::HARD && p > 82)) {
        next = DroopBand::MID;
    } else if (p >= 10 && !(prev_band == DroopBand::MID && p > 42)) {
        next = DroopBand::MILD;
    } else if (p < 8) {
        next = DroopBand::NOMINAL;
    }

    switch (next) {
        case DroopBand::NOMINAL:
            return {next, 64, true, false};
        case DroopBand::MILD:
            return {next, 32, true, false};
        case DroopBand::MID:
            return {next, 16, false, false};
        case DroopBand::HARD:
            return {next, 0, false, true};
    }
    return {DroopBand::HARD, 0, false, true};
}

struct alignas(64) NodeSlot {
    std::array<std::uint8_t, 124> pad_top{};
    std::uint64_t chain_hash{0xCBF29CE484222325ULL}; // FNV-1a local provenance seed
    std::int32_t lag_state_q15{0};
    std::uint32_t admitted_jobs{0};
    std::uint32_t paced_jobs{0};
    std::uint32_t shed_jobs{0};
    DroopBand droop_band{DroopBand::NOMINAL};
    std::array<std::uint8_t, 124> pad_bottom{};
};

enum class Decision : std::uint8_t { ADMIT, PACE, SHED };

constexpr std::uint64_t mix_hash(std::uint64_t h, std::uint64_t x) noexcept {
    h ^= x;
    h *= 0x100000001B3ULL;
    return h;
}

constexpr int compute_pressure_pct(int gpu_util_pct, int temp_c, bool interactive_active) noexcept {
    const int thermal_pct = (temp_c <= 65) ? 0 : ((temp_c - 65) * 100) / 25;
    const int vdi_boost = interactive_active ? 10 : 0;
    const int base = (gpu_util_pct < 45) ? (gpu_util_pct / 4) : gpu_util_pct;
    const int raw = std::max(base, thermal_pct) + vdi_boost;
    return std::clamp(raw, 0, 100);
}

// Lead-lag style pressure estimator paired with AVR-style droop admission policy.
constexpr Decision govern_batch_job(
    NodeSlot& s,
    int gpu_util_pct,
    int temp_c,
    bool interactive_active,
    std::uint64_t job_id,
    DroopPolicy& out_policy
) noexcept {
    const std::int32_t target_q15 = gpu_util_pct * 327; // ~Q15 scale
    const std::int32_t prev = s.lag_state_q15;
    const std::int32_t next = prev + ((target_q15 - prev) >> 2); // deterministic shift lag
    const std::int32_t lead_pressure = next + ((next - prev) * 2);

    s.lag_state_q15 = next;

    const int pressure_pct = compute_pressure_pct(gpu_util_pct, temp_c, interactive_active);
    out_policy = evaluate_droop(pressure_pct, s.droop_band);
    s.droop_band = out_policy.band;

    Decision d = Decision::ADMIT;
    if (out_policy.reject_batch_at_edge || temp_c >= 85 ||
        (interactive_active && lead_pressure > (85 * 327))) {
        d = Decision::SHED;
        ++s.shed_jobs;
    } else if (out_policy.band == DroopBand::MID || temp_c >= 78 ||
               (interactive_active && lead_pressure > (70 * 327))) {
        d = Decision::PACE;
        ++s.paced_jobs;
    } else {
        ++s.admitted_jobs;
    }

    s.chain_hash = mix_hash(s.chain_hash, job_id);
    s.chain_hash = mix_hash(s.chain_hash, static_cast<std::uint64_t>(d));
    s.chain_hash = mix_hash(s.chain_hash, static_cast<std::uint64_t>(out_policy.band));
    return d;
}

const char* decision_name(Decision d) noexcept {
    switch (d) {
        case Decision::ADMIT: return "ADMIT";
        case Decision::PACE:  return "PACE";
        case Decision::SHED:  return "SHED";
    }
    return "SHED";
}

const char* band_name(DroopBand b) noexcept {
    switch (b) {
        case DroopBand::NOMINAL: return "NOMINAL";
        case DroopBand::MILD:    return "MILD";
        case DroopBand::MID:     return "MID";
        case DroopBand::HARD:    return "HARD";
    }
    return "HARD";
}

} // namespace

int main() {
    NodeSlot node{};
    const int utils[] = {35, 58, 74, 88, 92, 64, 42};
    const int temps[] = {56, 65, 76, 82, 86, 79, 68};

    for (std::size_t i = 0; i < 7; ++i) {
        const bool vr_active = (i >= 2 && i <= 4);
        DroopPolicy policy{};
        const Decision d = govern_batch_job(node, utils[i], temps[i], vr_active, 1000ULL + i, policy);
        std::printf(
            "tick=%zu util=%d%% temp=%dC vdi=%d band=%-7s cap=%2d retry=%d edge_429=%d -> %-5s hash=0x%016llx\n",
            i, utils[i], temps[i], vr_active ? 1 : 0,
            band_name(policy.band), policy.batch_concurrency_cap,
            policy.allow_retries_prefetch ? 1 : 0,
            policy.reject_batch_at_edge ? 1 : 0,
            decision_name(d),
            static_cast<unsigned long long>(node.chain_hash)
        );
    }
    std::printf("summary: admitted=%u paced=%u shed=%u\n",
                node.admitted_jobs, node.paced_jobs, node.shed_jobs);
    return 0;
}
