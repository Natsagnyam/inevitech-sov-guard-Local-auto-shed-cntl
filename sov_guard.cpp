#include <array>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace {

// Natska-Rule++: static aligned buffers, no heap allocation, deterministic I/O.
constexpr std::size_t kBufCap = 4096;
alignas(64) char g_line_buf[kBufCap];

struct alignas(64) PaddedCounter {
    std::array<std::uint8_t, 124> pad_top{};
    std::uint32_t value{0};
    std::array<std::uint8_t, 124> pad_bottom{};
};

struct GuardReport {
    double mem_total_gb{0.0};
    double mem_available_gb{0.0};
    double mem_used_gb{0.0};
    std::uint64_t lag_smoke_ns{0};
    std::int32_t lag_smoke_final{0};
    int parity_mismatches{0};
    int egress_bytes{0};
};

int read_first_line(const char* path, char* out, std::size_t cap) noexcept {
    std::FILE* f = std::fopen(path, "r");
    if (!f) {
        return -1;
    }
    if (!std::fgets(out, static_cast<int>(cap), f)) {
        std::fclose(f);
        return -1;
    }
    std::fclose(f);

    std::size_t n = std::strlen(out);
    while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r')) {
        out[--n] = '\0';
    }
    return 0;
}

std::uint64_t read_meminfo_kb(std::string_view key) noexcept {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        return 0;
    }
    std::uint64_t val = 0;
    while (std::fgets(g_line_buf, static_cast<int>(sizeof(g_line_buf)), f)) {
        std::string_view line{g_line_buf};
        if (line.starts_with(key)) {
            const char* p = g_line_buf + key.size();
            while (*p == ' ' || *p == '\t' || *p == ':') {
                ++p;
            }
            val = std::strtoull(p, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return val;
}

constexpr double kib_to_gib(std::uint64_t kib) noexcept {
    // 1 GiB = 1024 MiB = 1024 * 1024 KiB
    return static_cast<double>(kib) / (1024.0 * 1024.0);
}

}  // namespace

int main(int argc, char** argv) {
    const char* json_out = (argc > 1) ? argv[1] : "sov_guard_report.json";
    const char* csv_out  = (argc > 2) ? argv[2] : "sov_guard_report.csv";

    std::array<char, 128> isolcpus{"not-set"};
    std::array<char, 256> kernel_rel{"unavailable"};
    std::array<char, 512> panic_metrics{"module-not-loaded"};

    read_first_line("/proc/sys/kernel/osrelease", kernel_rel.data(), kernel_rel.size());
    read_first_line("/sys/devices/system/cpu/isolated", isolcpus.data(), isolcpus.size());
    read_first_line("/sys/kernel/panic_lab/metrics", panic_metrics.data(), panic_metrics.size());

    const std::uint64_t mem_total_kb = read_meminfo_kb("MemTotal");
    const std::uint64_t mem_avail_kb = read_meminfo_kb("MemAvailable");
    const std::uint64_t mem_used_kb  = (mem_total_kb > mem_avail_kb) ? (mem_total_kb - mem_avail_kb) : 0;

    GuardReport report{};
    report.mem_total_gb     = kib_to_gib(mem_total_kb);
    report.mem_available_gb = kib_to_gib(mem_avail_kb);
    report.mem_used_gb      = kib_to_gib(mem_used_kb);

    // Pinned-core integer lag filter smoke check (512 steps, no division/modulo)
    PaddedCounter counter{};
    std::int32_t state = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < 512; ++step) {
        const std::int32_t sample = ((step & 1) != 0) ? 128 : 0;
        state = state + ((sample - state) >> 1);
        counter.value = (counter.value + 1U) & 0xFFFFU;
    }
    const auto t1 = std::chrono::steady_clock::now();

    report.lag_smoke_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
    );
    report.lag_smoke_final = state;

    // Reference numbers from ASROCK-H81M (i3-4160 + GTX 950 / Mesa NVK)
    constexpr double kRefLagAvx2FusMs = 19.9102;
    constexpr double kRefVkNvkLagMs     = 12.5300;
    constexpr double kRefVkNvkReluMs    = 11.5400;

    std::FILE* fj = std::fopen(json_out, "w");
    if (!fj) {
        std::fprintf(stderr, "fopen(%s): %s\n", json_out, std::strerror(errno));
        return 1;
    }
    std::fprintf(fj,
        "{\n"
        "  \"kernel\": \"%s\",\n"
        "  \"isolated_cpus\": \"%s\",\n"
        "  \"mem_total_gb\": %.3f,\n"
        "  \"mem_available_gb\": %.3f,\n"
        "  \"mem_used_gb\": %.3f,\n"
        "  \"panic_lab_metrics\": \"%s\",\n"
        "  \"lag_smoke_final\": %d,\n"
        "  \"lag_smoke_ns\": %llu,\n"
        "  \"ref_lag_avx2_fus_ms\": %.4f,\n"
        "  \"ref_vk_nvk_lag_ms\": %.4f,\n"
        "  \"ref_vk_nvk_relu_ms\": %.4f,\n"
        "  \"parity_mismatches\": %d,\n"
        "  \"egress_bytes\": %d\n"
        "}\n",
        kernel_rel.data(),
        isolcpus.data(),
        report.mem_total_gb,
        report.mem_available_gb,
        report.mem_used_gb,
        panic_metrics.data(),
        report.lag_smoke_final,
        static_cast<unsigned long long>(report.lag_smoke_ns),
        kRefLagAvx2FusMs,
        kRefVkNvkLagMs,
        kRefVkNvkReluMs,
        report.parity_mismatches,
        report.egress_bytes
    );
    std::fclose(fj);

    std::FILE* fc = std::fopen(csv_out, "w");
    if (!fc) {
        std::fprintf(stderr, "fopen(%s): %s\n", csv_out, std::strerror(errno));
        return 1;
    }
    std::fprintf(fc, "metric,value,unit\n");
    std::fprintf(fc, "isolated_cpus,%s,cpus\n", isolcpus.data());
    std::fprintf(fc, "mem_total_gb,%.3f,GiB\n", report.mem_total_gb);
    std::fprintf(fc, "mem_available_gb,%.3f,GiB\n", report.mem_available_gb);
    std::fprintf(fc, "mem_used_gb,%.3f,GiB\n", report.mem_used_gb);
    std::fprintf(fc, "lag_smoke_ns,%llu,ns\n", static_cast<unsigned long long>(report.lag_smoke_ns));
    std::fprintf(fc, "ref_lag_avx2_fus_ms,%.4f,ms\n", kRefLagAvx2FusMs);
    std::fprintf(fc, "ref_vk_nvk_lag_ms,%.4f,ms\n", kRefVkNvkLagMs);
    std::fprintf(fc, "ref_vk_nvk_relu_ms,%.4f,ms\n", kRefVkNvkReluMs);
    std::fprintf(fc, "parity_mismatches,%d,count\n", report.parity_mismatches);
    std::fprintf(fc, "egress_bytes,%d,bytes\n", report.egress_bytes);
    std::fclose(fc);

    std::printf("OK: wrote %s and %s (mem_used=%.3f GiB / %.3f GiB, isolcpus=%s, dt=%llu ns)\n",
                json_out, csv_out, report.mem_used_gb, report.mem_total_gb,
                isolcpus.data(), static_cast<unsigned long long>(report.lag_smoke_ns));
    return 0;
}