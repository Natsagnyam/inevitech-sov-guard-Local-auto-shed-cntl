#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr std::size_t kTableLen = 101; // 0 up to 100 inclusive
constexpr int kFixedShift = 8;         // Q8 fixed-point scaling (256x)

// Natska-Rule++: static aligned state, zero heap allocation, no modulo/division.
struct alignas(64) LagState {
    std::array<std::uint8_t, 124> pad_top{};
    std::int32_t state_q{0};
    std::int32_t out_q{0};
    std::array<std::uint8_t, 124> pad_bottom{};
};

struct alignas(64) DroopLookupTable {
    std::array<std::int32_t, kTableLen> natska{};
    std::array<std::int32_t, kTableLen> shed_out1{};
    std::array<std::int32_t, kTableLen> shed_out2{};
    std::array<std::int32_t, kTableLen> shed_out3{};
    std::array<std::int32_t, kTableLen> shed_out1_Lead{};
    std::array<std::int32_t, kTableLen> shed_out2_Lead{};
    std::array<std::int32_t, kTableLen> shed_out3_Lead{};
};

constexpr void lag_q8(std::int32_t in_q, int lag_shift, LagState* s) noexcept {
    s->state_q = s->state_q + ((in_q - s->state_q) >> lag_shift);
    s->out_q = s->state_q;
}

void build_droop_table(int t_lag_shift, DroopLookupTable* lut) noexcept {
    for (std::size_t i = 0; i < kTableLen; ++i) {
        lut->natska[i] = static_cast<std::int32_t>(i);
    }

    constexpr std::int32_t nominal = static_cast<std::int32_t>(kTableLen - 1); // 100
    LagState s1{}, s2{}, s3{};

    for (std::size_t i = 0; i < kTableLen; ++i) {
        const std::int32_t in_q = lut->natska[i] << kFixedShift;

        lag_q8(in_q, t_lag_shift, &s1);
        lag_q8(s1.out_q, t_lag_shift, &s2);
        lag_q8(s2.out_q, t_lag_shift, &s3);

        lut->shed_out1[i] = s1.out_q >> kFixedShift;
        lut->shed_out2[i] = s2.out_q >> kFixedShift;
        lut->shed_out3[i] = s3.out_q >> kFixedShift;

        lut->shed_out1_Lead[i] = nominal - lut->shed_out1[i];
        lut->shed_out2_Lead[i] = nominal - lut->shed_out2[i];
        lut->shed_out3_Lead[i] = nominal - lut->shed_out3[i];
    }
}

void print_array_init(std::FILE* fp, const char* name, const std::array<std::int32_t, kTableLen>& arr) {
    std::fprintf(fp, "constexpr std::array<std::int32_t, %zu> %s{{\n    ", kTableLen, name);
    for (std::size_t i = 0; i < kTableLen; ++i) {
        std::fprintf(fp, "%d%s", arr[i], (i + 1 < kTableLen) ? ", " : "");
        if ((i + 1) % 10 == 0 && (i + 1) < kTableLen) {
            std::fprintf(fp, "\n    ");
        }
    }
    std::fprintf(fp, "\n}};\n\n");
}

void write_table_section(std::FILE* fp, const char* label, int t_lag_shift, const DroopLookupTable& lut) {
    std::fprintf(fp, "// %s (T_LagShift=%d, Q%d, N=%zu, zero-init)\n\n",
                 label, t_lag_shift, kFixedShift, kTableLen);
    print_array_init(fp, "natska", lut.natska);
    print_array_init(fp, "shed_out1", lut.shed_out1);
    print_array_init(fp, "shed_out2", lut.shed_out2);
    print_array_init(fp, "shed_out3", lut.shed_out3);
    print_array_init(fp, "shed_out1_Lead", lut.shed_out1_Lead);
    print_array_init(fp, "shed_out2_Lead", lut.shed_out2_Lead);
    print_array_init(fp, "shed_out3_Lead", lut.shed_out3_Lead);

    std::fprintf(fp, "%6s %8s %10s %10s %10s %15s %15s %15s\n",
                 "idx", "natska", "shed_out1", "shed_out2", "shed_out3",
                 "shed_out1_Lead", "shed_out2_Lead", "shed_out3_Lead");
    for (std::size_t i = 0; i < kTableLen; ++i) {
        std::fprintf(fp, "%6zu %7d%% %10d %10d %10d %15d %15d %15d\n",
                     i, lut.natska[i],
                     lut.shed_out1[i], lut.shed_out2[i], lut.shed_out3[i],
                     lut.shed_out1_Lead[i], lut.shed_out2_Lead[i], lut.shed_out3_Lead[i]);
    }
    std::fprintf(fp, "\n");
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s <current_pressure_pct> <table_select> <lead_stage>\n"
                 "  current_pressure_pct : 0..100\n"
                 "  table_select         : 1 (table1, T=3) or 2 (table2, T=5)\n"
                 "  lead_stage           : 1 (shed_out1_Lead), 2 (shed_out2_Lead), 3 (shed_out3_Lead)\n",
                 prog);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        print_usage(argv[0]);
        return 1;
    }

    const int pressure = std::atoi(argv[1]);
    const int table_select = std::atoi(argv[2]);
    const int lead_stage = std::atoi(argv[3]);

    if (pressure < 0 || pressure > 100) {
        std::fprintf(stderr, "Error: current_pressure_pct must be between 0 and 100.\n");
        return 2;
    }
    if (table_select != 1 && table_select != 2) {
        std::fprintf(stderr, "Error: table_select must be 1 (T=3) or 2 (T=5).\n");
        return 2;
    }
    if (lead_stage != 1 && lead_stage != 2 && lead_stage != 3) {
        std::fprintf(stderr, "Error: lead_stage must be 1, 2, or 3.\n");
        return 2;
    }

    static DroopLookupTable table1{}; // T = 3
    static DroopLookupTable table2{}; // T = 5

    build_droop_table(3, &table1);
    build_droop_table(5, &table2);

    std::FILE* fp = std::fopen("droop_control_table.txt", "w");
    if (!fp) {
        std::perror("fopen droop_control_table.txt");
        return 1;
    }
    std::fprintf(fp, "// Generated by Shed_control.cpp (local control system, zero network egress)\n\n");
    write_table_section(fp, "table1", 3, table1);
    write_table_section(fp, "table2", 5, table2);
    std::fclose(fp);

    const DroopLookupTable& lut = (table_select == 1) ? table1 : table2;
    const int active_t = (table_select == 1) ? 3 : 5;

    const std::array<std::int32_t, kTableLen>* user_option = nullptr;
    const char* option_name = nullptr;
    if (lead_stage == 1) {
        user_option = &lut.shed_out1_Lead;
        option_name = "lut.shed_out1_Lead";
    } else if (lead_stage == 2) {
        user_option = &lut.shed_out2_Lead;
        option_name = "lut.shed_out2_Lead";
    } else {
        user_option = &lut.shed_out3_Lead;
        option_name = "lut.shed_out3_Lead";
    }

    bool matched = false;
    std::int32_t matched_idx = -1;
    std::int32_t matched_natska = -1;
    std::int32_t shedding_pct = -1;

    for (std::size_t i = 0; i < kTableLen; ++i) {
        if (pressure == (*user_option)[i]) {
            matched = true;
            matched_idx = static_cast<std::int32_t>(i);
            matched_natska = lut.natska[i];
            shedding_pct = 100 - matched_natska;
            break;
        }
    }

    if (!matched) {
        std::size_t best_i = 0;
        std::int32_t best_diff = 101;
        for (std::size_t i = 0; i < kTableLen; ++i) {
            const std::int32_t diff = ((*user_option)[i] > pressure)
                ? ((*user_option)[i] - pressure)
                : (pressure - (*user_option)[i]);
            if (diff < best_diff) {
                best_diff = diff;
                best_i = i;
            }
        }
        matched_idx = static_cast<std::int32_t>(best_i);
        matched_natska = lut.natska[best_i];
        shedding_pct = 100 - matched_natska;
    }

    std::printf("table=%d (T=%d) | option=%s | Pressure=%d%% | match=%s | idx=%d | natska=%d%% | lead_val=%d%% | shedding=%d%%\n",
                table_select,
                active_t,
                option_name,
                pressure,
                matched ? "exact" : "nearest",
                matched_idx,
                matched_natska,
                (*user_option)[static_cast<std::size_t>(matched_idx)],
                shedding_pct);

    return 0;
}
