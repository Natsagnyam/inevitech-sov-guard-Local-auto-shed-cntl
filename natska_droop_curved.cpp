#include <array>
#include <cstdint>
#include <cstdio>

namespace {

// Natska-Rule++: static aligned state, zero heap allocation, no modulo/division.
struct alignas(64) LagState {
    std::array<std::uint8_t, 124> pad_top{};
    std::int32_t out_prev{0};
    std::int32_t out1{0};
    std::int32_t out2{0};
    std::array<std::uint8_t, 124> pad_bottom{};
};

constexpr void lag(std::int32_t in, int T, std::int32_t* out_prev, std::int32_t* out) noexcept {
    *out = *out_prev + ((in - *out_prev) >> T);
    *out_prev = *out;
}

} // namespace

int main() {
    // Input ramp: Natska headroom dropping from 100% (normal) to 0% (overloaded)
    constexpr std::array<std::int32_t, 11> natska{{
        100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0
    }};
    constexpr std::int32_t kNominalHeadroom = natska[0]; // 100%
    constexpr std::array<int, 3> time_constants{{1, 2, 3}};

    for (int T1 : time_constants) {
        LagState st{};
        // Pre-seed initial steady state at nominal headroom (100%)
        st.out_prev = kNominalHeadroom;

        std::array<std::int32_t, natska.size()> out1_arr{};
        std::array<std::int32_t, natska.size()> shedding_factor{};

        std::printf("\n=== Curved Droop: T1 = %d (out2 = natska[0] - out1) ===\n", T1);
        std::printf("%6s %10s %10s %18s\n", "Step", "natska[]", "out1[]", "out2(shed_factor)");

        for (std::size_t i = 0; i < natska.size(); ++i) {
            const std::int32_t in = natska[i];
            lag(in, T1, &st.out_prev, &st.out1);
            st.out2 = kNominalHeadroom - st.out1;
            out1_arr[i] = st.out1;
            shedding_factor[i] = st.out2;

            std::printf("%6zu %9d%% %10d %18d\n", i, in, out1_arr[i], shedding_factor[i]);
        }

        std::printf("out1[] = {");
        for (std::size_t i = 0; i < out1_arr.size(); ++i) {
            std::printf("%d%s", out1_arr[i], (i + 1 < out1_arr.size()) ? ", " : "");
        }
        std::printf("}\n");
    }

    return 0;
}
