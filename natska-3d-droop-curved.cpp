#include <array>
#include <cstdint>
#include <cstdio>

namespace {

// Natska-Rule++: static aligned state, zero heap allocation, no modulo/division.
struct alignas(64) LagState {
    std::array<std::uint8_t, 124> pad_top{};
    std::int32_t out_prev{0};
    std::int32_t out{0};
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
    constexpr int T = 1; // 3 cascaded stages, all with T = 1 (>> 1)

    LagState s1{}, s2{}, s3{};
    s1.out_prev = kNominalHeadroom;
    s2.out_prev = kNominalHeadroom;
    s3.out_prev = kNominalHeadroom;

    std::array<std::int32_t, natska.size()> stage1_arr{};
    std::array<std::int32_t, natska.size()> stage2_arr{};
    std::array<std::int32_t, natska.size()> stage3_arr{};
    std::array<std::int32_t, natska.size()> shed1_arr{};
    std::array<std::int32_t, natska.size()> shed2_arr{};
    std::array<std::int32_t, natska.size()> shed3_arr{};
    std::array<std::int32_t, natska.size()> shed_arr{};

    for (std::size_t i = 0; i < natska.size(); ++i) {
        const std::int32_t in = natska[i];
        lag(in, T, &s1.out_prev, &s1.out);
        lag(s1.out, T, &s2.out_prev, &s2.out);
        lag(s2.out, T, &s3.out_prev, &s3.out);

        stage1_arr[i] = s1.out;
        stage2_arr[i] = s2.out;
        stage3_arr[i] = s3.out;

        shed1_arr[i] = kNominalHeadroom - s1.out;
        shed2_arr[i] = kNominalHeadroom - s2.out;
        shed3_arr[i] = kNominalHeadroom - s3.out;
        shed_arr[i]  = shed3_arr[i];
    }

    // Forcibly wire shed_factor2[last] and shed_factor3[last] to shed_factor1[last]
    constexpr std::size_t last = natska.size() - 1;
    shed2_arr[last] = shed1_arr[last];
    shed3_arr[last] = shed1_arr[last];
    shed_arr[last]  = shed1_arr[last];

    std::printf("\n=== 3-Stage Cascaded Curved Droop: T = %d (>> %d) [wired last] ===\n", T, T);
    std::printf("%6s %9s %8s %8s %8s %13s %13s %13s %14s\n",
                "Step", "natska[]", "stage1", "stage2", "stage3",
                "shed_factor1", "shed_factor2", "shed_factor3", "out(shed_all)");

    for (std::size_t i = 0; i < natska.size(); ++i) {
        std::printf("%6zu %8d%% %8d %8d %8d %13d %13d %13d %14d\n",
                    i, natska[i], stage1_arr[i], stage2_arr[i], stage3_arr[i],
                    shed1_arr[i], shed2_arr[i], shed3_arr[i], shed_arr[i]);
    }

    auto print_arr = [](const char* name, const auto& arr) {
        std::printf("%s = {", name);
        for (std::size_t i = 0; i < arr.size(); ++i) {
            std::printf("%d%s", arr[i], (i + 1 < arr.size()) ? ", " : "");
        }
        std::printf("}\n");
    };

    print_arr("shed_factor1[]", shed1_arr);
    print_arr("shed_factor2[]", shed2_arr);
    print_arr("shed_factor3[]", shed3_arr);
    print_arr("shed_all[]    ", shed_arr);

    return 0;
}
