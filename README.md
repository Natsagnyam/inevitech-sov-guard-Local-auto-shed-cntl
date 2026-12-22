# Inevitech Sovereign GPU Guard (`inevitech-sov-guard`)

Deterministic, zero-heap-allocation, local sovereign GPU and power-droop control demonstrator for Inevitech Ltd (Company No. 12149874, London — debt-free, 100% UK-owned sovereign cloud and GPU workstation provider). Built under Natska-Rule++: static `alignas(64)` cache-line isolation, zero network egress (`egress_bytes: 0`), Q8/Q16 fixed-point arithmetic, and physical core pinning (`taskset -c 1` on `ASROCK-H81M`, Intel Core i3-4160, GTX 950 / Mesa NVK).

## Control Theory & Mathematics

### 1. First-Order Fixed-Point Lag Lead (`lag_q8`)
Each filter stage evaluates a discrete-time first-order lag in Q8 fixed-point (`256x`, shift `T_LagShift`):

$$s[n] = s[n-1] + \frac{x[n] - s[n-1]}{2^{T}}$$

In C++20 (`constexpr`, zero division, zero modulo):


s->state_q = s->state_q + ((in_q - s->state_q) >> lag_shift);
s->out_q   = s->state_q;

Weight per step: $\alpha = 2^{-T}$.Ramp behavior: small shifts (e.g., $T = 1$, $\alpha = 0.5$) settle fast and track almost linearly; $T \in \{3, 5\}$ preserves phase lag and visible bowing across $0\text{--}100\%$ (natska).Zero-initialized state (s1 = s2 = s3 = 0) produces a monotonic droop/shedding ramp before cascade attenuation.

## 2. Three-Stage Cascaded Lead Curves
Cascading three lag_q8 stages yields progressive lag and complementary lead pressure channels:shed_out1, shed_out2, shed_out3: cascaded lag outputs (s1 >> 8, s2 >> 8, s3 >> 8).shed_out1_Lead, shed_out2_Lead, shed_out3_Lead: lead channels (100 - shed_outk).

## 3. Automatic Local Shedding
Shed_control.cpp runs strictly locally with zero network communication:
1) Populates static DroopLookupTable instances Table 1 (T = 3) and Table 2 (T = 5).
2) Writes both tables to droop_control_table.txt.
3) Accepts Pressure (0..100%), table selector (1 for T=3, 2 for T=5), and Lead stage (1..3).
4) Matches Pressure == user_option[idx] (with nearest-index fallback when Q8 rounding skips an exact integer) and computes local shedding (100% - natska% / 1 - idx_pu on shed_out1_Lead).

## Plots & VerificationCascaded Droop & LagShift ComparisonsShedding & Lead ProfilesBuild & RunBashcd ~/inevitech-sov-guard

Option1: T = 3; >>3; /8;  Pick shed_out1_Lead, shed_out2_Lead or shed_out3_Lead
![test_CLI](/jpg/T_shift_3.png)

Option2: T = 5; >>5; /32;  Pick shed_out1_Lead, shed_out2_Lead or shed_out3_Lead
![test_CLI](/jpg/T_shift_is_5_Lead.png)


g++ -O2 -std=c++20 -Wall -Wextra -Werror build_lookUpTble_Lead.cpp -o build_lookUpTble_Lead
g++ -O2 -std=c++20 -Wall -Wextra -Werror sov_guard_user.cpp -o sov_guard_user
g++ -O2 -std=c++20 -Wall -Wextra -Werror Shed_control.cpp -o Shed_control

taskset -c 1 ./Shed_control 55 1 1
taskset -c 1 ./Shed_control 55 1 2
taskset -c 1 ./Shed_control 55 1 3
taskset -c 1 ./Shed_control 55 2 1
taskset -c 1 ./Shed_control 55 2 2
taskset -c 1 ./Shed_control 55 2 3
![test_CLI](/jpg/user_shed.png)
![test_CLI](/jpg/final_shedding.png)

## MIT License

Copyright (c) 2026 Natsagnyam Namkhai (Inevitech Ltd)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Shed control, droop control, Pressure share control, rejected-versions:

![ExciteShed](/jpg/ExciteShed.jpeg)

![ExciteShed](/jpg/Bad_contrls/ExciteShed_DroopControl.jpeg)

![ExciteShed](/jpg/Bad_contrls/ExciteShed_3stageDroopControl_fixed.jpeg)

![ExciteShed](/jpg/Bad_contrls/ExciteShed_3stageDroopControl.jpeg)

![ExciteShed](/jpg/Bad_contrls/ExciteShed_corrected.jpeg)

![ExciteShed](/jpg/Bad_contrls/ExciteShed_DroopControl.jpeg)

![ExciteShed](/jpg/Bad_contrls/ExciteShed_swapped.jpeg)

![ExciteShed](/jpg/Bad_contrls/shed_factor1_2_3.jpeg)

![ExciteShed](/jpg/Bad_contrls/band_tuning1.png)

![ExciteShed](/jpg/Bad_contrls/Odd_tuning.png)





