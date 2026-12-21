CC := gcc
CFLAGS := -O2 -Wall -Wextra -Werror -std=c11

all: sov_guard

sov_guard: sov_guard.c
	$(CC) $(CFLAGS) $< -o $@

verify: sov_guard
	./verify.sh

clean:
	rm -f sov_guard sov_guard_report.json sov_guard_report.csv
