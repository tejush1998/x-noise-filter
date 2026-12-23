CC ?= cc
UNAME_S := $(shell uname -s)

CFLAGS := -O3 -Wall -Wextra
ifeq ($(UNAME_S),Darwin)
  CC := clang
  LDFLAGS := -framework Accelerate -lz
else
  ifeq ($(USE_OPENBLAS),1)
    CFLAGS += -DUSE_OPENBLAS
    LDFLAGS := -lopenblas -lm -lz
  else
    LDFLAGS := -lm -lz
  endif
endif

.PHONY: all demo clean portable-check

all: noise-filter

noise-filter: noise_filter.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

demo: noise-filter
	./noise-filter models/noise_filter.nfbin 0.55 < examples/sample_tweets.tsv

portable-check: noise_filter.c
	$(CC) -O3 -Wall -Wextra -DNO_ACCELERATE -o /tmp/noise-filter-portable $< -lm -lz
	rm -f /tmp/noise-filter-portable

clean:
	rm -f noise-filter
