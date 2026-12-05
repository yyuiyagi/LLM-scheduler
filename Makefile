CXX ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic
CPPFLAGS ?= -I.

BUILD_DIR := build
TEST_BIN := $(BUILD_DIR)/scenario_tests
QUEUE_TEST_BIN := $(BUILD_DIR)/queue_batch_tests
BENCH_BIN := $(BUILD_DIR)/compare_benchmark
TEST_DATA_DIR := $(BUILD_DIR)/test-data
BENCH_DATA_DIR := $(BUILD_DIR)/benchmark
NO_BATCH_SOURCES := src/no_batch.cpp tests/scenario_tests.cpp
QUEUE_BATCH_SOURCES := src/no_batch.cpp src/queue_batch.cpp \
	src/one_prefill_batch.cpp src/tuned_prefill_batch.cpp \
	tests/queue_batch_tests.cpp
BENCH_SOURCES := src/no_batch.cpp src/queue_batch.cpp \
	src/one_prefill_batch.cpp src/tuned_prefill_batch.cpp bench/benchmark.cpp
HEADERS := include/types.hpp include/results.hpp include/no_batch.hpp \
	include/queue_batch.hpp include/one_prefill_batch.hpp \
	include/tuned_prefill_batch.hpp include/block.hpp

.PHONY: all test benchmark clean

all: $(TEST_BIN) $(QUEUE_TEST_BIN) $(BENCH_BIN)

$(TEST_BIN): $(NO_BATCH_SOURCES) $(HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(NO_BATCH_SOURCES) -o $@

$(QUEUE_TEST_BIN): $(QUEUE_BATCH_SOURCES) $(HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(QUEUE_BATCH_SOURCES) -o $@

$(BENCH_BIN): $(BENCH_SOURCES) $(HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(BENCH_SOURCES) -o $@

test: $(TEST_BIN) $(QUEUE_TEST_BIN)
	mkdir -p $(TEST_DATA_DIR)
	./$(TEST_BIN) $(TEST_DATA_DIR)
	./$(QUEUE_TEST_BIN)

benchmark: $(BENCH_BIN)
	mkdir -p $(BENCH_DATA_DIR)
	./$(BENCH_BIN) $(BENCH_DATA_DIR)

clean:
	rm -rf $(BUILD_DIR)
