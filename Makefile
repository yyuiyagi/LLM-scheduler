CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic
CPPFLAGS ?= -I.

BUILD_DIR := build
TEST_BIN := $(BUILD_DIR)/scenario_tests
QUEUE_TEST_BIN := $(BUILD_DIR)/queue_batch_tests
TEST_DATA_DIR := $(BUILD_DIR)/test-data
NO_BATCH_SOURCES := src/no_batch.cpp tests/scenario_tests.cpp
QUEUE_BATCH_SOURCES := src/no_batch.cpp src/queue_batch.cpp \
	tests/queue_batch_tests.cpp
HEADERS := include/types.hpp include/results.hpp include/no_batch.hpp \
	include/queue_batch.hpp

.PHONY: all test clean

all: $(TEST_BIN) $(QUEUE_TEST_BIN)

$(TEST_BIN): $(NO_BATCH_SOURCES) $(HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(NO_BATCH_SOURCES) -o $@

$(QUEUE_TEST_BIN): $(QUEUE_BATCH_SOURCES) $(HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(QUEUE_BATCH_SOURCES) -o $@

test: $(TEST_BIN) $(QUEUE_TEST_BIN)
	mkdir -p $(TEST_DATA_DIR)
	./$(TEST_BIN) $(TEST_DATA_DIR)
	./$(QUEUE_TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
