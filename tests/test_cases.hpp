#pragma once

#include <exception>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string_view>

// What every C++ test program here shares. CTest starts the program once per
// case, so a crash in one case cannot hide the others.

inline void expect(bool value, const char* message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

struct TestCase {
    std::string_view name;
    void (*run)();
};

// Runs the case named on the command line and returns the exit code.
inline int run_case(int argc, char** argv, std::initializer_list<TestCase> cases) {
    const std::string_view wanted = argc == 2 ? argv[1] : "";
    for (const auto& test : cases) {
        if (test.name != wanted) {
            continue;
        }
        try {
            test.run();
            return 0;
        } catch (const std::exception& error) {
            std::cerr << test.name << ": " << error.what() << '\n';
            return 1;
        }
    }
    std::cerr << "Name one test case:";
    for (const auto& test : cases) {
        std::cerr << ' ' << test.name;
    }
    std::cerr << '\n';
    return 2;
}
