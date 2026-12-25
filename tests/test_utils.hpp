
#pragma once

#include <iostream>
#include <string>

class TestSuite {
public:
    void check(bool condition, const std::string& name) {
        if (condition) {
            std::cout << "[PASS] " << name << '\n';
            ++passed_;
        } else {
            std::cout << "[FAIL] " << name << '\n';
            ++failed_;
        }
    }

    template <typename Exception, typename Function>
    void check_throws(Function function, const std::string& name) {
        try {
            function();
            check(false, name);
        } catch (const Exception&) {
            check(true, name);
        } catch (...) {
            check(false, name);
        }
    }

    bool passed() const {
        return failed_ == 0;
    }

    void summary() const {
        std::cout << "Passed: " << passed_
                  << " | Failed: " << failed_ << '\n';
    }

private:
    int passed_ = 0;
    int failed_ = 0;
};
