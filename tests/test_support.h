#pragma once

// 依存ライブラリなしの最小テスト補助。
//   TEST_CASE(name) { ... }  テストを定義して登録する（test_main.cpp が登録順に実行する）
//   CHECK(expr)              失敗すると式を表示して失敗数を数える
//   CHECK_MSG(expr, detail)  失敗時に detail も表示する
//   CHECK_EQ(actual, expected)  失敗時に両辺の値も表示する（<< で出力できる型のとき）

#include <cstdio>
#include <ostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace test_support {

inline int& failure_count() {
    static int count = 0;
    return count;
}

inline int& check_count() {
    static int count = 0;
    return count;
}

inline void report_failure(const char* file, int line, const char* expression,
                           const std::string& detail) {
    ++failure_count();
    std::printf("FAILED %s:%d: %s%s%s\n", file, line, expression, detail.empty() ? "" : " -- ",
                detail.c_str());
}

struct TestCase {
    const char* name;
    void (*run)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(const char* name, void (*run)()) { registry().push_back({name, run}); }
};

template <typename T, typename = void>
struct is_streamable : std::false_type {};
template <typename T>
struct is_streamable<T, std::void_t<decltype(std::declval<std::ostream&>() << std::declval<const T&>())>>
    : std::true_type {};

// 符号の違う整数は値として比べる（-1 と SIZE_MAX を等しいとしない）。
template <typename A, typename B>
bool equal(const A& a, const B& b) {
    if constexpr (std::is_integral_v<A> && std::is_integral_v<B> && !std::is_same_v<A, bool> &&
                  !std::is_same_v<B, bool> && std::is_signed_v<A> != std::is_signed_v<B>) {
        if constexpr (std::is_signed_v<A>) {
            return a >= 0 && static_cast<std::make_unsigned_t<A>>(a) == b;
        } else {
            return b >= 0 && a == static_cast<std::make_unsigned_t<B>>(b);
        }
    } else {
        return a == b;
    }
}

template <typename T>
std::string describe(const T& value) {
    if constexpr (std::is_same_v<T, bool>) {
        return value ? "true" : "false";
    } else if constexpr (std::is_enum_v<T>) {
        return std::to_string(static_cast<long long>(value));
    } else if constexpr (is_streamable<T>::value) {
        std::ostringstream out;
        out << value;
        return out.str();
    } else {
        return "(value not printable)";
    }
}

}  // namespace test_support

#define TEST_CASE(name)                                                                \
    static void name();                                                                \
    static const test_support::Registrar name##_registrar{#name, &name};               \
    static void name()

#define CHECK(expression)                                                            \
    do {                                                                             \
        ++test_support::check_count();                                               \
        if (!(expression)) {                                                         \
            test_support::report_failure(__FILE__, __LINE__, #expression, "");       \
        }                                                                            \
    } while (false)

#define CHECK_MSG(expression, detail)                                                \
    do {                                                                             \
        ++test_support::check_count();                                               \
        if (!(expression)) {                                                         \
            test_support::report_failure(__FILE__, __LINE__, #expression, (detail)); \
        }                                                                            \
    } while (false)

#define CHECK_EQ(actual, expected)                                                                   \
    do {                                                                                             \
        ++test_support::check_count();                                                               \
        const auto& check_actual_ = (actual);                                                        \
        const auto& check_expected_ = (expected);                                                    \
        if (!test_support::equal(check_actual_, check_expected_)) {                                  \
            test_support::report_failure(__FILE__, __LINE__, #actual " == " #expected,               \
                                         test_support::describe(check_actual_) + " != " +            \
                                             test_support::describe(check_expected_));               \
        }                                                                                            \
    } while (false)
