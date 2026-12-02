// Shidare の単体テスト実行ファイル。
//   shidare_tests           登録された全テストを実行する
//   shidare_tests FILTER    名前に FILTER を含むテストだけを実行する
//   shidare_tests --list    テスト名を一覧する

#include "test_support.h"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    const std::string filter = argc > 1 ? argv[1] : "";
    if (filter == "--list") {
        for (const auto& test : test_support::registry()) std::printf("%s\n", test.name);
        return 0;
    }
    int ran = 0;
    for (const auto& test : test_support::registry()) {
        if (!filter.empty() && std::string(test.name).find(filter) == std::string::npos) continue;
        const int failures_before = test_support::failure_count();
        test.run();
        ++ran;
        if (test_support::failure_count() != failures_before) {
            std::printf("FAILED test %s (%d failures)\n", test.name,
                        test_support::failure_count() - failures_before);
        }
    }
    if (ran == 0) {
        std::printf("no tests match '%s'\n", filter.c_str());
        return 1;
    }
    std::printf("%d tests, %d checks, %d failures\n", ran, test_support::check_count(),
                test_support::failure_count());
    return test_support::failure_count() == 0 ? 0 : 1;
}
