// Shidare の単体テスト実行ファイル。引数なしで全テストを実行する。

#include "test_support.h"

#include <cstdio>

int run_position_tests();
int run_tsume_tests();
int run_parallel_tests();
int run_search_tests();
int run_transposition_tests();
int run_evaluation_tests();
int run_evaluation_weights_tests();
int run_time_manager_tests();

int main() {
    run_position_tests();
    run_tsume_tests();
    run_parallel_tests();
    run_search_tests();
    run_transposition_tests();
    run_evaluation_tests();
    run_evaluation_weights_tests();
    run_time_manager_tests();
    std::printf("%d checks, %d failures\n", test_support::check_count(),
                test_support::failure_count());
    return test_support::failure_count() == 0 ? 0 : 1;
}
