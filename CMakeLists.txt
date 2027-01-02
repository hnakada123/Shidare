cmake_minimum_required(VERSION 3.16)

# バージョンは src/version.h の SHIDARE_VERSION が唯一の定義元
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/src/version.h" SHIDARE_VERSION_LINE REGEX "^#define SHIDARE_VERSION \"[0-9.]+\"")
string(REGEX REPLACE "^#define SHIDARE_VERSION \"([0-9.]+)\".*$" "\\1" SHIDARE_VERSION "${SHIDARE_VERSION_LINE}")
if(NOT SHIDARE_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "src/version.h から SHIDARE_VERSION を読めません: '${SHIDARE_VERSION_LINE}'")
endif()

project(Shidare VERSION ${SHIDARE_VERSION} LANGUAGES CXX)

# add_subdirectory で組み込む側（ShogiBoardQ など）からもバージョンを参照できるようにする
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(SHIDARE_VERSION "${SHIDARE_VERSION}" PARENT_SCOPE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

# 配布用ビルド: 実行ファイルを OS 標準のライブラリ以外に依存させない。Linux と MinGW は完全静的リンク
# （glibc の版にも依存しない）、MSVC は C/C++ ランタイムを静的リンクする（VC++ 再頒布可能パッケージが不要）。
# macOS は完全な静的リンクができないため受け付けない（CMAKE_OSX_DEPLOYMENT_TARGET で対応する版を決める）。
# ランタイムの選択は組み込み側と揃える必要があるので、Shidare 自体をビルドするときだけ選べる。
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    option(SHIDARE_STATIC "配布用に実行ファイルを静的リンクする" OFF)
endif()
if(SHIDARE_STATIC)
    if(APPLE)
        message(FATAL_ERROR "macOS では静的リンクできません。SHIDARE_STATIC を外し、"
                            "CMAKE_OSX_DEPLOYMENT_TARGET で対応する macOS の版を指定してください")
    endif()
    if(MSVC)
        # 対象を作る前に設定する（各対象の MSVC_RUNTIME_LIBRARY の初期値になる）。
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endif()
endif()

# コア盤面・ルール・OS ユーティリティ。エンジン・詰み探索・各種ツール共通の基盤。
add_library(shidare_core STATIC
    src/attacks.cpp src/cpu_time.cpp src/movegen.cpp src/notation.cpp
    src/path_text.cpp src/position.cpp src/rules.cpp src/safe_file_io.cpp)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    target_include_directories(shidare_core PUBLIC src)
else()
    # 組み込み側の警告設定で Shidare のヘッダーが警告されないよう、system ヘッダーとして見せる。
    target_include_directories(shidare_core SYSTEM PUBLIC src)
endif()

# 詰み探索ライブラリ。GUI（ShogiBoardQ など）が詰み探索だけを組み込むための単位で、
# 反復深化の探索（tsume.cpp）、証明数探索（tsume_dfpn.cpp と、その表 tsume_proof_table.cpp）、
# 2 つを同時に動かす解答（tsume_solver.cpp）を含む（shidare_core を PUBLIC 経由で提供）。
# 名前は組み込み側から見た役割を表す。
add_library(shidare_tsume STATIC
    src/tsume.cpp src/tsume_board_table.cpp src/tsume_dfpn.cpp src/tsume_dfpn_core.cpp
    src/tsume_line_resolver.cpp src/tsume_parallel_dfpn.cpp src/tsume_proof_store.cpp
    src/tsume_proof_table.cpp src/tsume_session.cpp src/tsume_solver.cpp)
target_link_libraries(shidare_tsume PUBLIC shidare_core Threads::Threads)

# 通常探索と評価を本体・単体テストで共有し、同じソースの二重コンパイルを避ける。
add_library(shidare_search STATIC
    src/search.cpp src/search_root.cpp src/search_reporter.cpp src/search_worker.cpp
    src/search_diagnostics.cpp src/search_eval.cpp src/search_histories.cpp src/search_see.cpp
    src/move_picker.cpp src/mate_prober.cpp
    src/transposition.cpp src/time_manager.cpp src/evaluation.cpp
    src/nnue.cpp src/nnue_io.cpp src/nnue_kernels_generic.cpp src/nnue_state.cpp)
target_link_libraries(shidare_search PUBLIC shidare_core shidare_tsume Threads::Threads)

# NNUE の計算カーネル。探索の時間の多くを占めるので、2 つのファイルだけ個別のフラグでコンパイルする。
# AVX2 版は SHIDARE_ARCH によらず x86-64 のビルドに入れ、使うかどうかは実行時に CPU を見て決める
# （src/nnue_kernels.h）。Apple Silicon 向けなど、フラグを受け付けない対象では汎用版だけを使う。
include(CMakePushCheckState)
include(CheckCXXSourceCompiles)
if(MSVC)
    set(SHIDARE_AVX2_KERNEL_OPTIONS /arch:AVX2)
else()
    set(SHIDARE_AVX2_KERNEL_OPTIONS -mavx2 -mpopcnt -mbmi)
    # 汎用版は自動ベクトル化に頼る。ディストリビューションのパッケージの既定の -O2 では GCC がこのループを
    # ベクトル化しないので、最適化する構成ではいつも -O3 にする。
    set_source_files_properties(src/nnue_kernels_generic.cpp PROPERTIES
        COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Debug>>:-O3>")
endif()
# Win64 の GCC はスタックを 32 バイト境界にそろえられず、AVX の整列した転送命令で落ちる（GCC Bug 54412）。
# アセンブラに非整列の転送命令へ替えさせる。できないアセンブラ（binutils 2.38 より前）では AVX2 版を入れない。
if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(SHIDARE_UNALIGNED_MOVE_OPTION -Wa,-muse-unaligned-vector-move)
endif()
cmake_push_check_state(RESET)
string(REPLACE ";" " " CMAKE_REQUIRED_FLAGS "${SHIDARE_AVX2_KERNEL_OPTIONS};${SHIDARE_UNALIGNED_MOVE_OPTION}")
check_cxx_source_compiles("
    #include <immintrin.h>
    #if !defined(__x86_64__) && !defined(_M_X64)
    #error x86-64 only
    #endif
    int main() { return _mm256_movemask_epi8(_mm256_setzero_si256()) + int(_tzcnt_u32(1)) + int(_mm_popcnt_u32(1)); }
" SHIDARE_HAVE_AVX2_KERNELS)
cmake_pop_check_state()
if(SHIDARE_HAVE_AVX2_KERNELS)
    target_sources(shidare_search PRIVATE src/nnue_kernels_avx2.cpp)
    set_source_files_properties(src/nnue_kernels_avx2.cpp PROPERTIES
        COMPILE_OPTIONS "${SHIDARE_AVX2_KERNEL_OPTIONS}")
    target_compile_definitions(shidare_search PUBLIC SHIDARE_NNUE_AVX2)
endif()

# USI の字句・position コマンド・終局理由の表記。本体と対局審判（match_referee）で共有する。
add_library(shidare_usi STATIC src/usi_protocol.cpp)
target_link_libraries(shidare_usi PUBLIC shidare_core)

add_executable(shidare
    src/main.cpp
    src/book.cpp
    src/engine_paths.cpp
    src/usi_bench.cpp
    src/usi_controller.cpp
    src/usi_diagnostics.cpp
    src/usi_engine.cpp
    src/usi_format.cpp
    src/usi_options.cpp
)
target_link_libraries(shidare PRIVATE shidare_search shidare_tsume shidare_usi)

# 実行ファイル・説明書（冒頭のバナーを含む）・ライセンスの配置。定跡同梱物は出典確認付きのpackage_release.pyで作成する。
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    install(TARGETS shidare RUNTIME DESTINATION . COMPONENT Runtime)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/README.md")
        install(FILES README.md DESTINATION . COMPONENT Runtime)
        if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/assets/banner")
            install(DIRECTORY assets/banner DESTINATION assets COMPONENT Runtime)
        endif()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
        install(FILES LICENSE DESTINATION . COMPONENT Runtime)
    endif()
endif()

# 単体テストは Shidare 自体をビルドするときだけ既定で有効にする
# （ShogiBoardQ などから add_subdirectory されたときは無効）
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(SHIDARE_BUILD_TESTS_DEFAULT ON)
    set(SHIDARE_LTO_DEFAULT ON)
else()
    set(SHIDARE_BUILD_TESTS_DEFAULT OFF)
    set(SHIDARE_LTO_DEFAULT OFF)
endif()
option(SHIDARE_BUILD_TESTS "Shidare の単体テストをビルドする" ${SHIDARE_BUILD_TESTS_DEFAULT})
option(SHIDARE_LTO "Release 系のビルドでリンク時最適化（LTO / IPO）を有効にする" ${SHIDARE_LTO_DEFAULT})
set(SHIDARE_PGO "OFF" CACHE STRING
    "Profile-guided optimization mode: OFF (default), GENERATE, USE")
set_property(CACHE SHIDARE_PGO PROPERTY STRINGS OFF GENERATE USE)
set(SHIDARE_PGO_MODES OFF GENERATE USE)
if(NOT SHIDARE_PGO IN_LIST SHIDARE_PGO_MODES)
    message(FATAL_ERROR "Unsupported SHIDARE_PGO='${SHIDARE_PGO}' (expected OFF, GENERATE, or USE)")
endif()
set(SHIDARE_PGO_DIR "${CMAKE_BINARY_DIR}/pgo-profiles" CACHE PATH
    "Directory storing PGO profile data for SHIDARE_PGO=GENERATE/USE")

set(SHIDARE_TARGETS shidare shidare_core shidare_tsume shidare_search shidare_usi)
option(SHIDARE_BUILD_BOOK_TOOLS "Build opening-book validation and match tools" ${SHIDARE_BUILD_TESTS_DEFAULT})
if(SHIDARE_BUILD_BOOK_TOOLS)
    add_executable(shidare_book_positions tools/native/book_positions.cpp)
    target_link_libraries(shidare_book_positions PRIVATE shidare_core)
    add_executable(shidare_match_referee tools/native/match_referee.cpp)
    target_link_libraries(shidare_match_referee PRIVATE shidare_usi)
    add_executable(shidare_tsume_corpus tools/native/tsume_corpus.cpp)
    target_link_libraries(shidare_tsume_corpus PRIVATE shidare_tsume)
    add_executable(shidare_datagen tools/native/datagen.cpp tools/native/usi_subprocess.cpp)
    target_link_libraries(shidare_datagen PRIVATE shidare_search shidare_usi)
    add_executable(shidare_sdata_tool tools/native/sdata_tool.cpp)
    target_link_libraries(shidare_sdata_tool PRIVATE shidare_core)
    list(APPEND SHIDARE_TARGETS shidare_book_positions shidare_match_referee shidare_datagen shidare_sdata_tool shidare_tsume_corpus)
    if(UNIX)
        add_library(shidare_sdata SHARED tools/native/sdata_loader.cpp)
        target_include_directories(shidare_sdata PRIVATE src tools/native)
        list(APPEND SHIDARE_TARGETS shidare_sdata)
    endif()
endif()

# ローカルで生成した候補も、公開済み定跡を上書きせずに配置できる。
set(SHIDARE_BOOK_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/book/shidare_book.db" CACHE FILEPATH
    "実行ファイル横へコピーする定跡。空文字列ならコピーしない")
if(SHIDARE_BOOK_SOURCE AND EXISTS "${SHIDARE_BOOK_SOURCE}")
    add_custom_target(shidare_book ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:shidare>/book"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${SHIDARE_BOOK_SOURCE}"
            "$<TARGET_FILE_DIR:shidare>/book/shidare_book.db"
        DEPENDS shidare "${SHIDARE_BOOK_SOURCE}"
        VERBATIM)
endif()

# 任意の NNUE 評価ファイル（未配置・空文字列なら HCE 既定のままビルドする）
set(SHIDARE_EVAL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/eval/shidare.nnue" CACHE FILEPATH
    "実行ファイル横の eval/shidare.nnue へコピーする NNUE モデル。空文字列または未配置ならコピーしない")
if(SHIDARE_EVAL_SOURCE AND EXISTS "${SHIDARE_EVAL_SOURCE}")
    add_custom_target(shidare_eval ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:shidare>/eval"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${SHIDARE_EVAL_SOURCE}"
            "$<TARGET_FILE_DIR:shidare>/eval/shidare.nnue"
        DEPENDS shidare "${SHIDARE_EVAL_SOURCE}"
        VERBATIM)
endif()
if(SHIDARE_BUILD_TESTS)
    enable_testing()
    add_executable(shidare_tests
        tests/test_main.cpp
        tests/test_fixtures.cpp
        tests/test_position.cpp
        tests/test_tsume.cpp
        tests/test_tsume_dfpn.cpp
        tests/test_parallel.cpp
        tests/test_search.cpp
        tests/test_transposition.cpp
        tests/test_evaluation.cpp
        tests/test_evaluation_weights.cpp
        tests/test_nnue.cpp
        tests/test_time_manager.cpp
    )
    target_link_libraries(shidare_tests PRIVATE shidare_search shidare_tsume)
    target_include_directories(shidare_tests PRIVATE tools/native)
    add_test(NAME shidare_tests COMMAND shidare_tests)
    list(APPEND SHIDARE_TARGETS shidare_tests)

    if(SHIDARE_BUILD_BOOK_TOOLS)
        find_package(Python3 COMPONENTS Interpreter QUIET)
    endif()
    if(SHIDARE_BUILD_BOOK_TOOLS AND Python3_Interpreter_FOUND)
        # tests/ の Python テストを登録する。残りの引数はスクリプトにそのまま渡す。
        function(shidare_add_python_test name script)
            add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/${script} ${ARGN})
        endfunction()
        set(ENGINE --engine $<TARGET_FILE:shidare>)
        set(REFEREE --referee $<TARGET_FILE:shidare_match_referee>)

        shidare_add_python_test(shidare_book_tests test_book.py
            ${ENGINE} --validator $<TARGET_FILE:shidare_book_positions>)
        shidare_add_python_test(shidare_generate_book_tests test_generate_book.py ${ENGINE} ${REFEREE})
        shidare_add_python_test(shidare_match_book_tests test_match_book.py ${ENGINE} ${REFEREE})
        shidare_add_python_test(shidare_diagnose_book_tests test_diagnose_book.py)
        shidare_add_python_test(shidare_nnue_training_tests test_nnue_training.py ${ENGINE})
        shidare_add_python_test(shidare_strength_tools_tests test_strength_tools.py ${ENGINE} ${REFEREE})
        shidare_add_python_test(shidare_loss_analysis_tests test_loss_analysis.py)
        shidare_add_python_test(shidare_ablation_tests test_ablate_search.py)
        shidare_add_python_test(shidare_leaf_teacher_tests test_leaf_teacher.py ${ENGINE} ${REFEREE})
        shidare_add_python_test(shidare_match_search_tests test_match_search.py ${ENGINE} ${REFEREE})
        shidare_add_python_test(shidare_usi_tests test_engine.py $<TARGET_FILE:shidare>)
        shidare_add_python_test(shidare_search_regressions test_search_regressions.py ${ENGINE} ${REFEREE})
        shidare_add_python_test(shidare_compare_books_tests test_compare_books.py ${ENGINE} ${REFEREE})
        shidare_add_python_test(shidare_package_release_tests test_package_release.py ${ENGINE})
        shidare_add_python_test(shidare_fetch_model_tests test_fetch_model.py)
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy, scipy"
            RESULT_VARIABLE SHIDARE_HAVE_TUNING_PYTHON OUTPUT_QUIET ERROR_QUIET)
        if(SHIDARE_HAVE_TUNING_PYTHON EQUAL 0)
            shidare_add_python_test(shidare_evaluation_tuning_tests test_tune_evaluation.py)
        endif()
    endif()
endif()

set(SHIDARE_ARCH "portable" CACHE STRING
    "Target CPU optimization profile: portable (default), avx2, native")
set_property(CACHE SHIDARE_ARCH PROPERTY STRINGS portable avx2 native)
# どのコンパイラでも未知の値は止める（MSVC では avx2 以外の値が黙って portable 扱いになっていた）。
set(SHIDARE_ARCHES portable avx2 native)
if(NOT SHIDARE_ARCH IN_LIST SHIDARE_ARCHES)
    message(FATAL_ERROR "Unsupported SHIDARE_ARCH='${SHIDARE_ARCH}' (expected portable, avx2, or native)")
endif()

include(CMakePushCheckState)
include(CheckCXXSourceCompiles)
include(CheckIPOSupported)
include(CheckPIESupported)
check_pie_supported(OUTPUT_VARIABLE SHIDARE_PIE_OUTPUT LANGUAGES CXX)
if(SHIDARE_LTO)
    check_ipo_supported(RESULT SHIDARE_HAVE_IPO OUTPUT SHIDARE_IPO_OUTPUT LANGUAGES CXX)
endif()

if(NOT MSVC)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_FLAGS "-fstack-protector-strong")
    check_cxx_source_compiles("int main() { char buf[16] = {}; return buf[0]; }"
        SHIDARE_HAVE_STACK_PROTECTOR_STRONG)
    cmake_pop_check_state()

    if(UNIX AND NOT APPLE)
        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "-fstack-clash-protection")
        check_cxx_source_compiles("int main() { char buf[16] = {}; return buf[0]; }"
            SHIDARE_HAVE_STACK_CLASH_PROTECTION)
        cmake_pop_check_state()

        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i.86)$")
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_FLAGS "-fcf-protection=full")
            check_cxx_source_compiles("int main() { return 0; }" SHIDARE_HAVE_CF_PROTECTION)
            cmake_pop_check_state()
        elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|ARM64|arm64)$")
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_FLAGS "-mbranch-protection=standard")
            check_cxx_source_compiles("int main() { return 0; }" SHIDARE_HAVE_BRANCH_PROTECTION)
            cmake_pop_check_state()
        endif()

        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "-O2")
        check_cxx_source_compiles("
            #ifndef _FORTIFY_SOURCE
            #error not predefined
            #endif
            int main() { return 0; }
        " SHIDARE_COMPILER_PREDEFINES_FORTIFY)
        cmake_pop_check_state()

        if(NOT SHIDARE_COMPILER_PREDEFINES_FORTIFY)
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_FLAGS "-O2 -D_FORTIFY_SOURCE=3")
            check_cxx_source_compiles("#include <cstring>\nint main() { char b[8]; std::memset(b, 0, sizeof(b)); return b[0]; }"
                SHIDARE_HAVE_FORTIFY_SOURCE_3)
            cmake_pop_check_state()
        endif()

        if(SHIDARE_STATIC AND NOT MINGW)
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_FLAGS "-fPIE")
            set(CMAKE_REQUIRED_LINK_OPTIONS "-static-pie")
            check_cxx_source_compiles("int main() { return 0; }" SHIDARE_HAVE_STATIC_PIE)
            cmake_pop_check_state()
        endif()

        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_LINK_OPTIONS "-Wl,-z,relro,-z,now")
        check_cxx_source_compiles("int main() { return 0; }" SHIDARE_HAVE_FULL_RELRO)
        cmake_pop_check_state()

        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_LINK_OPTIONS "-Wl,-z,noexecstack")
        check_cxx_source_compiles("int main() { return 0; }" SHIDARE_HAVE_NOEXECSTACK)
        cmake_pop_check_state()
    endif()
endif()

# Clang の -Wconversion は -Wsign-conversion を含む（GCC は含まない）。
# 盤面や表を int で添字付けする設計なので、符号変換の警告は GCC と同じく無効にする。
foreach(target IN LISTS SHIDARE_TARGETS)
    # 組み込み側が Qt の自動生成を全体で有効にしていても、Shidare の対象には使わない。
    set_target_properties(${target} PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
    get_target_property(SHIDARE_TARGET_TYPE ${target} TYPE)
    if(SHIDARE_STATIC AND NOT MSVC)
        if(SHIDARE_HAVE_STATIC_PIE)
            if(SHIDARE_TARGET_TYPE STREQUAL "EXECUTABLE")
                # CMake の POSITION_INDEPENDENT_CODE ON/OFF は -pie / -no-pie を追加し -static-pie を
                # 上書きするため、未設定のまま -fPIE と -static-pie を明示する。
                target_compile_options(${target} PRIVATE -fPIE)
                target_link_options(${target} PRIVATE -static-pie)
            else()
                set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
            endif()
        elseif(SHIDARE_TARGET_TYPE STREQUAL "EXECUTABLE")
            target_link_options(${target} PRIVATE -static)
        endif()
    elseif(NOT SHIDARE_STATIC AND CMAKE_CXX_LINK_PIE_SUPPORTED)
        set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /utf-8 /GS /guard:cf)
        if(SHIDARE_TARGET_TYPE STREQUAL "EXECUTABLE" OR SHIDARE_TARGET_TYPE STREQUAL "SHARED_LIBRARY")
            target_link_options(${target} PRIVATE /DYNAMICBASE /NXCOMPAT /HIGHENTROPYVA /guard:cf)
            if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|aarch64|arm64)$")
                target_link_options(${target} PRIVATE /CETCOMPAT)
            endif()
        endif()
        if(SHIDARE_ARCH STREQUAL "avx2" OR SHIDARE_ARCH STREQUAL "native")
            target_compile_options(${target} PRIVATE /arch:AVX2)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
        # LTO は、アセンブラのオプションがファイルごとに違うと全部捨てるので、どの対象にも 1 回ずつ付ける。
        if(SHIDARE_UNALIGNED_MOVE_OPTION AND SHIDARE_HAVE_AVX2_KERNELS)
            target_compile_options(${target} PRIVATE ${SHIDARE_UNALIGNED_MOVE_OPTION})
        endif()
        if(SHIDARE_HAVE_STACK_PROTECTOR_STRONG)
            target_compile_options(${target} PRIVATE -fstack-protector-strong)
        endif()
        if(UNIX AND NOT APPLE)
            if(SHIDARE_HAVE_STACK_CLASH_PROTECTION)
                target_compile_options(${target} PRIVATE -fstack-clash-protection)
            endif()
            if(SHIDARE_HAVE_CF_PROTECTION)
                target_compile_options(${target} PRIVATE -fcf-protection=full)
            elseif(SHIDARE_HAVE_BRANCH_PROTECTION)
                target_compile_options(${target} PRIVATE -mbranch-protection=standard)
            endif()
        endif()
        if(UNIX AND NOT APPLE AND NOT SHIDARE_COMPILER_PREDEFINES_FORTIFY)
            if(SHIDARE_HAVE_FORTIFY_SOURCE_3)
                target_compile_options(${target} PRIVATE
                    $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>:-D_FORTIFY_SOURCE=3>)
            else()
                target_compile_options(${target} PRIVATE
                    $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>:-D_FORTIFY_SOURCE=2>)
            endif()
        endif()
        if(UNIX AND NOT APPLE AND
           (SHIDARE_TARGET_TYPE STREQUAL "EXECUTABLE" OR SHIDARE_TARGET_TYPE STREQUAL "SHARED_LIBRARY"))
            if(SHIDARE_HAVE_FULL_RELRO)
                target_link_options(${target} PRIVATE -Wl,-z,relro,-z,now)
            endif()
            if(SHIDARE_HAVE_NOEXECSTACK)
                target_link_options(${target} PRIVATE -Wl,-z,noexecstack)
            endif()
        endif()
        if(SHIDARE_ARCH STREQUAL "avx2")
            target_compile_options(${target} PRIVATE -mavx2 -mfma -mpopcnt -mbmi -mlzcnt)
        elseif(SHIDARE_ARCH STREQUAL "native")
            target_compile_options(${target} PRIVATE -march=native)
        endif()
    endif()
    if(SHIDARE_LTO AND SHIDARE_HAVE_IPO)
        set_target_properties(${target} PROPERTIES
            INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE
            INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO TRUE
            INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL TRUE)
    endif()
    if(SHIDARE_PGO STREQUAL "GENERATE")
        file(MAKE_DIRECTORY "${SHIDARE_PGO_DIR}")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_compile_options(${target} PRIVATE "-fprofile-generate=${SHIDARE_PGO_DIR}")
            target_link_options(${target} PRIVATE "-fprofile-generate=${SHIDARE_PGO_DIR}")
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC)
            target_compile_options(${target} PRIVATE "-fprofile-instr-generate=${SHIDARE_PGO_DIR}/shidare-%p.profraw")
            target_link_options(${target} PRIVATE "-fprofile-instr-generate=${SHIDARE_PGO_DIR}/shidare-%p.profraw")
        elseif(MSVC)
            if(NOT SHIDARE_LTO OR NOT SHIDARE_HAVE_IPO)
                message(FATAL_ERROR "SHIDARE_PGO=GENERATE with MSVC requires SHIDARE_LTO=ON and IPO support")
            endif()
            if(target STREQUAL "shidare")
                target_link_options(${target} PRIVATE
                    "$<$<NOT:$<CONFIG:Debug>>:/GENPROFILE:PGD=${SHIDARE_PGO_DIR}/shidare.pgd>")
            endif()
        else()
            message(FATAL_ERROR "SHIDARE_PGO=GENERATE is not supported for compiler '${CMAKE_CXX_COMPILER_ID}'")
        endif()
    elseif(SHIDARE_PGO STREQUAL "USE")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_compile_options(${target} PRIVATE
                "-fprofile-use=${SHIDARE_PGO_DIR}" -fprofile-correction -Wno-missing-profile)
            target_link_options(${target} PRIVATE
                "-fprofile-use=${SHIDARE_PGO_DIR}" -fprofile-correction)
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC)
            target_compile_options(${target} PRIVATE
                "-fprofile-instr-use=${SHIDARE_PGO_DIR}/shidare.profdata"
                -Wno-profile-instr-out-of-date -Wno-profile-instr-unprofiled)
            target_link_options(${target} PRIVATE
                "-fprofile-instr-use=${SHIDARE_PGO_DIR}/shidare.profdata")
        elseif(MSVC)
            if(NOT SHIDARE_LTO OR NOT SHIDARE_HAVE_IPO)
                message(FATAL_ERROR "SHIDARE_PGO=USE with MSVC requires SHIDARE_LTO=ON and IPO support")
            endif()
            if(target STREQUAL "shidare")
                target_link_options(${target} PRIVATE
                    "$<$<NOT:$<CONFIG:Debug>>:/USEPROFILE:PGD=${SHIDARE_PGO_DIR}/shidare.pgd>")
            endif()
        else()
            message(FATAL_ERROR "SHIDARE_PGO=USE is not supported for compiler '${CMAKE_CXX_COMPILER_ID}'")
        endif()
    endif()
endforeach()
