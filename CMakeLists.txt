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

# 詰み探索ライブラリ。GUI（ShogiBoardQ など）が詰み探索だけを組み込むための単位で、
# 詰み探索が依存する局面実装（position.cpp）も含む。名前は組み込み側から見た役割を表す。
add_library(shidare_tsume STATIC src/position.cpp src/tsume.cpp)
target_include_directories(shidare_tsume SYSTEM PUBLIC src)
target_link_libraries(shidare_tsume PUBLIC Threads::Threads)
set_target_properties(shidare_tsume PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)

# 通常探索と評価を本体・単体テストで共有し、同じソースの二重コンパイルを避ける。
add_library(shidare_search STATIC src/search.cpp src/time_manager.cpp src/evaluation.cpp src/nnue.cpp)
target_link_libraries(shidare_search PUBLIC shidare_tsume)
set_target_properties(shidare_search PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)

add_executable(shidare
    src/main.cpp
    src/book.cpp
    src/engine_paths.cpp
    src/usi_bench.cpp
    src/usi_diagnostics.cpp
    src/usi_engine.cpp
    src/usi_options.cpp
    src/usi_protocol.cpp
)

target_include_directories(shidare PRIVATE src)
target_link_libraries(shidare PRIVATE shidare_search)
set_target_properties(shidare PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)

# 実行ファイル・説明書・ライセンスの配置。定跡同梱物は出典確認付きのpackage_release.pyで作成する。
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    install(TARGETS shidare RUNTIME DESTINATION . COMPONENT Runtime)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/README.md")
        install(FILES README.md DESTINATION . COMPONENT Runtime)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
        install(FILES LICENSE DESTINATION . COMPONENT Runtime)
    endif()
endif()

# 単体テストは Shidare 自体をビルドするときだけ既定で有効にする
# （ShogiBoardQ などから add_subdirectory されたときは無効）
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(SHIDARE_BUILD_TESTS_DEFAULT ON)
else()
    set(SHIDARE_BUILD_TESTS_DEFAULT OFF)
endif()
option(SHIDARE_BUILD_TESTS "Shidare の単体テストをビルドする" ${SHIDARE_BUILD_TESTS_DEFAULT})

set(SHIDARE_TARGETS shidare shidare_tsume shidare_search)
option(SHIDARE_BUILD_BOOK_TOOLS "Build opening-book validation and match tools" ${SHIDARE_BUILD_TESTS_DEFAULT})
if(SHIDARE_BUILD_BOOK_TOOLS)
    add_executable(shidare_book_positions tools/native/book_positions.cpp)
    target_link_libraries(shidare_book_positions PRIVATE shidare_tsume)
    set_target_properties(shidare_book_positions PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
    list(APPEND SHIDARE_TARGETS shidare_book_positions)
    add_executable(shidare_match_referee tools/native/match_referee.cpp)
    target_link_libraries(shidare_match_referee PRIVATE shidare_tsume)
    set_target_properties(shidare_match_referee PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
    list(APPEND SHIDARE_TARGETS shidare_match_referee)
    add_executable(shidare_datagen tools/native/datagen.cpp)
    target_link_libraries(shidare_datagen PRIVATE shidare_search)
    set_target_properties(shidare_datagen PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
    list(APPEND SHIDARE_TARGETS shidare_datagen)
    if(UNIX)
        add_library(shidare_sdata SHARED tools/native/sdata_loader.cpp)
        target_include_directories(shidare_sdata PRIVATE src)
        set_target_properties(shidare_sdata PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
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
if(SHIDARE_BUILD_TESTS)
    enable_testing()
    add_executable(shidare_tests
        tests/test_main.cpp
        tests/test_position.cpp
        tests/test_tsume.cpp
        tests/test_parallel.cpp
        tests/test_search.cpp
        tests/test_transposition.cpp
        tests/test_evaluation.cpp
        tests/test_evaluation_weights.cpp
        tests/test_time_manager.cpp
    )
    target_link_libraries(shidare_tests PRIVATE shidare_search)
    set_target_properties(shidare_tests PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
    add_test(NAME shidare_tests COMMAND shidare_tests)
    if(SHIDARE_BUILD_BOOK_TOOLS)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME shidare_book_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_book.py
                --engine $<TARGET_FILE:shidare>
                --validator $<TARGET_FILE:shidare_book_positions>)
            add_test(NAME shidare_match_book_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_match_book.py
                --engine $<TARGET_FILE:shidare>
                --referee $<TARGET_FILE:shidare_match_referee>)
            add_test(NAME shidare_diagnose_book_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_diagnose_book.py)
            add_test(NAME shidare_nnue_training_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nnue_training.py --engine $<TARGET_FILE:shidare>)
            add_test(NAME shidare_strength_tools_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_strength_tools.py
                --engine $<TARGET_FILE:shidare> --referee $<TARGET_FILE:shidare_match_referee>)
            add_test(NAME shidare_loss_analysis_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_loss_analysis.py)
            add_test(NAME shidare_ablation_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ablate_search.py)
            add_test(NAME shidare_leaf_teacher_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_leaf_teacher.py
                --engine $<TARGET_FILE:shidare> --referee $<TARGET_FILE:shidare_match_referee>)
            execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy, scipy"
                RESULT_VARIABLE SHIDARE_HAVE_TUNING_PYTHON OUTPUT_QUIET ERROR_QUIET)
            if(SHIDARE_HAVE_TUNING_PYTHON EQUAL 0)
                add_test(NAME shidare_evaluation_tuning_tests COMMAND ${Python3_EXECUTABLE} -B
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tune_evaluation.py)
            endif()
            add_test(NAME shidare_match_search_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_match_search.py
                --engine $<TARGET_FILE:shidare>
                --referee $<TARGET_FILE:shidare_match_referee>)
            add_test(NAME shidare_usi_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_engine.py $<TARGET_FILE:shidare>)
            add_test(NAME shidare_search_regressions COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_search_regressions.py
                --engine $<TARGET_FILE:shidare>
                --referee $<TARGET_FILE:shidare_match_referee>)
            add_test(NAME shidare_compare_books_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compare_books.py
                --engine $<TARGET_FILE:shidare>
                --referee $<TARGET_FILE:shidare_match_referee>)
            add_test(NAME shidare_package_release_tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_package_release.py
                --engine $<TARGET_FILE:shidare>)
        endif()
    endif()
    list(APPEND SHIDARE_TARGETS shidare_tests)
endif()

set(SHIDARE_ARCH "portable" CACHE STRING
    "Target CPU optimization profile: portable (default), avx2, native")
set_property(CACHE SHIDARE_ARCH PROPERTY STRINGS portable avx2 native)

# Clang の -Wconversion は -Wsign-conversion を含む（GCC は含まない）。
# 盤面や表を int で添字付けする設計なので、符号変換の警告は GCC と同じく無効にする。
foreach(target IN LISTS SHIDARE_TARGETS)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /utf-8)
        if(SHIDARE_ARCH STREQUAL "avx2" OR SHIDARE_ARCH STREQUAL "native")
            target_compile_options(${target} PRIVATE /arch:AVX2)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
        if(SHIDARE_ARCH STREQUAL "avx2")
            target_compile_options(${target} PRIVATE -mavx2 -mfma -mpopcnt -mbmi -mlzcnt)
        elseif(SHIDARE_ARCH STREQUAL "native")
            target_compile_options(${target} PRIVATE -march=native)
        elseif(NOT SHIDARE_ARCH STREQUAL "portable")
            message(FATAL_ERROR "Unsupported SHIDARE_ARCH='${SHIDARE_ARCH}' (expected portable, avx2, or native)")
        endif()
    endif()
endforeach()
