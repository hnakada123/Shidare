// .sdata 変換・検査ユーティリティ CLI（shidare_datagen から責務分離）。
//   shidare_sdata_tool --convert-jsonl INPUT --output OUTPUT [--append] [--score-limit C]
//   shidare_sdata_tool --inspect PATH

#include "sdata_io.h"

#include <algorithm>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string inspect_path;
    shogi::sdata_io::ConvertJsonlOptions opt;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            std::cerr << "Usage:\n"
                      << "  " << argv[0]
                      << " --convert-jsonl INPUT --output OUTPUT [--append] [--score-limit C]\n"
                      << "  " << argv[0] << " --inspect PATH\n";
            return 0;
        }
        if (arg == "--append") {
            opt.append = true;
            continue;
        }
        if (i + 1 >= argc) {
            std::cerr << "Missing value for " << arg << "\n";
            return 2;
        }
        const std::string val = argv[++i];
        if (arg == "--convert-jsonl") {
            opt.input_path = val;
        } else if (arg == "--output") {
            opt.output_path = val;
        } else if (arg == "--inspect") {
            inspect_path = val;
        } else if (arg == "--score-limit") {
            try {
                opt.score_limit = std::max(100, std::stoi(val));
            } catch (...) {
                std::cerr << "Invalid --score-limit: " << val << "\n";
                return 2;
            }
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return 2;
        }
    }

    if (!inspect_path.empty()) {
        return shogi::sdata_io::inspect_sdata(inspect_path);
    }
    if (!opt.input_path.empty() && !opt.output_path.empty()) {
        return shogi::sdata_io::convert_jsonl_to_sdata(opt);
    }
    std::cerr << "Specify --inspect PATH or --convert-jsonl INPUT --output OUTPUT\n";
    return 2;
}
