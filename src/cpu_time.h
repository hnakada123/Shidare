#pragma once

namespace shogi {

// プロセス全体（全ワーカー）の消費 CPU 時間（秒）。取得できなければ負値を返す。
double process_cpu_seconds();

}  // namespace shogi
