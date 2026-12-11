#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace shogi {

// 呼び出し元を含めて最大 N スレッドで実行する再利用可能なワーカー群。
// active_workers 引数により、スレッドプールを破棄再生成せず稼働ワーカー数だけを動的に絞れる。
class ParallelTeam {
public:
    explicit ParallelTeam(int count) {
        try {
            for (int i = 1; i < std::clamp(count, 1, 128); ++i) {
                threads_.emplace_back([this, i] { worker_loop(static_cast<std::size_t>(i)); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~ParallelTeam() { shutdown(); }
    ParallelTeam(const ParallelTeam&) = delete;
    ParallelTeam& operator=(const ParallelTeam&) = delete;

    std::size_t size() const { return threads_.size() + 1; }

    void run(std::size_t count, std::function<void(std::size_t, std::size_t)> task) {
        run(count, size(), std::move(task));
    }

    void run(std::size_t count, std::size_t active_workers,
             std::function<void(std::size_t, std::size_t)> task) {
        if (count == 0) return;
        const std::size_t workers = std::clamp<std::size_t>(active_workers, 1, size());
        if (workers <= 1 || count == 1) {
            for (std::size_t i = 0; i < count; ++i) task(i, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            task_ = std::move(task);
            per_worker_ = false;
            count_ = count;
            active_workers_ = workers;
            next_.store(0, std::memory_order_relaxed);
            failed_.store(false, std::memory_order_relaxed);
            error_ = nullptr;
            active_ = threads_.size();
            ++generation_;
        }
        start_.notify_all();
        execute(0);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return active_ == 0; });
        task_ = {};
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    }

    void run_all(std::function<void(std::size_t)> task) {
        run_all(size(), std::move(task));
    }

    // 0 .. active_workers-1 の各ワーカーで task(worker_index) をちょうど 1 回ずつ実行する。
    void run_all(std::size_t active_workers, std::function<void(std::size_t)> task) {
        const std::size_t workers = std::clamp<std::size_t>(active_workers, 1, size());
        if (workers <= 1) {
            task(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            per_worker_task_ = std::move(task);
            per_worker_ = true;
            active_workers_ = workers;
            failed_.store(false, std::memory_order_relaxed);
            error_ = nullptr;
            active_ = threads_.size();
            ++generation_;
        }
        start_.notify_all();
        execute(0);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return active_ == 0; });
        per_worker_task_ = {};
        per_worker_ = false;
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    }

private:
    void execute(std::size_t worker) {
        try {
            if (per_worker_) {
                per_worker_task_(worker);
                return;
            }
            while (!failed_.load(std::memory_order_relaxed)) {
                const std::size_t index = next_.fetch_add(1, std::memory_order_relaxed);
                if (index >= count_) break;
                task_(index, worker);
            }
        } catch (...) {
            failed_.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }

    void worker_loop(std::size_t worker) {
        std::size_t generation = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            start_.wait(lock, [&] { return exiting_ || generation_ != generation; });
            if (exiting_) return;
            generation = generation_;
            const bool participate = worker < active_workers_;
            lock.unlock();
            if (participate) execute(worker);
            lock.lock();
            if (--active_ == 0) done_.notify_one();
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            exiting_ = true;
        }
        start_.notify_all();
        for (auto& thread : threads_) thread.join();
    }

    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::vector<std::thread> threads_;
    std::function<void(std::size_t, std::size_t)> task_;
    std::function<void(std::size_t)> per_worker_task_;
    bool per_worker_ = false;
    std::atomic_size_t next_{0};
    std::atomic_bool failed_{false};
    std::size_t count_ = 0;
    std::size_t active_ = 0;
    std::size_t active_workers_ = 1;
    std::size_t generation_ = 0;
    bool exiting_ = false;
    std::exception_ptr error_;
};

}  // namespace shogi
