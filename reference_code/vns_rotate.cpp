#include <iostream>
#include <vector>
#include <algorithm> // 包含 std::rotate
#include <numeric>   // 包含 std::iota
#include <chrono>

int main() {
    // 强制 UTF-8 输出
    #ifdef _WIN32
    system("chcp 65001 > nul");
    #endif

    const int N = 10000;         // 路径长度
    const int ITERATIONS = 50000; // 5万次扰动

    // 1. 连续内存 vector
    std::vector<int> path(N);
    std::iota(path.begin(), path.end(), 0); // 填充 0, 1, 2...

    auto start = std::chrono::high_resolution_clock::now();

    for(int iter=0; iter<ITERATIONS; ++iter) {
        // 模拟 Block-Shift: 将 [first, middle) 区间移到 last 后面
        // 这在 VNS 中非常常见
        // 利用 std::rotate 实现 "循环左移" 的变体
        
        // 假设我们要把 [100, 200) 这一段，移动到 500 这个位置
        // 在 C++ std::rotate 中，这可以通过组合迭代器操作实现
        // std::rotate(first, middle, last) 的作用是将 middle 移动到 first 的位置
        
        // 这里的操作稍显复杂，为了公平对比“内存分配”，我们模拟最纯粹的 rotate 操作
        // 很多 VNS 实现是直接在 vector 上做 rotate
        
        auto first = path.begin() + 100;
        auto middle = path.begin() + 200; // [100, 200) 是要移动的块
        auto last = path.begin() + 500;   // 目标位置
        
        // 这一行代码实现了块移动，且是 In-Place (原地) 的！
        // 它把 [first, last) 范围内的元素旋转，使得 middle 指向的元素变成新的 first
        std::rotate(first, middle, last);
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = end - start;

    std::cout << "C++ (std::rotate): " << ITERATIONS << " 次序列扰动耗时: " << elapsed.count() << " ms\n";
    
    // 验证一下内存地址是否没变 (说明没有重新分配)
    std::cout << "Path 内存首地址: " << path.data() << " (始终不变)\n";

    return 0;
}