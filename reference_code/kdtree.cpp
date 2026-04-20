#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>
#include <memory>
#include <cmath>

#ifdef _WIN32
#include <windows.h>
#endif

// ----------------------------------------------------------------
// 1. 数据结构设计：极致紧凑 (Cache Friendly)
// ----------------------------------------------------------------

// 基础点结构 (16 bytes)
struct Point {
    float x, y, z;
    int id;
    
    // 方便用维度索引访问
    float operator[](int dim) const {
        return (dim == 0) ? x : (dim == 1 ? y : z);
    }
};

// 树节点结构 (优化版)
// 不再使用 Node* left, right (16字节)
// 改用 int left, right (8字节) -> 内存占用减少，且对齐更紧凑
struct Node {
    Point point;     // 数据域
    int left = -1;   // 左子树在 vector 中的下标 (-1 表示空)
    int right = -1;  // 右子树在 vector 中的下标 (-1 表示空)

    Node(const Point& p) : point(p) {}
};

// ----------------------------------------------------------------
// 2. 扁平化 KD-Tree 类 (Flattened KD-Tree)
// ----------------------------------------------------------------
class FlattenedKDTree {
public:
    // 【核心优化】：内存池
    // 所有节点都住在这个 vector 里，物理内存连续
    std::vector<Node> nodes; 
    int root_index = -1;

    // 建树入口
    void build(std::vector<Point>& points) {
        if (points.empty()) return;
        
        // 1. 预分配内存：避免 vector 扩容时的拷贝开销 (这是工程优化的关键细节)
        nodes.clear();
        nodes.reserve(points.size()); 

        // 2. 递归建树
        root_index = buildRecursive(points.begin(), points.end(), 0);
    }

    // 范围查询入口
    void rangeQuery(const Point& low, const Point& high, std::vector<Point>& result) {
        rangeQueryRecursive(root_index, low, high, 0, result);
    }

private:
    // 递归构建：返回的是 index (int)，而不是指针
    template<typename Iter>
    int buildRecursive(Iter start, Iter end, int depth) {
        if (start >= end) return -1;

        int dim = depth % 3;
        Iter mid = start + (end - start) / 2;

        // 【核心算法保持不变】：依然是 nth_element
        // 这步保证了空间上的数据局部性
        std::nth_element(start, mid, end, [dim](const Point& a, const Point& b) {
            return a[dim] < b[dim];
        });

        // 【内存优化】：直接在 vector 尾部构造节点
        // 这保证了节点在内存池中是紧密排列的
        nodes.emplace_back(*mid);
        int current_idx = nodes.size() - 1; 

        // 递归构建子树
        // 注意：先拿到 index 再赋值，因为递归过程中 nodes.size() 会变
        int left_idx = buildRecursive(start, mid, depth + 1);
        int right_idx = buildRecursive(mid + 1, end, depth + 1);

        // 回填索引关系
        nodes[current_idx].left = left_idx;
        nodes[current_idx].right = right_idx;

        return current_idx;
    }

    // 递归查询：通过数组下标访问
    void rangeQueryRecursive(int node_idx, const Point& low, const Point& high, int depth, std::vector<Point>& result) {
        if (node_idx == -1) return;

        // 直接数组访问，速度极快
        const Point& p = nodes[node_idx].point;

        // 检查范围
        if (p.x >= low.x && p.x <= high.x && 
            p.y >= low.y && p.y <= high.y && 
            p.z >= low.z && p.z <= high.z) {
            result.push_back(p);
        }

        int dim = depth % 3;
        
        // 剪枝逻辑不变，变的是访问方式 (nodes[node_idx].left)
        if (low[dim] <= p[dim]) 
            rangeQueryRecursive(nodes[node_idx].left, low, high, depth + 1, result);
        if (high[dim] >= p[dim]) 
            rangeQueryRecursive(nodes[node_idx].right, low, high, depth + 1, result);
    }
};

// ----------------------------------------------------------------
// 3. 测试主程序
// ----------------------------------------------------------------
int main() {
    #ifdef _WIN32
    SetConsoleOutputCP(65001); 
    #endif

    const int NUM_POINTS = 100000; // 10w 点
    std::vector<Point> points(NUM_POINTS);
    
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0, 100);
    for(int i=0; i<NUM_POINTS; ++i) {
        points[i] = {dis(gen), dis(gen), dis(gen), i};
    }

    FlattenedKDTree tree;

    // 1. 测试建树
    auto start = std::chrono::high_resolution_clock::now();
    tree.build(points);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> build_ms = end - start;
    
    std::cout << "=== 优化版 KD-Tree (Array Based) ===\n";
    std::cout << "1. [建树] 规模: " << NUM_POINTS << ", 耗时: " << build_ms.count() << " ms\n";
    // 关键：展示内存连续性
    std::cout << "   [内存] 节点池容量: " << tree.nodes.capacity() << ", 实际大小: " << tree.nodes.size() << "\n";

    // 2. 测试查询
    std::vector<Point> results;
    results.reserve(1000);
    
    start = std::chrono::high_resolution_clock::now();
    for(int i=0; i<1000; ++i) {
        results.clear();
        Point low = {dis(gen), dis(gen), dis(gen)};
        Point high = {low.x + 5.0f, low.y + 5.0f, low.z + 5.0f};
        tree.rangeQuery(low, high, results);
    }
    end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> query_ms = end - start;

    std::cout << "2. [查询] 1000次随机搜索, 总耗时: " << query_ms.count() << " ms\n";

    return 0;
}