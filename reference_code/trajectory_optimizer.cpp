#include <iostream>
#include <vector>
#include <cmath>
#include <Eigen/Dense>
#include <Eigen/Sparse> // 必须包含：用于构建稀疏矩阵

using namespace std;
using namespace Eigen;

// --- 配置参数 ---
const int ORDER = 7;             // Minimum-Snap 标准 7 阶多项式
const int N_COEFF = ORDER + 1;   // 每个段 8 个系数
const double TIME_STEP = 0.2;    // 时间采样间隔 (越小越安全，但矩阵越大)
const double CORRIDOR_R = 0.5;   // 安全走廊半径

// 定义 1D 盒子约束 (x_min, x_max)
struct BoxConstraint {
    double min_val;
    double max_val;
};

class SafeCorridorOptimizer {
public:
    // ---------------------------------------------------------
    // 简历核心点：构建 Minimum-Snap 的 Q 矩阵 (Hessian Matrix)
    // ---------------------------------------------------------
    // 输入：T (这一段轨迹的持续时间)
    // 输出：8x8 的矩阵 Q
    MatrixXd computeQ(double T) {
        MatrixXd Q = MatrixXd::Zero(N_COEFF, N_COEFF);

        // 数学推导（面试必问）：
        // 目标函数 J = ∫ (p''''(t))^2 dt，即最小化 4 阶导数(Snap)的平方积分
        // 多项式 p(t) = c0 + c1*t + c2*t^2 + ... + c7*t^7
        // 4阶导数 p''''(t) 从 c4 开始有值
        
        // 这里的 i 和 j 代表多项式系数的下标 (c_i, c_j)
        // 公式推导繁琐，但结论是：Q_ij = [ i*(i-1)*(i-2)*(i-3) * j*(j-1)*(j-2)*(j-3) / (i+j-7) ] * T^(i+j-7)

        for (int i = 4; i < N_COEFF; ++i) {
            for (int j = 4; j < N_COEFF; ++j) {
                // 1. 计算导数系数的乘积 (factorial part)
                // 比如对 t^4 求 4 次导，系数变成 4*3*2*1 = 24
                double fac_i = 1.0;
                for (int k = 0; k < 4; ++k) fac_i *= (i - k);

                double fac_j = 1.0;
                for (int k = 0; k < 4; ++k) fac_j *= (j - k);

                // 2. 积分部分的指数计算
                // ∫ t^(i-4) * t^(j-4) dt = [ 1/(i+j-7) * t^(i+j-7) ] 从 0 到 T
                double power_val = pow(T, i + j - 7);
                
                // 3. 填入矩阵
                Q(i, j) = (fac_i * fac_j) / (i + j - 7) * power_val;
            }
        }
        return Q;
    }

    // ---------------------------------------------------------
    //简历核心点：安全走廊 (Safe Corridor) 约束构建
    // ---------------------------------------------------------
    // 简单策略：沿着初始路径，每两个点之间生成一个盒子
    vector<BoxConstraint> generateCorridor(const VectorXd& path_points) {
        vector<BoxConstraint> boxes;
        // 逻辑：以路径点为中心，向两边扩充半径
        // 在实际项目中，这里会结合八叉树(Octomap)或KD-Tree做碰撞检测
        for (int i = 0; i < path_points.size() - 1; ++i) {
            double p1 = path_points[i];
            double p2 = path_points[i+1];
            
            // 盒子的范围要包含这一段路，并加上安全半径
            double min_p = min(p1, p2) - CORRIDOR_R;
            double max_p = max(p1, p2) + CORRIDOR_R;
            
            boxes.push_back({min_p, max_p});
        }
        return boxes;
    }

    // ---------------------------------------------------------
    // 3. 构建稀疏约束矩阵 A (核心中的核心)
    // ---------------------------------------------------------
    // 目标：构建 l <= A*c <= u
    // c 是所有段的系数向量 [c_seg1, c_seg2, ...]
    void buildSparseConstraintMatrix(
        const vector<double>& segment_times, // 每段的时间 T
        const vector<BoxConstraint>& boxes,  // 每段的盒子约束
        SparseMatrix<double>& A,             // 输出：稀疏矩阵 A
        VectorXd& lower_bound,               // 输出：下界 l
        VectorXd& upper_bound                // 输出：上界 u
    ) {
        int n_seg = segment_times.size();
        int n_vars = n_seg * N_COEFF; // 总变量数

        // 预估约束数量：
        // 1. 连续性约束 (C3连续: Pos, Vel, Acc, Jerk) -> (n_seg-1) * 4
        // 2. 走廊约束 (时间采样) -> n_seg * (T/dt)
        // 3. 起终点固定 (Pos, Vel, Acc) -> 2 * 3
        // 为了演示清晰，我们只重点实现【走廊采样约束】
        
        vector<Triplet<double>> tripletList; // 用于构造稀疏矩阵
        vector<double> lb_list, ub_list;

        int row_idx = 0;

        // --- A. 走廊约束 (Time Sampling Constraints) ---
        cout << "\n[正在构建稀疏矩阵 A] 添加时间采样约束..." << endl;
        
        for (int k = 0; k < n_seg; ++k) {
            double T = segment_times[k];
            double t = 0.0;
            
            // 在这一段的时间内进行采样：0, dt, 2dt ... T
            while (t <= T + 1e-4) {
                // 对于当前时刻 t，构建多项式向量 P(t) = [1, t, t^2, ... t^7]
                // 约束公式： box_min <= P(t) * c_k <= box_max
                
                // 列索引偏移量 (因为 c_k 在整个变量向量中的位置)
                int col_offset = k * N_COEFF; 

                // 填充这一行的系数
                double t_pow = 1.0;
                for (int j = 0; j < N_COEFF; ++j) {
                    if (abs(t_pow) > 1e-5) { // 稀疏矩阵优化：只存非零值
                        tripletList.push_back(Triplet<double>(row_idx, col_offset + j, t_pow));
                    }
                    t_pow *= t;
                }

                // 设置对应的上下界 (即盒子的边界)
                lb_list.push_back(boxes[k].min_val);
                ub_list.push_back(boxes[k].max_val);

                row_idx++; // 下一个采样点，换一行
                t += TIME_STEP;
            }
        }
        
        // --- B. 连续性约束 (Continuity) ---
        // (为了代码简洁，这里略去 C3 连续性的 4 行代码，面试重点讲上面的采样)
        // 逻辑是： Seg_k(T) - Seg_{k+1}(0) = 0

        // --- 构造最终矩阵 ---
        int n_constraints = row_idx;
        A.resize(n_constraints, n_vars);
        A.setFromTriplets(tripletList.begin(), tripletList.end());

        lower_bound = Map<VectorXd>(lb_list.data(), n_constraints);
        upper_bound = Map<VectorXd>(ub_list.data(), n_constraints);

        cout << "  -> 约束构建完成！" << endl;
        cout << "  -> 矩阵尺寸: " << A.rows() << "x" << A.cols() << endl;
        cout << "  -> 非零元素: " << A.nonZeros() << " (稀疏度极高)" << endl;
    }
};

int main() {
    #ifdef _WIN32
    system("chcp 65001 > nul");
    #endif

    SafeCorridorOptimizer optimizer;

    // 1. 模拟初始路径 (比如 A* 搜出来的 x 轴坐标)
    // 3段路： 0 -> 2 -> 5 -> 6
    VectorXd path_x(4);
    path_x << 0.0, 2.0, 5.0, 6.0;
    
    // 假设每段耗时 2秒, 3秒, 1秒
    vector<double> times = {2.0, 3.0, 1.0}; 

    // 2. 生成安全走廊 (Box Generation)
    cout << "=== 步骤 2: 生成安全走廊 (AABB) ===" << endl;
    auto boxes = optimizer.generateCorridor(path_x);
    for(size_t i=0; i<boxes.size(); ++i) {
        cout << "Segment " << i << ": [" << boxes[i].min_val << ", " << boxes[i].max_val << "]" << endl;
    }

    // 3. 构建稀疏约束矩阵 (核心展示)
    cout << "\n=== 步骤 3: 构建稀疏约束矩阵 (Time Sampling) ===" << endl;
    SparseMatrix<double> A;
    VectorXd l, u;
    
    optimizer.buildSparseConstraintMatrix(times, boxes, A, l, u);

    // 4. (面试话术) 模拟调用 OSQP
    cout << "\n=== 步骤 4: 求解器对接 (Mock OSQP) ===" << endl;
    cout << "[面试官]: 拿到矩阵 A, l, u 后你怎么做？" << endl;
    cout << "[你]: 我会将它们连同 Hessian 矩阵 P (由 computeQ 组成) 传入 OSQP求解器。" << endl;
    cout << "      OSQP 专门针对这种稀疏 QP 问题优化，能在毫秒级解出所有多项式系数 c。" << endl;

    return 0;
}