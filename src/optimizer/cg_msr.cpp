#include "uav_planner/optimizer/cg_msr.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Sparse>
#include <OsqpEigen/OsqpEigen.h>

namespace uav_planner::optimizer {
namespace {

constexpr double kTimeSamplingStep = 0.2;
constexpr double kBaseCorridorRadius = 0.55;
constexpr double kCorridorScale = 0.8;
constexpr double kMinimumCorridorRadius = 0.15;
constexpr double kDefaultSegmentTime = 1.0;
constexpr double kNominalCruiseSpeed = 1.5;
constexpr double kSlackPenalty = 1e5;
constexpr double kSlackLinearPenalty = 1e5;
constexpr int kCorridorDerivativeOrder = 3;

int GlobalIndex(int segment, int dimension, int coefficient) {
    return segment * CorridorGuidedOptimizer::kNumCoefficients * CorridorGuidedOptimizer::kSpatialDimension +
           dimension * CorridorGuidedOptimizer::kNumCoefficients + coefficient;
}

}  // namespace

Trajectory CorridorGuidedOptimizer::optimize(const std::vector<Point3D>& path,
                                             const geometry::PointCloudEnvironment& env) const {
    if (path.size() < 2) {
        return fallbackTrajectory(path);
    }

    const std::vector<double> segment_times = estimateSegmentTimes(path);
    const std::vector<BoxConstraint> corridors = generateCorridor(path, env);

    QPProblem problem;
    problem.P = buildGlobalHessian(segment_times);
    problem.num_polynomial_variables = static_cast<int>(problem.P.rows());
    problem.q = Eigen::VectorXd::Zero(problem.P.rows());
    buildSparseConstraintMatrix(path, segment_times, corridors, problem.A, problem.l, problem.u);

    Eigen::MatrixXd solution;
    if (!solveQP(problem, solution)) {
        Trajectory invalid = fallbackTrajectory(path);
        invalid.is_valid = false;
        return invalid;
    }

    std::vector<Point3D> refined_points;
    refined_points.reserve(path.size() * 5);

    for (std::size_t seg = 0; seg < segment_times.size(); ++seg) {
        Eigen::Matrix<double, kNumCoefficients, 3> coeff =
            solution.middleRows(static_cast<Eigen::Index>(seg * kNumCoefficients), kNumCoefficients);
        const double duration = segment_times[seg];
        for (double t = 0.0; t < duration; t += kTimeSamplingStep) {
            refined_points.push_back(evaluatePiece(coeff, t));
        }
    }
    refined_points.push_back(path.back());

    Trajectory trajectory;
    trajectory.points = std::move(refined_points);
    trajectory.is_valid = true;
    for (std::size_t i = 1; i < trajectory.points.size(); ++i) {
        trajectory.total_length += (trajectory.points[i] - trajectory.points[i - 1]).norm();
    }

    double peak_snap = 0.0;
    for (std::size_t i = 4; i < trajectory.points.size(); ++i) {
        const Point3D snap = trajectory.points[i] - 4.0 * trajectory.points[i - 1] + 6.0 * trajectory.points[i - 2] -
                             4.0 * trajectory.points[i - 3] + trajectory.points[i - 4];
        peak_snap = std::max(peak_snap, snap.norm());
    }
    trajectory.peak_snap = peak_snap;
    return trajectory;
}

Eigen::Matrix<double, CorridorGuidedOptimizer::kNumCoefficients, CorridorGuidedOptimizer::kNumCoefficients>
CorridorGuidedOptimizer::computeQ(double segment_time) const {
    Eigen::Matrix<double, kNumCoefficients, kNumCoefficients> Q;
    Q.setZero();

    // Minimum-Snap 的核心目标是最小化：
    //   J = ∫_0^T (p''''(t))^2 dt
    // 设七阶多项式：
    //   p(t) = c0 + c1 t + c2 t^2 + ... + c7 t^7
    // 则四阶导从 c4 开始非零：
    //   d^4/dt^4 (t^i) = i(i-1)(i-2)(i-3) * t^(i-4)
    // 所以 Hessian 中第 (i,j) 项来自：
    //   ∫_0^T [i(i-1)(i-2)(i-3)t^(i-4)] [j(j-1)(j-2)(j-3)t^(j-4)] dt
    //   = i(i-1)(i-2)(i-3) * j(j-1)(j-2)(j-3) / (i+j-7) * T^(i+j-7)
    // 这就是 Minimum-Snap Q 矩阵的闭式表达，是优化器最核心的数学资产。
    for (int i = 4; i < kNumCoefficients; ++i) {
        double factor_i = 1.0;
        for (int k = 0; k < 4; ++k) {
            factor_i *= static_cast<double>(i - k);
        }

        for (int j = 4; j < kNumCoefficients; ++j) {
            double factor_j = 1.0;
            for (int k = 0; k < 4; ++k) {
                factor_j *= static_cast<double>(j - k);
            }

            const double exponent = static_cast<double>(i + j - 7);
            Q(i, j) = factor_i * factor_j * std::pow(segment_time, exponent) / exponent;
        }
    }

    return Q;
}

std::vector<CorridorGuidedOptimizer::BoxConstraint>
CorridorGuidedOptimizer::generateCorridor(const std::vector<Point3D>& path,
                                          const geometry::PointCloudEnvironment& env) const {
    std::vector<BoxConstraint> corridors;
    corridors.reserve(path.size() - 1);

    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        const Point3D& start = path[i];
        const Point3D& end = path[i + 1];
        const double d0 = env.getMinDistance(start);
        const double d1 = env.getMinDistance(end);
        const double clearance = std::min(d0, d1);
        const double radius = std::max(kMinimumCorridorRadius,
                                       std::min(kBaseCorridorRadius, clearance * kCorridorScale));

        BoxConstraint box;
        box.min_corner = start.cwiseMin(end) - Point3D::Constant(radius);
        box.max_corner = start.cwiseMax(end) + Point3D::Constant(radius);
        corridors.push_back(box);
    }

    return corridors;
}

std::vector<double> CorridorGuidedOptimizer::estimateSegmentTimes(const std::vector<Point3D>& path) const {
    std::vector<double> segment_times;
    segment_times.reserve(path.size() - 1);

    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        const double distance = (path[i + 1] - path[i]).norm();
        segment_times.push_back(std::max(kDefaultSegmentTime, distance / kNominalCruiseSpeed));
    }

    return segment_times;
}

void CorridorGuidedOptimizer::buildSparseConstraintMatrix(const std::vector<Point3D>& path,
                                                          const std::vector<double>& segment_times,
                                                          const std::vector<BoxConstraint>& corridors,
                                                          Eigen::SparseMatrix<double>& A,
                                                          Eigen::VectorXd& lower_bound,
                                                          Eigen::VectorXd& upper_bound) const {
    const int num_segments = static_cast<int>(segment_times.size());
    const int num_variables = num_segments * kNumCoefficients * kSpatialDimension;

    std::vector<Eigen::Triplet<double>> triplets;
    std::vector<double> lower;
    std::vector<double> upper;
    triplets.reserve(num_segments * 256);
    lower.reserve(num_segments * 64);
    upper.reserve(num_segments * 64);

    int row = 0;

    for (int seg = 0; seg < num_segments; ++seg) {
        const double duration = segment_times[seg];
        for (double t = 0.0; t <= duration + 1e-8; t += kTimeSamplingStep) {
            const Eigen::VectorXd basis = polynomialBasis(std::min(t, duration));
            for (int dim = 0; dim < kSpatialDimension; ++dim) {
                for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
                    triplets.emplace_back(row, GlobalIndex(seg, dim, coeff), basis[coeff]);
                }
                lower.push_back(corridors[seg].min_corner[dim]);
                upper.push_back(corridors[seg].max_corner[dim]);
                ++row;
            }
        }
    }

    for (int derivative = 0; derivative <= kCorridorDerivativeOrder; ++derivative) {
        const Eigen::VectorXd basis = derivativeBasis(0.0, derivative);
        for (int dim = 0; dim < kSpatialDimension; ++dim) {
            for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
                triplets.emplace_back(row, GlobalIndex(0, dim, coeff), basis[coeff]);
            }
            const double target = derivative == 0 ? path.front()[dim] : 0.0;
            lower.push_back(target);
            upper.push_back(target);
            ++row;
        }
    }

    const int last_segment = num_segments - 1;
    const double last_time = segment_times.back();
    for (int derivative = 0; derivative <= kCorridorDerivativeOrder; ++derivative) {
        const Eigen::VectorXd basis = derivativeBasis(last_time, derivative);
        for (int dim = 0; dim < kSpatialDimension; ++dim) {
            for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
                triplets.emplace_back(row, GlobalIndex(last_segment, dim, coeff), basis[coeff]);
            }
            const double target = derivative == 0 ? path.back()[dim] : 0.0;
            lower.push_back(target);
            upper.push_back(target);
            ++row;
        }
    }

    for (int seg = 0; seg < num_segments - 1; ++seg) {
        const double end_time = segment_times[seg];
        for (int derivative = 0; derivative <= kCorridorDerivativeOrder; ++derivative) {
            const Eigen::VectorXd left_basis = derivativeBasis(end_time, derivative);
            const Eigen::VectorXd right_basis = derivativeBasis(0.0, derivative);
            for (int dim = 0; dim < kSpatialDimension; ++dim) {
                for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
                    triplets.emplace_back(row, GlobalIndex(seg, dim, coeff), left_basis[coeff]);
                    triplets.emplace_back(row, GlobalIndex(seg + 1, dim, coeff), -right_basis[coeff]);
                }
                lower.push_back(0.0);
                upper.push_back(0.0);
                ++row;
            }
        }
    }

    A.resize(row, num_variables);
    A.setFromTriplets(triplets.begin(), triplets.end());
    lower_bound = Eigen::Map<Eigen::VectorXd>(lower.data(), static_cast<Eigen::Index>(lower.size()));
    upper_bound = Eigen::Map<Eigen::VectorXd>(upper.data(), static_cast<Eigen::Index>(upper.size()));
}

Eigen::SparseMatrix<double> CorridorGuidedOptimizer::buildGlobalHessian(const std::vector<double>& segment_times) const {
    const int num_segments = static_cast<int>(segment_times.size());
    const int num_polynomial_variables = num_segments * kNumCoefficients * kSpatialDimension;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(num_segments * kSpatialDimension * kNumCoefficients * kNumCoefficients);

    for (int seg = 0; seg < num_segments; ++seg) {
        const auto local_q = computeQ(segment_times[seg]);
        for (int dim = 0; dim < kSpatialDimension; ++dim) {
            for (int r = 0; r < kNumCoefficients; ++r) {
                for (int c = 0; c < kNumCoefficients; ++c) {
                    if (std::abs(local_q(r, c)) > 1e-12) {
                        triplets.emplace_back(GlobalIndex(seg, dim, r), GlobalIndex(seg, dim, c), local_q(r, c));
                    }
                }
            }
        }
    }

    Eigen::SparseMatrix<double> hessian(num_polynomial_variables, num_polynomial_variables);
    hessian.setFromTriplets(triplets.begin(), triplets.end());
    return hessian;
}

Eigen::VectorXd CorridorGuidedOptimizer::polynomialBasis(double t) const {
    Eigen::VectorXd basis(kNumCoefficients);
    basis[0] = 1.0;
    for (int i = 1; i < kNumCoefficients; ++i) {
        basis[i] = basis[i - 1] * t;
    }
    return basis;
}

Eigen::VectorXd CorridorGuidedOptimizer::derivativeBasis(double t, int derivative_order) const {
    Eigen::VectorXd basis = Eigen::VectorXd::Zero(kNumCoefficients);
    for (int coeff = derivative_order; coeff < kNumCoefficients; ++coeff) {
        double scale = 1.0;
        for (int k = 0; k < derivative_order; ++k) {
            scale *= static_cast<double>(coeff - k);
        }
        basis[coeff] = scale * std::pow(t, coeff - derivative_order);
    }
    return basis;
}

Point3D CorridorGuidedOptimizer::evaluatePiece(
    const Eigen::Matrix<double, kNumCoefficients, 3>& coefficients,
    double t) const {
    const Eigen::VectorXd basis = polynomialBasis(t);
    return coefficients.transpose() * basis;
}

Trajectory CorridorGuidedOptimizer::fallbackTrajectory(const std::vector<Point3D>& path) const {
    Trajectory trajectory;
    trajectory.points = path;
    trajectory.is_valid = true;
    for (std::size_t i = 1; i < path.size(); ++i) {
        trajectory.total_length += (path[i] - path[i - 1]).norm();
    }
    return trajectory;
}

bool CorridorGuidedOptimizer::solveQP(QPProblem& problem, Eigen::MatrixXd& solution) const {
    const int base_variable_count = problem.num_polynomial_variables;
    const int constraint_count = static_cast<int>(problem.A.rows());

    // 第一级兜底：软约束重规划。
    // 为每条约束引入一个非负 slack，使严格走廊边界退化为可轻微越界的软约束：
    //   l - s <= A x <= u + s,  s >= 0
    // 然后在目标中加入超大惩罚，让 slack 只有在硬约束不可行时才会被激活。
    problem.num_slack_variables = constraint_count;
    const int total_variable_count = base_variable_count + problem.num_slack_variables;

    std::vector<Eigen::Triplet<double>> p_triplets;
    p_triplets.reserve(problem.P.nonZeros() + problem.num_slack_variables);
    for (int k = 0; k < problem.P.outerSize(); ++k) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(problem.P, k); it; ++it) {
            p_triplets.emplace_back(it.row(), it.col(), it.value());
        }
    }
    for (int slack = 0; slack < problem.num_slack_variables; ++slack) {
        const int slack_index = base_variable_count + slack;
        p_triplets.emplace_back(slack_index, slack_index, kSlackPenalty);
    }
    Eigen::SparseMatrix<double> augmented_P(total_variable_count, total_variable_count);
    augmented_P.setFromTriplets(p_triplets.begin(), p_triplets.end());
    problem.P = std::move(augmented_P);

    Eigen::VectorXd augmented_q = Eigen::VectorXd::Zero(total_variable_count);
    if (problem.q.size() == base_variable_count) {
        augmented_q.head(base_variable_count) = problem.q;
    }
    augmented_q.tail(problem.num_slack_variables).setConstant(kSlackLinearPenalty);
    problem.q = std::move(augmented_q);

    std::vector<Eigen::Triplet<double>> a_triplets;
    a_triplets.reserve(problem.A.nonZeros() + 2 * problem.num_slack_variables);
    for (int k = 0; k < problem.A.outerSize(); ++k) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(problem.A, k); it; ++it) {
            a_triplets.emplace_back(it.row(), it.col(), it.value());
        }
    }
    for (int row = 0; row < constraint_count; ++row) {
        const int slack_index = base_variable_count + row;
        a_triplets.emplace_back(row, slack_index, -1.0);
    }

    Eigen::SparseMatrix<double> augmented_A(constraint_count, total_variable_count);
    augmented_A.setFromTriplets(a_triplets.begin(), a_triplets.end());
    problem.A = std::move(augmented_A);

    OsqpEigen::Solver solver;
    solver.settings()->setWarmStart(true);
    solver.settings()->setVerbosity(false);
    solver.settings()->setMaxIteration(4000);
    solver.settings()->setAbsoluteTolerance(1e-5);
    solver.settings()->setRelativeTolerance(1e-5);

    solver.data()->setNumberOfVariables(problem.P.rows());
    solver.data()->setNumberOfConstraints(problem.A.rows());
    if (!solver.data()->setHessianMatrix(problem.P)) {
        return false;
    }
    if (!solver.data()->setGradient(problem.q)) {
        return false;
    }
    if (!solver.data()->setLinearConstraintsMatrix(problem.A)) {
        return false;
    }
    if (!solver.data()->setLowerBound(problem.l)) {
        return false;
    }
    if (!solver.data()->setUpperBound(problem.u)) {
        return false;
    }
    if (!solver.initSolver()) {
        return false;
    }
    if (solver.solveProblem() != OsqpEigen::ErrorExitFlag::NoError) {
        return false;
    }

    const Eigen::VectorXd primal = solver.getSolution();
    if (primal.size() != total_variable_count) {
        return false;
    }

    const int num_segments = base_variable_count / (kNumCoefficients * kSpatialDimension);
    solution.resize(num_segments * kNumCoefficients, kSpatialDimension);

    for (int seg = 0; seg < num_segments; ++seg) {
        for (int dim = 0; dim < kSpatialDimension; ++dim) {
            for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
                solution(seg * kNumCoefficients + coeff, dim) = primal[GlobalIndex(seg, dim, coeff)];
            }
        }
    }

    return true;
}

}  // namespace uav_planner::optimizer
