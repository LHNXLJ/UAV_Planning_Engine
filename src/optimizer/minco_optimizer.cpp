#include "uav_planner/optimizer/minco_optimizer.h"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/SparseLU>

namespace uav_planner::optimizer {
namespace {

int GlobalCoefficientIndex(int segment, int coefficient) {
    return segment * MincoOptimizer::kNumCoefficients + coefficient;
}

}  // namespace

MincoOptimizer::MincoSolution MincoOptimizer::solve(const std::vector<Point3D>& waypoints,
                                                    const std::vector<double>& segment_times,
                                                    const BoundaryState& start_state,
                                                    const BoundaryState& end_state) const {
    if (waypoints.size() < 2) {
        throw std::invalid_argument("MINCO requires at least two waypoints.");
    }
    if (segment_times.size() != waypoints.size() - 1) {
        throw std::invalid_argument("segment_times size must equal waypoints.size() - 1.");
    }

    Eigen::SparseMatrix<double> A;
    Eigen::MatrixXd b;
    buildLinearSystem(waypoints, segment_times, start_state, end_state, A, b);

    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
    solver.analyzePattern(A);
    solver.factorize(A);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("SparseLU factorization failed in MincoOptimizer.");
    }

    Eigen::MatrixXd coefficients = solver.solve(b);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("SparseLU solve failed in MincoOptimizer.");
    }

    MincoSolution solution;
    solution.coefficients = std::move(coefficients);
    solution.segment_times = segment_times;
    solution.is_valid = true;
    return solution;
}

Trajectory MincoOptimizer::generateTrajectory(const MincoSolution& solution, double sampling_dt) const {
    Trajectory trajectory;
    trajectory.is_valid = solution.is_valid;

    if (!solution.is_valid || solution.segment_times.empty()) {
        return trajectory;
    }
    if (sampling_dt <= 0.0) {
        throw std::invalid_argument("sampling_dt must be positive.");
    }

    const int num_segments = static_cast<int>(solution.segment_times.size());
    trajectory.points.reserve(num_segments * static_cast<int>(std::ceil(1.0 / sampling_dt)) + 1);

    for (int seg = 0; seg < num_segments; ++seg) {
        Eigen::Matrix<double, kNumCoefficients, kSpatialDimension> coeff_block;
        coeff_block = solution.coefficients.block(seg * kNumCoefficients, 0, kNumCoefficients, kSpatialDimension);

        const double duration = solution.segment_times[seg];
        for (double t = 0.0; t < duration; t += sampling_dt) {
            trajectory.points.push_back(evaluatePiece(coeff_block, t));
        }
    }

    Eigen::Matrix<double, kNumCoefficients, kSpatialDimension> last_block;
    last_block = solution.coefficients.block((num_segments - 1) * kNumCoefficients, 0, kNumCoefficients, kSpatialDimension);
    trajectory.points.push_back(evaluatePiece(last_block, solution.segment_times.back()));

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

void MincoOptimizer::buildLinearSystem(const std::vector<Point3D>& waypoints,
                                       const std::vector<double>& segment_times,
                                       const BoundaryState& start_state,
                                       const BoundaryState& end_state,
                                       Eigen::SparseMatrix<double>& A,
                                       Eigen::MatrixXd& b) const {
    const int num_segments = static_cast<int>(segment_times.size());
    const int num_variables = num_segments * kNumCoefficients;
    const int num_equations = num_variables;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(num_equations * kNumCoefficients * 2);
    b = Eigen::MatrixXd::Zero(num_equations, kSpatialDimension);

    int row = 0;

    // 起点边界：位置、速度、加速度。
    for (int derivative = 0; derivative <= 2; ++derivative) {
        const auto basis = derivativeBasis(0.0, derivative);
        for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
            triplets.emplace_back(row, GlobalCoefficientIndex(0, coeff), basis[coeff]);
        }
        if (derivative == 0) {
            b.row(row) = start_state.pos.transpose();
        } else if (derivative == 1) {
            b.row(row) = start_state.vel.transpose();
        } else {
            b.row(row) = start_state.acc.transpose();
        }
        ++row;
    }

    // 终点边界：位置、速度、加速度。
    const int last_segment = num_segments - 1;
    const double last_time = segment_times.back();
    for (int derivative = 0; derivative <= 2; ++derivative) {
        const auto basis = derivativeBasis(last_time, derivative);
        for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
            triplets.emplace_back(row, GlobalCoefficientIndex(last_segment, coeff), basis[coeff]);
        }
        if (derivative == 0) {
            b.row(row) = end_state.pos.transpose();
        } else if (derivative == 1) {
            b.row(row) = end_state.vel.transpose();
        } else {
            b.row(row) = end_state.acc.transpose();
        }
        ++row;
    }

    // 中间航路点：末端穿点、下一段首端穿点、速度/加速度/Jerk/Snap 的 C4 连续。
    for (int seg = 0; seg < num_segments - 1; ++seg) {
        const double duration = segment_times[seg];
        const auto end_position_basis = derivativeBasis(duration, 0);
        const auto start_position_basis = derivativeBasis(0.0, 0);

        for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
            triplets.emplace_back(row, GlobalCoefficientIndex(seg, coeff), end_position_basis[coeff]);
        }
        b.row(row) = waypoints[static_cast<std::size_t>(seg + 1)].transpose();
        ++row;

        for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
            triplets.emplace_back(row, GlobalCoefficientIndex(seg + 1, coeff), start_position_basis[coeff]);
        }
        b.row(row) = waypoints[static_cast<std::size_t>(seg + 1)].transpose();
        ++row;

        for (int derivative = 1; derivative <= 4; ++derivative) {
            const auto left_basis = derivativeBasis(duration, derivative);
            const auto right_basis = derivativeBasis(0.0, derivative);
            for (int coeff = 0; coeff < kNumCoefficients; ++coeff) {
                triplets.emplace_back(row, GlobalCoefficientIndex(seg, coeff), left_basis[coeff]);
                triplets.emplace_back(row, GlobalCoefficientIndex(seg + 1, coeff), -right_basis[coeff]);
            }
            ++row;
        }
    }

    A.resize(num_equations, num_variables);
    A.setFromTriplets(triplets.begin(), triplets.end());
}

Eigen::Matrix<double, MincoOptimizer::kNumCoefficients, 1>
MincoOptimizer::derivativeBasis(double t, int derivative_order) const {
    Eigen::Matrix<double, kNumCoefficients, 1> basis;
    basis.setZero();

    for (int coeff = derivative_order; coeff < kNumCoefficients; ++coeff) {
        double scale = 1.0;
        for (int k = 0; k < derivative_order; ++k) {
            scale *= static_cast<double>(coeff - k);
        }
        basis[coeff] = scale * std::pow(t, coeff - derivative_order);
    }

    return basis;
}

Point3D MincoOptimizer::evaluatePiece(
    const Eigen::Matrix<double, kNumCoefficients, kSpatialDimension>& coefficients,
    double t) const {
    const auto basis = derivativeBasis(t, 0);
    return coefficients.transpose() * basis;
}

}  // namespace uav_planner::optimizer

