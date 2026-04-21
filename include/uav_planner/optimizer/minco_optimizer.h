#pragma once

#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "uav_planner/core/types.h"

namespace uav_planner::optimizer {

class MincoOptimizer {
public:
    static constexpr int kPolynomialOrder = 5;
    static constexpr int kNumCoefficients = kPolynomialOrder + 1;
    static constexpr int kSpatialDimension = 3;

    struct BoundaryState {
        Point3D pos{Point3D::Zero()};
        Point3D vel{Point3D::Zero()};
        Point3D acc{Point3D::Zero()};
    };

    struct MincoSolution {
        Eigen::MatrixXd coefficients;
        std::vector<double> segment_times;
        bool is_valid{false};
    };

    [[nodiscard]] MincoSolution solve(const std::vector<Point3D>& waypoints,
                                      const std::vector<double>& segment_times,
                                      const BoundaryState& start_state,
                                      const BoundaryState& end_state) const;

    [[nodiscard]] Trajectory generateTrajectory(const MincoSolution& solution,
                                                double sampling_dt = 0.05) const;

private:
    void buildLinearSystem(const std::vector<Point3D>& waypoints,
                           const std::vector<double>& segment_times,
                           const BoundaryState& start_state,
                           const BoundaryState& end_state,
                           Eigen::SparseMatrix<double>& A,
                           Eigen::MatrixXd& b) const;

    [[nodiscard]] Eigen::Matrix<double, kNumCoefficients, 1> derivativeBasis(double t,
                                                                              int derivative_order) const;

    [[nodiscard]] Point3D evaluatePiece(const Eigen::Matrix<double, kNumCoefficients, kSpatialDimension>& coefficients,
                                        double t) const;
};

}  // namespace uav_planner::optimizer

