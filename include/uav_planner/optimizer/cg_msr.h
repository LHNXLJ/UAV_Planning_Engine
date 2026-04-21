#pragma once

#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "uav_planner/core/types.h"
#include "uav_planner/geometry/environment.h"

namespace uav_planner::optimizer {

class CorridorGuidedOptimizer {
public:
    static constexpr int kPolynomialOrder = 7;
    static constexpr int kNumCoefficients = kPolynomialOrder + 1;
    static constexpr int kSpatialDimension = 3;

    Trajectory optimize(const std::vector<Point3D>& path,
                        const geometry::PointCloudEnvironment& env) const;

private:
    struct BoxConstraint {
        Point3D min_corner{Point3D::Zero()};
        Point3D max_corner{Point3D::Zero()};
    };

    struct QPProblem {
        Eigen::SparseMatrix<double> P;
        Eigen::VectorXd q;
        Eigen::SparseMatrix<double> A;
        Eigen::VectorXd l;
        Eigen::VectorXd u;
        int num_polynomial_variables{0};
        int num_slack_variables{0};
    };

    [[nodiscard]] Eigen::Matrix<double, kNumCoefficients, kNumCoefficients>
    computeQ(double segment_time) const;

    [[nodiscard]] std::vector<BoxConstraint>
    generateCorridor(const std::vector<Point3D>& path,
                     const geometry::PointCloudEnvironment& env) const;

    [[nodiscard]] std::vector<double>
    estimateSegmentTimes(const std::vector<Point3D>& path) const;

    void buildSparseConstraintMatrix(const std::vector<Point3D>& path,
                                     const std::vector<double>& segment_times,
                                     const std::vector<BoxConstraint>& corridors,
                                     Eigen::SparseMatrix<double>& A,
                                     Eigen::VectorXd& lower_bound,
                                     Eigen::VectorXd& upper_bound) const;

    [[nodiscard]] Eigen::SparseMatrix<double>
    buildGlobalHessian(const std::vector<double>& segment_times) const;

    [[nodiscard]] Eigen::VectorXd polynomialBasis(double t) const;
    [[nodiscard]] Eigen::VectorXd derivativeBasis(double t, int derivative_order) const;
    [[nodiscard]] Point3D evaluatePiece(const Eigen::Matrix<double, kNumCoefficients, 3>& coefficients,
                                        double t) const;
    [[nodiscard]] Trajectory fallbackTrajectory(const std::vector<Point3D>& path) const;
    [[nodiscard]] bool solveQP(QPProblem& problem, Eigen::MatrixXd& solution) const;
};

}  // namespace uav_planner::optimizer
