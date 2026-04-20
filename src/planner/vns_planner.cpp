#include "uav_planner/planner/vns_planner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <Eigen/Eigenvalues>

namespace uav_planner::planner {
namespace {

constexpr double kSequencingAlpha = 0.15;
constexpr double kImproveEpsilon = 1e-9;
constexpr double kAcceptEpsilon = 1e-5;

}  // namespace

double VNSPlanner::sequencingCost(const Point3D& p1,
                                  const Point3D& h1,
                                  const Point3D& p2,
                                  const Point3D& h2) const {
    (void)h2;
    const Point3D delta = p2 - p1;
    const double euclidean = delta.norm();
    if (euclidean < 1e-6) {
        return 0.0;
    }

    const Point3D direction_to = delta / euclidean;
    const double alignment = h1.dot(direction_to);
    const double turn_penalty = kSequencingAlpha * euclidean * (1.0 - alignment);
    return euclidean + turn_penalty;
}

double VNSPlanner::pathSequencingLength(const std::vector<Point3D>& points,
                                        const std::vector<Point3D>& directions,
                                        const std::vector<int>& order) const {
    if (order.size() < 2) {
        return 0.0;
    }

    double total = 0.0;
    for (std::size_t i = 1; i < order.size(); ++i) {
        const int prev = order[i - 1];
        const int curr = order[i];
        total += sequencingCost(points[prev], directions[prev], points[curr], directions[curr]);
    }
    return total;
}

std::vector<int> VNSPlanner::geometricInitialOrder(const std::vector<Point3D>& points,
                                                   const std::string& part_name) const {
    std::vector<int> order(points.size());
    std::iota(order.begin(), order.end(), 0);
    if (points.empty()) {
        return order;
    }

    if (part_name == "body") {
        Point3D center = Point3D::Zero();
        for (const Point3D& point : points) {
            center += point;
        }
        center /= static_cast<double>(points.size());

        Eigen::MatrixXd centered(points.size(), 3);
        for (std::size_t i = 0; i < points.size(); ++i) {
            centered.row(static_cast<Eigen::Index>(i)) = (points[i] - center).transpose();
        }

        const Eigen::Matrix3d covariance = centered.transpose() * centered;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
        const Eigen::Vector3d principal_axis = solver.eigenvectors().col(2);

        std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
            return (points[lhs] - center).dot(principal_axis) > (points[rhs] - center).dot(principal_axis);
        });
        return order;
    }

    if (part_name == "left_wing" || part_name == "right_wing") {
        Point3D center = Point3D::Zero();
        for (const Point3D& point : points) {
            center += point;
        }
        center /= static_cast<double>(points.size());

        int root_index = 0;
        double best_abs_y = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < points.size(); ++i) {
            const double abs_y = std::abs((points[i] - center).y());
            if (abs_y < best_abs_y) {
                best_abs_y = abs_y;
                root_index = static_cast<int>(i);
            }
        }

        const Point3D root = points[root_index] - center;
        std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
            const Point3D centered_lhs = points[lhs] - center;
            const Point3D centered_rhs = points[rhs] - center;
            const double lhs_root_dist = (centered_lhs - root).norm();
            const double rhs_root_dist = (centered_rhs - root).norm();
            if (std::abs(centered_lhs.z() - centered_rhs.z()) > 1e-9) {
                return centered_lhs.z() < centered_rhs.z();
            }
            return lhs_root_dist < rhs_root_dist;
        });

        if (part_name == "right_wing") {
            std::reverse(order.begin(), order.end());
        }
        return order;
    }

    if (part_name == "tail") {
        std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
            if (std::abs(points[lhs].z() - points[rhs].z()) > 1e-9) {
                return points[lhs].z() < points[rhs].z();
            }
            return points[lhs].x() < points[rhs].x();
        });
    }

    return order;
}

std::vector<int> VNSPlanner::buildGreedyOrder(const std::vector<Point3D>& points,
                                              const std::vector<Point3D>& directions,
                                              const std::string& part_name) const {
    std::vector<int> order = geometricInitialOrder(points, part_name);
    if (order.size() <= 2) {
        return order;
    }

    std::vector<int> greedy_order;
    greedy_order.reserve(order.size());
    std::vector<bool> used(order.size(), false);

    greedy_order.push_back(order.front());
    used[static_cast<std::size_t>(order.front())] = true;

    while (greedy_order.size() < order.size()) {
        const int last_index = greedy_order.back();
        int best_next = -1;
        double best_cost = std::numeric_limits<double>::infinity();

        for (int candidate : order) {
            if (used[static_cast<std::size_t>(candidate)]) {
                continue;
            }

            const double candidate_cost = sequencingCost(points[last_index],
                                                         directions[last_index],
                                                         points[candidate],
                                                         directions[candidate]);
            if (candidate_cost < best_cost) {
                best_cost = candidate_cost;
                best_next = candidate;
            }
        }

        greedy_order.push_back(best_next);
        used[static_cast<std::size_t>(best_next)] = true;
    }

    return greedy_order;
}

void VNSPlanner::twoOptPolish(const std::vector<Point3D>& points,
                              const std::vector<Point3D>& directions,
                              std::vector<int>& order) const {
    if (order.size() < 6) {
        return;
    }

    double best_cost = pathSequencingLength(points, directions, order);
    const int n = static_cast<int>(order.size());

    for (int round = 0; round < 50; ++round) {
        bool improved = false;
        for (int i = 0; i < n - 5; ++i) {
            for (int j = i + 5; j < n; ++j) {
                auto first = order.begin() + i + 1;
                auto last = order.begin() + j + 1;
                std::reverse(first, last);
                const double candidate_cost = pathSequencingLength(points, directions, order);
                if (candidate_cost + kImproveEpsilon < best_cost) {
                    best_cost = candidate_cost;
                    improved = true;
                    break;
                }
                std::reverse(first, last);
            }
            if (improved) {
                break;
            }
        }

        if (!improved) {
            break;
        }
    }
}

bool VNSPlanner::applyNeighborhood(int neighborhood_id,
                                   const std::vector<Point3D>& points,
                                   const std::vector<Point3D>& directions,
                                   std::vector<int>& current_order,
                                   double& current_cost) const {
    const int n = static_cast<int>(current_order.size());
    if (n < 2) {
        return false;
    }

    if (neighborhood_id == 0) {
        for (int start = 0; start < n - 10; start += 5) {
            for (int size : {6, 8, 10}) {
                if (start + size > n) {
                    continue;
                }
                for (int shift : {-4, -2, 2, 4}) {
                    const int destination = start + shift;
                    if (destination < 0 || destination + size > n) {
                        continue;
                    }

                    if (shift > 0) {
                        std::rotate(current_order.begin() + start,
                                    current_order.begin() + start + size,
                                    current_order.begin() + start + size + shift);
                    } else {
                        std::rotate(current_order.begin() + destination,
                                    current_order.begin() + start,
                                    current_order.begin() + start + size);
                    }

                    const double candidate_cost = pathSequencingLength(points, directions, current_order);
                    if (candidate_cost + kAcceptEpsilon < current_cost) {
                        current_cost = candidate_cost;
                        return true;
                    }

                    if (shift > 0) {
                        std::rotate(current_order.begin() + start,
                                    current_order.begin() + start + shift,
                                    current_order.begin() + start + size + shift);
                    } else {
                        std::rotate(current_order.begin() + destination,
                                    current_order.begin() + destination + size,
                                    current_order.begin() + start + size);
                    }
                }
            }
        }
        return false;
    }

    if (neighborhood_id == 1) {
        for (int size : {5, 7, 9}) {
            for (int start = 0; start + size <= n; start += 4) {
                for (int shift : {-8, -4, 4, 8}) {
                    const int destination = start + shift;
                    if (destination < 0 || destination + size > n) {
                        continue;
                    }

                    if (shift > 0) {
                        std::rotate(current_order.begin() + start,
                                    current_order.begin() + start + size,
                                    current_order.begin() + start + size + shift);
                    } else {
                        std::rotate(current_order.begin() + destination,
                                    current_order.begin() + start,
                                    current_order.begin() + start + size);
                    }

                    const double candidate_cost = pathSequencingLength(points, directions, current_order);
                    if (candidate_cost + kAcceptEpsilon < current_cost) {
                        current_cost = candidate_cost;
                        return true;
                    }

                    if (shift > 0) {
                        std::rotate(current_order.begin() + start,
                                    current_order.begin() + start + shift,
                                    current_order.begin() + start + size + shift);
                    } else {
                        std::rotate(current_order.begin() + destination,
                                    current_order.begin() + destination + size,
                                    current_order.begin() + start + size);
                    }
                }
            }
        }
        return false;
    }

    if (neighborhood_id == 2) {
        for (int i = 0; i < n - 5; ++i) {
            for (int j = i + 5; j < n; ++j) {
                auto first = current_order.begin() + i + 1;
                auto last = current_order.begin() + j + 1;
                std::reverse(first, last);
                const double candidate_cost = pathSequencingLength(points, directions, current_order);
                if (candidate_cost + kAcceptEpsilon < current_cost) {
                    current_cost = candidate_cost;
                    return true;
                }
                std::reverse(first, last);
            }
        }
    }

    return false;
}

std::vector<int> VNSPlanner::solveTSP(const std::vector<Point3D>& points,
                                      const std::vector<Point3D>& directions,
                                      const std::string& part_name) const {
    if (points.size() != directions.size()) {
        throw std::invalid_argument("solveTSP expects points and directions to have identical sizes.");
    }

    std::vector<int> best_order = buildGreedyOrder(points, directions, part_name);
    twoOptPolish(points, directions, best_order);
    double best_cost = pathSequencingLength(points, directions, best_order);

    int stagnant = 0;
    for (int iter = 0; iter < 1000; ++iter) {
        const int neighborhood_id = (iter / 70) % 3;
        const bool improved = applyNeighborhood(neighborhood_id, points, directions, best_order, best_cost);
        stagnant = improved ? 0 : stagnant + 1;
        if (stagnant > 100) {
            break;
        }
    }

    return best_order;
}

}  // namespace uav_planner::planner

