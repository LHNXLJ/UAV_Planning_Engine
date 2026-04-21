#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "uav_planner/core/types.h"

namespace uav_planner::geometry {

class FlattenedKDTree {
public:
    struct Node {
        Point3D point;
        int left{-1};
        int right{-1};
        bool is_deleted{false};
    };

    void build(const std::vector<Point3D>& points);
    void insertPoint(const Point3D& point);
    bool deletePoint(const Point3D& point);
    void rebuildIfTooDirty();

    [[nodiscard]] bool empty() const noexcept { return active_size_ == 0; }
    [[nodiscard]] std::size_t size() const noexcept { return active_size_; }

    [[nodiscard]] double nearestDistance(const Point3D& query_point) const;
    [[nodiscard]] std::vector<Point3D> radiusSearch(const Point3D& query_point, double radius) const;
    [[nodiscard]] std::vector<Point3D> rangeQuery(const Point3D& low, const Point3D& high) const;

private:
    template <typename Iter>
    int buildRecursive(Iter begin, Iter end, int depth) {
        if (begin >= end) {
            return -1;
        }

        const int dim = depth % kDimension;
        Iter mid = begin + (end - begin) / 2;

        std::nth_element(begin, mid, end, [dim](const Point3D& lhs, const Point3D& rhs) {
            return lhs[dim] < rhs[dim];
        });

        nodes_.push_back(Node{*mid});
        const int current_index = static_cast<int>(nodes_.size()) - 1;

        nodes_[current_index].left = buildRecursive(begin, mid, depth + 1);
        nodes_[current_index].right = buildRecursive(mid + 1, end, depth + 1);
        return current_index;
    }

    void nearestDistanceRecursive(int node_index,
                                  const Point3D& query_point,
                                  int depth,
                                  double& best_squared_distance) const;

    void radiusSearchRecursive(int node_index,
                               const Point3D& query_point,
                               double radius_squared,
                               int depth,
                               std::vector<Point3D>& result) const;

    void rangeQueryRecursive(int node_index,
                             const Point3D& low,
                             const Point3D& high,
                             int depth,
                             std::vector<Point3D>& result) const;

    bool deletePointRecursive(int node_index, const Point3D& point, int depth);
    void collectActivePoints(int node_index, std::vector<Point3D>& points) const;

    static constexpr int kDimension = 3;
    static constexpr double kRebuildDirtyRatio = 0.3;
    static constexpr double kPointEqualityTolerance = 1e-9;

    std::vector<Node> nodes_;
    int root_index_{-1};
    std::size_t deleted_count_{0};
    std::size_t active_size_{0};
};

inline void FlattenedKDTree::build(const std::vector<Point3D>& points) {
    nodes_.clear();
    root_index_ = -1;
    deleted_count_ = 0;
    active_size_ = 0;

    if (points.empty()) {
        return;
    }

    std::vector<Point3D> points_copy = points;
    nodes_.reserve(points_copy.size());
    root_index_ = buildRecursive(points_copy.begin(), points_copy.end(), 0);
    active_size_ = points_copy.size();
}

inline void FlattenedKDTree::insertPoint(const Point3D& point) {
    if (root_index_ == -1) {
        nodes_.push_back(Node{point});
        root_index_ = 0;
        active_size_ = 1;
        deleted_count_ = 0;
        return;
    }

    int node_index = root_index_;
    int depth = 0;
    while (true) {
        Node& node = nodes_[node_index];
        const int dim = depth % kDimension;

        if ((node.point - point).squaredNorm() <= kPointEqualityTolerance) {
            if (node.is_deleted) {
                node.is_deleted = false;
                --deleted_count_;
                ++active_size_;
            }
            return;
        }

        const bool go_left = point[dim] <= node.point[dim];
        int& next_child = go_left ? node.left : node.right;
        if (next_child == -1) {
            nodes_.push_back(Node{point});
            next_child = static_cast<int>(nodes_.size()) - 1;
            ++active_size_;
            return;
        }

        node_index = next_child;
        ++depth;
    }
}

inline bool FlattenedKDTree::deletePoint(const Point3D& point) {
    if (root_index_ == -1) {
        return false;
    }

    const bool deleted = deletePointRecursive(root_index_, point, 0);
    if (deleted) {
        rebuildIfTooDirty();
    }
    return deleted;
}

inline void FlattenedKDTree::rebuildIfTooDirty() {
    if (nodes_.empty()) {
        return;
    }

    const double dirty_ratio = static_cast<double>(deleted_count_) / static_cast<double>(nodes_.size());
    if (dirty_ratio <= kRebuildDirtyRatio) {
        return;
    }

    std::vector<Point3D> active_points;
    active_points.reserve(active_size_);
    collectActivePoints(root_index_, active_points);
    build(active_points);
}

inline double FlattenedKDTree::nearestDistance(const Point3D& query_point) const {
    if (empty()) {
        return std::numeric_limits<double>::infinity();
    }

    double best_squared_distance = std::numeric_limits<double>::infinity();
    nearestDistanceRecursive(root_index_, query_point, 0, best_squared_distance);
    return std::sqrt(best_squared_distance);
}

inline std::vector<Point3D> FlattenedKDTree::radiusSearch(const Point3D& query_point, double radius) const {
    std::vector<Point3D> result;
    if (empty() || radius < 0.0) {
        return result;
    }

    radiusSearchRecursive(root_index_, query_point, radius * radius, 0, result);
    return result;
}

inline std::vector<Point3D> FlattenedKDTree::rangeQuery(const Point3D& low, const Point3D& high) const {
    std::vector<Point3D> result;
    if (empty()) {
        return result;
    }

    rangeQueryRecursive(root_index_, low, high, 0, result);
    return result;
}

inline void FlattenedKDTree::nearestDistanceRecursive(int node_index,
                                                      const Point3D& query_point,
                                                      int depth,
                                                      double& best_squared_distance) const {
    if (node_index == -1) {
        return;
    }

    const Node& node = nodes_[node_index];
    if (!node.is_deleted) {
        const double current_squared_distance = (node.point - query_point).squaredNorm();
        if (current_squared_distance < best_squared_distance) {
            best_squared_distance = current_squared_distance;
        }
    }

    const int dim = depth % kDimension;
    const double split_delta = query_point[dim] - node.point[dim];

    const int near_child = split_delta <= 0.0 ? node.left : node.right;
    const int far_child = split_delta <= 0.0 ? node.right : node.left;

    nearestDistanceRecursive(near_child, query_point, depth + 1, best_squared_distance);
    if (split_delta * split_delta < best_squared_distance) {
        nearestDistanceRecursive(far_child, query_point, depth + 1, best_squared_distance);
    }
}

inline void FlattenedKDTree::radiusSearchRecursive(int node_index,
                                                   const Point3D& query_point,
                                                   double radius_squared,
                                                   int depth,
                                                   std::vector<Point3D>& result) const {
    if (node_index == -1) {
        return;
    }

    const Node& node = nodes_[node_index];
    const double current_squared_distance = (node.point - query_point).squaredNorm();
    if (!node.is_deleted && current_squared_distance <= radius_squared) {
        result.push_back(node.point);
    }

    const int dim = depth % kDimension;
    const double split_delta = query_point[dim] - node.point[dim];

    if (split_delta <= 0.0) {
        radiusSearchRecursive(node.left, query_point, radius_squared, depth + 1, result);
        if (split_delta * split_delta <= radius_squared) {
            radiusSearchRecursive(node.right, query_point, radius_squared, depth + 1, result);
        }
        return;
    }

    radiusSearchRecursive(node.right, query_point, radius_squared, depth + 1, result);
    if (split_delta * split_delta <= radius_squared) {
        radiusSearchRecursive(node.left, query_point, radius_squared, depth + 1, result);
    }
}

inline void FlattenedKDTree::rangeQueryRecursive(int node_index,
                                                 const Point3D& low,
                                                 const Point3D& high,
                                                 int depth,
                                                 std::vector<Point3D>& result) const {
    if (node_index == -1) {
        return;
    }

    const Node& node = nodes_[node_index];
    const Point3D& point = node.point;

    if (!node.is_deleted && (point.array() >= low.array()).all() && (point.array() <= high.array()).all()) {
        result.push_back(point);
    }

    const int dim = depth % kDimension;
    if (low[dim] <= point[dim]) {
        rangeQueryRecursive(node.left, low, high, depth + 1, result);
    }
    if (high[dim] >= point[dim]) {
        rangeQueryRecursive(node.right, low, high, depth + 1, result);
    }
}

inline bool FlattenedKDTree::deletePointRecursive(int node_index, const Point3D& point, int depth) {
    if (node_index == -1) {
        return false;
    }

    Node& node = nodes_[node_index];
    if (!node.is_deleted && (node.point - point).squaredNorm() <= kPointEqualityTolerance) {
        node.is_deleted = true;
        ++deleted_count_;
        --active_size_;
        return true;
    }

    const int dim = depth % kDimension;
    const bool go_left = point[dim] <= node.point[dim];
    const int next_child = go_left ? node.left : node.right;
    if (deletePointRecursive(next_child, point, depth + 1)) {
        return true;
    }

    const int alternate_child = go_left ? node.right : node.left;
    return deletePointRecursive(alternate_child, point, depth + 1);
}

inline void FlattenedKDTree::collectActivePoints(int node_index, std::vector<Point3D>& points) const {
    if (node_index == -1) {
        return;
    }

    const Node& node = nodes_[node_index];
    if (!node.is_deleted) {
        points.push_back(node.point);
    }

    collectActivePoints(node.left, points);
    collectActivePoints(node.right, points);
}

}  // namespace uav_planner::geometry
