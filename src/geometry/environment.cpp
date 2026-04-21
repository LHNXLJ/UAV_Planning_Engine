#include "uav_planner/geometry/environment.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace uav_planner::geometry {

void PointCloudEnvironment::loadPointCloud(const std::vector<Point3D>& points) {
    points_ = points;
    kd_tree_.build(points_);
}

bool PointCloudEnvironment::isPointInsideMesh(const Point3D& query_pt, double threshold) const {
    if (points_.empty() || threshold <= 0.0) {
        return false;
    }

    const double min_distance = kd_tree_.nearestDistance(query_pt);
    if (min_distance >= threshold) {
        return false;
    }

    const std::vector<Point3D> close_points = kd_tree_.radiusSearch(query_pt, threshold);
    if (close_points.empty()) {
        return false;
    }

    const std::vector<Point3D> nearby_points = kd_tree_.radiusSearch(query_pt, threshold * 2.0);
    const double density_ratio = points_.empty()
        ? 0.0
        : static_cast<double>(nearby_points.size()) / static_cast<double>(points_.size());
    if (density_ratio > 0.005) {
        return true;
    }

    if (close_points.size() > 3) {
        std::vector<Point3D> normalized_vectors;
        normalized_vectors.reserve(close_points.size());

        for (const Point3D& point : close_points) {
            const Point3D vector_to_query = query_pt - point;
            const double norm = vector_to_query.norm();
            if (norm > 1e-8) {
                normalized_vectors.push_back(vector_to_query / norm);
            }
        }

        if (normalized_vectors.size() > 3) {
            double angle_sum = 0.0;
            std::size_t angle_count = 0;
            for (std::size_t i = 0; i < normalized_vectors.size(); ++i) {
                for (std::size_t j = i + 1; j < normalized_vectors.size(); ++j) {
                    const double dot_product = std::clamp(normalized_vectors[i].dot(normalized_vectors[j]), -1.0, 1.0);
                    angle_sum += std::acos(dot_product);
                    ++angle_count;
                }
            }

            if (angle_count > 0) {
                const double mean_angle_variation = angle_sum / static_cast<double>(angle_count);
                if (mean_angle_variation > 1.5) {
                    return true;
                }
            }
        }
    }

    const std::vector<Point3D> extended_nearby_points = kd_tree_.radiusSearch(query_pt, threshold * 3.0);
    if (extended_nearby_points.size() <= 8) {
        return false;
    }

    std::vector<Point3D> unit_directions;
    unit_directions.reserve(extended_nearby_points.size());
    for (const Point3D& point : extended_nearby_points) {
        const Point3D direction = point - query_pt;
        const double norm = direction.norm();
        if (norm > 1e-6) {
            unit_directions.push_back(direction / norm);
        }
    }

    if (unit_directions.size() <= 6) {
        return false;
    }

    Point3D mean = Point3D::Zero();
    for (const Point3D& direction : unit_directions) {
        mean += direction;
    }
    mean /= static_cast<double>(unit_directions.size());

    Point3D variance = Point3D::Zero();
    for (const Point3D& direction : unit_directions) {
        variance += (direction - mean).cwiseProduct(direction - mean);
    }
    variance /= static_cast<double>(unit_directions.size());

    return variance.mean() > 0.3;
}

double PointCloudEnvironment::getMinDistance(const Point3D& query_pt) const {
    return kd_tree_.nearestDistance(query_pt);
}

}  // namespace uav_planner::geometry
