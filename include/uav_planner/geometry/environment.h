#pragma once

#include <vector>

#include "uav_planner/core/types.h"
#include "uav_planner/geometry/kdtree.h"

namespace uav_planner::geometry {

class PointCloudEnvironment {
public:
    void loadPointCloud(const std::vector<Point3D>& points);

    [[nodiscard]] bool isPointInsideMesh(const Point3D& query_pt, double threshold) const;
    [[nodiscard]] double getMinDistance(const Point3D& query_pt) const;

private:
    std::vector<Point3D> points_;
    FlattenedKDTree kd_tree_;
};

}  // namespace uav_planner::geometry

