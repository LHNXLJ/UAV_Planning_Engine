#pragma once

#include <vector>

#include <Eigen/Core>

namespace uav_planner {

using Point3D = Eigen::Vector3d;

struct Waypoint {
    Point3D position;
    Point3D view_direction;
};

struct Trajectory {
    std::vector<Point3D> points;
    double total_length{0.0};
    double peak_snap{0.0};
    bool is_valid{true};
};

}  // namespace uav_planner

