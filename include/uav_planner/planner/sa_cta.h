#pragma once

#include <map>
#include <string>
#include <vector>

#include "uav_planner/core/types.h"

namespace uav_planner::planner {

struct TaskCluster {
    Point3D centroid{Point3D::Zero()};
    double path_length_estimate{0.0};
    int num_viewpoints{0};
};

std::map<int, std::string> allocateTasks(const std::vector<Point3D>& uav_starts,
                                         const std::vector<std::string>& part_names,
                                         const std::vector<TaskCluster>& task_clusters);

}  // namespace uav_planner::planner

