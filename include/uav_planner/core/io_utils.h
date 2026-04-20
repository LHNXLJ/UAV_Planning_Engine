#pragma once

#include <map>
#include <string>
#include <vector>

#include "uav_planner/core/types.h"

namespace uav_planner {

struct ViewpointDataset {
    std::vector<Point3D> points;
    std::vector<Point3D> directions;
};

std::vector<Point3D> LoadPointCloudFromNpz(const std::string& npz_path,
                                           const std::string& array_name);

ViewpointDataset LoadViewpointsFromNpz(const std::string& npz_path,
                                       const std::string& points_array_name,
                                       const std::string& directions_array_name);

std::map<std::string, std::vector<Point3D>> LoadPartPointCloudsFromNpz(const std::string& npz_path);

void SaveTrajectoryAndViewpointsToNpz(const std::string& npz_path,
                                      const Trajectory& trajectory,
                                      const std::vector<Waypoint>& viewpoints);

}  // namespace uav_planner

