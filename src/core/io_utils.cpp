#include "uav_planner/core/io_utils.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cnpy.h>

namespace uav_planner {
namespace {

std::vector<Point3D> LoadVector3Array(const cnpy::npz_t& archive, const std::string& array_name) {
    const auto it = archive.find(array_name);
    if (it == archive.end()) {
        throw std::runtime_error("Array not found in npz: " + array_name);
    }

    const cnpy::NpyArray& array = it->second;
    if (array.shape.size() != 2 || array.shape[1] != 3) {
        throw std::runtime_error("Expected Nx3 array for: " + array_name);
    }

    const std::size_t num_points = array.shape[0];
    std::vector<Point3D> result;
    result.reserve(num_points);

    if (array.word_size == sizeof(double)) {
        const double* data = array.data<double>();
        for (std::size_t i = 0; i < num_points; ++i) {
            result.emplace_back(data[i * 3], data[i * 3 + 1], data[i * 3 + 2]);
        }
        return result;
    }

    if (array.word_size == sizeof(float)) {
        const float* data = array.data<float>();
        for (std::size_t i = 0; i < num_points; ++i) {
            result.emplace_back(static_cast<double>(data[i * 3]),
                                static_cast<double>(data[i * 3 + 1]),
                                static_cast<double>(data[i * 3 + 2]));
        }
        return result;
    }

    throw std::runtime_error("Unsupported dtype width for array: " + array_name);
}

std::vector<double> FlattenPoints(const std::vector<Point3D>& points) {
    std::vector<double> flat;
    flat.reserve(points.size() * 3);
    for (const Point3D& point : points) {
        flat.push_back(point.x());
        flat.push_back(point.y());
        flat.push_back(point.z());
    }
    return flat;
}

}  // namespace

std::vector<Point3D> LoadPointCloudFromNpz(const std::string& npz_path,
                                           const std::string& array_name) {
    const cnpy::npz_t archive = cnpy::npz_load(npz_path);
    return LoadVector3Array(archive, array_name);
}

ViewpointDataset LoadViewpointsFromNpz(const std::string& npz_path,
                                       const std::string& points_array_name,
                                       const std::string& directions_array_name) {
    const cnpy::npz_t archive = cnpy::npz_load(npz_path);

    ViewpointDataset dataset;
    dataset.points = LoadVector3Array(archive, points_array_name);
    dataset.directions = LoadVector3Array(archive, directions_array_name);

    if (dataset.points.size() != dataset.directions.size()) {
        throw std::runtime_error("Viewpoint points and directions size mismatch.");
    }

    return dataset;
}

std::map<std::string, std::vector<Point3D>> LoadPartPointCloudsFromNpz(const std::string& npz_path) {
    const cnpy::npz_t archive = cnpy::npz_load(npz_path);
    std::map<std::string, std::vector<Point3D>> result;

    for (const auto& [name, array] : archive) {
        (void)array;
        const std::string suffix = "_points";
        if (name.size() > suffix.size() && name.substr(name.size() - suffix.size()) == suffix) {
            const std::string part_name = name.substr(0, name.size() - suffix.size());
            result.emplace(part_name, LoadVector3Array(archive, name));
        }
    }

    return result;
}

void SaveTrajectoryAndViewpointsToNpz(const std::string& npz_path,
                                      const Trajectory& trajectory,
                                      const std::vector<Waypoint>& viewpoints) {
    const std::vector<double> trajectory_points = FlattenPoints(trajectory.points);

    std::vector<Point3D> viewpoint_positions;
    viewpoint_positions.reserve(viewpoints.size());
    std::vector<Point3D> viewpoint_directions;
    viewpoint_directions.reserve(viewpoints.size());
    for (const Waypoint& waypoint : viewpoints) {
        viewpoint_positions.push_back(waypoint.position);
        viewpoint_directions.push_back(waypoint.view_direction);
    }

    const std::vector<double> flat_positions = FlattenPoints(viewpoint_positions);
    const std::vector<double> flat_directions = FlattenPoints(viewpoint_directions);

    const std::vector<std::size_t> traj_shape{trajectory.points.size(), static_cast<std::size_t>(3)};
    const std::vector<std::size_t> vp_shape{viewpoints.size(), static_cast<std::size_t>(3)};
    const std::vector<std::size_t> scalar_shape{static_cast<std::size_t>(1)};

    cnpy::npz_save(npz_path, "trajectory_points", trajectory_points.data(), traj_shape, "w");
    cnpy::npz_save(npz_path, "viewpoint_positions", flat_positions.data(), vp_shape, "a");
    cnpy::npz_save(npz_path, "viewpoint_directions", flat_directions.data(), vp_shape, "a");
    cnpy::npz_save(npz_path, "trajectory_total_length", &trajectory.total_length, scalar_shape, "a");
    cnpy::npz_save(npz_path, "trajectory_peak_snap", &trajectory.peak_snap, scalar_shape, "a");
}

}  // namespace uav_planner
