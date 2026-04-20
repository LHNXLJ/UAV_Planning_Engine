#include <chrono>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "uav_planner/core/io_utils.h"
#include "uav_planner/geometry/environment.h"
#include "uav_planner/optimizer/cg_msr.h"
#include "uav_planner/planner/sa_cta.h"
#include "uav_planner/planner/vns_planner.h"

int main() {
    using Clock = std::chrono::high_resolution_clock;
    using uav_planner::Point3D;
    using uav_planner::Trajectory;
    using uav_planner::ViewpointDataset;
    using uav_planner::Waypoint;
    using uav_planner::geometry::PointCloudEnvironment;
    using uav_planner::optimizer::CorridorGuidedOptimizer;
    using uav_planner::planner::TaskCluster;
    using uav_planner::planner::VNSPlanner;

    try {
        const auto t0 = Clock::now();

        const auto part_clouds = uav_planner::LoadPartPointCloudsFromNpz("data/processed/parts_point_clouds.npz");
        if (part_clouds.empty()) {
            throw std::runtime_error("No part point clouds found in data/processed/parts_point_clouds.npz");
        }

        std::vector<Point3D> global_cloud;
        for (const auto& [part_name, points] : part_clouds) {
            (void)part_name;
            global_cloud.insert(global_cloud.end(), points.begin(), points.end());
        }

        PointCloudEnvironment environment;
        environment.loadPointCloud(global_cloud);

        const std::vector<std::string> part_names{"body", "left_wing", "right_wing", "tail"};
        std::map<std::string, ViewpointDataset> part_viewpoints;
        for (const std::string& part_name : part_names) {
            const ViewpointDataset dataset = uav_planner::LoadViewpointsFromNpz(
                "data/processed/optimized_viewpoints.npz",
                part_name + "_viewpoints",
                part_name + "_directions");
            part_viewpoints.emplace(part_name, dataset);
        }

        const std::vector<Point3D> uav_starts{
            Point3D(-8.0, -6.0, 3.0),
            Point3D(-8.0, 6.0, 3.0),
            Point3D(8.0, -6.0, 3.0),
            Point3D(8.0, 6.0, 3.0),
        };

        std::vector<TaskCluster> clusters;
        clusters.reserve(part_names.size());
        for (const std::string& part_name : part_names) {
            const ViewpointDataset& dataset = part_viewpoints.at(part_name);

            TaskCluster cluster;
            if (!dataset.points.empty()) {
                for (const Point3D& point : dataset.points) {
                    cluster.centroid += point;
                }
                cluster.centroid /= static_cast<double>(dataset.points.size());
                cluster.num_viewpoints = static_cast<int>(dataset.points.size());
                for (const Point3D& point : dataset.points) {
                    cluster.path_length_estimate += (point - cluster.centroid).norm();
                }
            }
            clusters.push_back(cluster);
        }

        const auto allocation = uav_planner::planner::allocateTasks(uav_starts, part_names, clusters);

        VNSPlanner vns_planner;
        CorridorGuidedOptimizer optimizer;

        const auto t1 = Clock::now();

        for (const auto& [uav_id, part_name] : allocation) {
            const ViewpointDataset& dataset = part_viewpoints.at(part_name);
            if (dataset.points.empty()) {
                std::cout << "[skip] UAV " << uav_id << " part=" << part_name << " has no viewpoints\n";
                continue;
            }

            const std::vector<int> order = vns_planner.solveTSP(dataset.points, dataset.directions, part_name);

            std::vector<Point3D> discrete_path;
            discrete_path.reserve(order.size());
            std::vector<Waypoint> viewpoints;
            viewpoints.reserve(order.size());

            for (int index : order) {
                const std::size_t idx = static_cast<std::size_t>(index);
                discrete_path.push_back(dataset.points[idx]);
                viewpoints.push_back(Waypoint{dataset.points[idx], dataset.directions[idx]});
            }

            const Trajectory trajectory = optimizer.optimize(discrete_path, environment);
            const std::string output_path = "data/processed/optimized_paths_uav_" + std::to_string(uav_id) + ".npz";
            uav_planner::SaveTrajectoryAndViewpointsToNpz(output_path, trajectory, viewpoints);

            std::cout << "UAV " << uav_id << " -> " << part_name
                      << ", viewpoints=" << discrete_path.size()
                      << ", optimized samples=" << trajectory.points.size()
                      << ", length=" << trajectory.total_length
                      << ", peak_snap=" << trajectory.peak_snap << '\n';
        }

        const auto t2 = Clock::now();
        const auto io_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        const auto plan_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
        const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t0).count();

        std::cout << "\n=== UAV Planning Pipeline Stats ===\n";
        std::cout << "I/O + Environment setup: " << io_ms << " ms\n";
        std::cout << "Planning + Optimization: " << plan_ms << " ms\n";
        std::cout << "Total pipeline time: " << total_ms << " ms\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Pipeline failed: " << ex.what() << '\n';
        return 1;
    }
}
