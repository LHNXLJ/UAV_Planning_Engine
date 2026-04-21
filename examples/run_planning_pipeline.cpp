#include <chrono>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "uav_planner/core/io_utils.h"
#include "uav_planner/geometry/environment.h"
#include "uav_planner/optimizer/cg_msr.h"
#include "uav_planner/optimizer/minco_optimizer.h"
#include "uav_planner/planner/sa_cta.h"
#include "uav_planner/planner/vns_planner.h"

namespace {

uav_planner::Trajectory BuildEmergencyBrakeTrajectory(const uav_planner::Trajectory& last_safe_trajectory) {
    using uav_planner::Point3D;
    using uav_planner::Trajectory;

    Trajectory brake_trajectory;
    brake_trajectory.is_valid = false;

    if (last_safe_trajectory.points.empty()) {
        return brake_trajectory;
    }

    brake_trajectory.points.reserve(last_safe_trajectory.points.size() + 1);
    brake_trajectory.points.push_back(last_safe_trajectory.points.back());

    if (last_safe_trajectory.points.size() == 1) {
        return brake_trajectory;
    }

    const Point3D current = last_safe_trajectory.points.back();
    const Point3D previous = last_safe_trajectory.points[last_safe_trajectory.points.size() - 2];
    Point3D velocity = current - previous;

    constexpr double kEmergencyBrakeDt = 0.2;
    constexpr double kMaxReverseAcceleration = 2.5;
    constexpr int kBrakeSteps = 10;

    Point3D position = current;
    for (int step = 0; step < kBrakeSteps; ++step) {
        if (velocity.norm() < 1e-6) {
            brake_trajectory.points.push_back(position);
            continue;
        }

        const Point3D acceleration = -kMaxReverseAcceleration * velocity.normalized();
        position += velocity * kEmergencyBrakeDt + 0.5 * acceleration * kEmergencyBrakeDt * kEmergencyBrakeDt;
        velocity += acceleration * kEmergencyBrakeDt;
        if (velocity.dot(current - previous) < 0.0) {
            velocity.setZero();
        }
        brake_trajectory.points.push_back(position);
    }

    for (std::size_t i = 1; i < brake_trajectory.points.size(); ++i) {
        brake_trajectory.total_length += (brake_trajectory.points[i] - brake_trajectory.points[i - 1]).norm();
    }
    brake_trajectory.peak_snap = 0.0;
    return brake_trajectory;
}

}  // namespace

int main() {
    using Clock = std::chrono::high_resolution_clock;
    using uav_planner::Point3D;
    using uav_planner::Trajectory;
    using uav_planner::ViewpointDataset;
    using uav_planner::Waypoint;
    using uav_planner::geometry::PointCloudEnvironment;
    using uav_planner::optimizer::CorridorGuidedOptimizer;
    using uav_planner::optimizer::MincoOptimizer;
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
        CorridorGuidedOptimizer corridor_optimizer;
        MincoOptimizer minco_optimizer;
        std::map<int, Trajectory> last_safe_trajectories;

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

            std::vector<double> segment_times;
            segment_times.reserve(discrete_path.size() > 1 ? discrete_path.size() - 1 : 0);
            for (std::size_t i = 0; i + 1 < discrete_path.size(); ++i) {
                const double distance = (discrete_path[i + 1] - discrete_path[i]).norm();
                segment_times.push_back(std::max(0.2, distance / 1.5));
            }

            MincoOptimizer::BoundaryState start_state;
            start_state.pos = discrete_path.front();
            MincoOptimizer::BoundaryState end_state;
            end_state.pos = discrete_path.back();

            Trajectory minco_trajectory;
            try {
                const auto minco_solution = minco_optimizer.solve(discrete_path, segment_times, start_state, end_state);
                minco_trajectory = minco_optimizer.generateTrajectory(minco_solution, 0.05);
            } catch (const std::exception& ex) {
                std::cout << "[WARN] MINCO failed: " << ex.what() << "\n";
                minco_trajectory.is_valid = false;
            }

            Trajectory corridor_trajectory = corridor_optimizer.optimize(discrete_path, environment);
            Trajectory final_trajectory = minco_trajectory.is_valid ? minco_trajectory : corridor_trajectory;

            if (!final_trajectory.is_valid) {
                std::cout << "[WARN] QP Infeasible! Executing Fallback: Emergency Brake!\n";
                const auto last_it = last_safe_trajectories.find(uav_id);
                if (last_it != last_safe_trajectories.end()) {
                    final_trajectory = BuildEmergencyBrakeTrajectory(last_it->second);
                } else {
                    final_trajectory = BuildEmergencyBrakeTrajectory(Trajectory{discrete_path, 0.0, 0.0, false});
                }
            } else {
                last_safe_trajectories[uav_id] = final_trajectory;
            }

            const std::string output_path = "data/processed/optimized_paths_uav_" + std::to_string(uav_id) + ".npz";
            uav_planner::SaveTrajectoryAndViewpointsToNpz(output_path, final_trajectory, viewpoints);

            std::cout << "UAV " << uav_id << " -> " << part_name
                      << ", viewpoints=" << discrete_path.size()
                      << ", minco_valid=" << (minco_trajectory.is_valid ? "true" : "false")
                      << ", optimized samples=" << final_trajectory.points.size()
                      << ", length=" << final_trajectory.total_length
                      << ", peak_snap=" << final_trajectory.peak_snap << '\n';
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
