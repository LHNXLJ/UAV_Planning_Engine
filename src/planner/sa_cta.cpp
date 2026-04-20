#include "uav_planner/planner/sa_cta.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace uav_planner::planner {
namespace {

double computeAssignmentCost(const Point3D& start, const TaskCluster& cluster) {
    return static_cast<double>(cluster.num_viewpoints) * (cluster.centroid - start).norm() +
           0.5 * cluster.path_length_estimate;
}

}  // namespace

std::map<int, std::string> allocateTasks(const std::vector<Point3D>& uav_starts,
                                         const std::vector<std::string>& part_names,
                                         const std::vector<TaskCluster>& task_clusters) {
    const std::size_t n_uavs = uav_starts.size();
    const std::size_t n_parts = part_names.size();

    if (n_uavs == 0 || n_parts == 0 || n_uavs != n_parts || n_parts != task_clusters.size()) {
        throw std::invalid_argument("allocateTasks expects equal non-zero numbers of UAVs, parts, and clusters.");
    }

    std::vector<int> permutation(n_parts);
    std::iota(permutation.begin(), permutation.end(), 0);

    std::vector<int> best_permutation = permutation;
    double best_cost = std::numeric_limits<double>::infinity();

    do {
        double total_dist = 0.0;
        double max_load = 0.0;

        for (std::size_t i = 0; i < n_uavs; ++i) {
            const TaskCluster& cluster = task_clusters[permutation[i]];
            total_dist += computeAssignmentCost(uav_starts[i], cluster);
            max_load = std::max(max_load, static_cast<double>(cluster.num_viewpoints));
        }

        const double base_cost = total_dist + 0.3 * max_load;
        if (base_cost < best_cost) {
            best_cost = base_cost;
            best_permutation = permutation;
        }
    } while (std::next_permutation(permutation.begin(), permutation.end()));

    std::map<int, std::string> allocation;
    for (std::size_t i = 0; i < n_uavs; ++i) {
        allocation.emplace(static_cast<int>(i), part_names[best_permutation[i]]);
    }

    return allocation;
}

}  // namespace uav_planner::planner

