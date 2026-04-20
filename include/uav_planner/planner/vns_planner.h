#pragma once

#include <string>
#include <vector>

#include "uav_planner/core/types.h"

namespace uav_planner::planner {

class VNSPlanner {
public:
    std::vector<int> solveTSP(const std::vector<Point3D>& points,
                              const std::vector<Point3D>& directions,
                              const std::string& part_name) const;

private:
    [[nodiscard]] std::vector<int> geometricInitialOrder(const std::vector<Point3D>& points,
                                                         const std::string& part_name) const;
    [[nodiscard]] std::vector<int> buildGreedyOrder(const std::vector<Point3D>& points,
                                                    const std::vector<Point3D>& directions,
                                                    const std::string& part_name) const;
    void twoOptPolish(const std::vector<Point3D>& points,
                      const std::vector<Point3D>& directions,
                      std::vector<int>& order) const;
    bool applyNeighborhood(int neighborhood_id,
                           const std::vector<Point3D>& points,
                           const std::vector<Point3D>& directions,
                           std::vector<int>& current_order,
                           double& current_cost) const;
    [[nodiscard]] double sequencingCost(const Point3D& p1,
                                        const Point3D& h1,
                                        const Point3D& p2,
                                        const Point3D& h2) const;
    [[nodiscard]] double pathSequencingLength(const std::vector<Point3D>& points,
                                              const std::vector<Point3D>& directions,
                                              const std::vector<int>& order) const;
};

}  // namespace uav_planner::planner

