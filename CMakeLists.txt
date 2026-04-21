cmake_minimum_required(VERSION 3.16)

project(UAV_Planning_Engine
    VERSION 0.1.0
    DESCRIPTION "High-performance UAV planning engine"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(UAV_PLANNER_BUILD_TESTS "Build unit tests" ON)
option(UAV_PLANNER_BUILD_EXAMPLES "Build examples" ON)

find_package(Eigen3 REQUIRED)
find_package(OsqpEigen REQUIRED)
find_package(ZLIB REQUIRED)

find_path(CNPY_INCLUDE_DIR NAMES cnpy.h)
find_library(CNPY_LIBRARY NAMES cnpy)
if(NOT CNPY_INCLUDE_DIR OR NOT CNPY_LIBRARY)
    message(FATAL_ERROR "cnpy not found!")
endif()

add_library(uav_planner_core
    src/core/io_utils.cpp
    src/geometry/environment.cpp
    src/planner/sa_cta.cpp
    src/planner/vns_planner.cpp
    src/optimizer/cg_msr.cpp
    src/optimizer/minco_optimizer.cpp
)

add_library(uav_planner::core ALIAS uav_planner_core)

target_include_directories(uav_planner_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        ${CNPY_INCLUDE_DIR}
)

target_link_libraries(uav_planner_core
    PUBLIC
        Eigen3::Eigen
        ${CNPY_LIBRARY}
        OsqpEigen::OsqpEigen
        ZLIB::ZLIB
)

target_compile_features(uav_planner_core PUBLIC cxx_std_17)

target_compile_options(uav_planner_core
    PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /WX /permissive->
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic -Werror>
)

if(UAV_PLANNER_BUILD_EXAMPLES)
    add_executable(run_planning_pipeline
        examples/run_planning_pipeline.cpp
    )
    target_link_libraries(run_planning_pipeline
        PRIVATE
            uav_planner::core
    )
endif()

if(UAV_PLANNER_BUILD_TESTS)
    enable_testing()
endif()

