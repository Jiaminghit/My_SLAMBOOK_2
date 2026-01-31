cmake_minimum_required( VERSION 3.10 )

project( PoseGraph )

set( CMAKE_CXX_STANDARD 14 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )

find_package( g2o REQUIRED )
find_package( Sophus REQUIRED )

include_directories( "/usr/include/suitesparse" "/usr/include/eigen3")

add_executable( pose_graph_g2o_SE3 pose_graph_g2o_SE3.cpp)

target_link_libraries( pose_graph_g2o_SE3 PRIVATE g2o::core g2o::stuff g2o::types_slam3d g2o::solver_eigen)

add_executable( pose_graph_g2o_lie_algebra pose_graph_g2o_lie_algebra.cpp)

target_link_libraries( pose_graph_g2o_lie_algebra PRIVATE 
                       Sophus::Sophus
                       g2o::core g2o::stuff g2o::solver_eigen)
