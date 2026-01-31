cmake_minimum_required( VERSION 3.10 )

project( BA )

set( CMAKE_CXX_STANDARD 14 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )

find_package( Ceres REQUIRED )
find_package( Sophus REQUIRED )
find_package( g2o REQUIRED )
find_package( Eigen3 REQUIRED )

include_directories( ${EIGEN3_INCLUDE_DIR} "/usr/include/eigen3" "/usr/include/suitesparse")

add_executable( bundle_adjustment_ceres bundle_adjustment_ceres.cpp common.cpp )
target_link_libraries( bundle_adjustment_ceres PRIVATE Sophus::Sophus ${CERES_LIBRARIES} )

add_executable( bundle_adjustment_g2o bundle_adjustment_g2o.cpp common.cpp )
target_link_libraries( bundle_adjustment_g2o 
                       PRIVATE 
                       Sophus::Sophus 
                       g2o::core g2o::stuff g2o::solver_dense g2o::solver_csparse g2o::csparse_extension )