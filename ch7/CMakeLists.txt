cmake_minimum_required( VERSION 3.10 )      

project( ORB )

set( CMAKE_CXX_STANDARD 14 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )

find_package( OpenCV REQUIRED )
find_package( g2o REQUIRED )
find_package( Sophus REQUIRED )

add_executable( orb_cv orb_cv.cpp )
target_include_directories( orb_cv PRIVATE ${OpenCV_INCLUDE_DIRS} )
target_link_libraries( orb_cv PRIVATE ${OpenCV_LIBS} )

add_executable( orb_self orb_self.cpp )
target_compile_options(orb_self PRIVATE -mpopcnt)
target_include_directories( orb_self PRIVATE ${OpenCV_INCLUDE_DIRS} )
target_link_libraries( orb_self PRIVATE ${OpenCV_LIBS} )

add_executable( pose_estimation_2d2d pose_estimation_2d2d.cpp )
target_compile_options(pose_estimation_2d2d PRIVATE -mpopcnt)
target_include_directories( pose_estimation_2d2d PRIVATE ${OpenCV_INCLUDE_DIRS} )
target_link_libraries( pose_estimation_2d2d PRIVATE ${OpenCV_LIBS} )

add_executable( triangulation triangulation.cpp )
target_compile_options(triangulation PRIVATE -mpopcnt)
target_include_directories( triangulation PRIVATE ${OpenCV_INCLUDE_DIRS} )
target_link_libraries( triangulation PRIVATE ${OpenCV_LIBS} )

add_executable( pose_estimation_3d2d pose_estimation_3d2d.cpp )
target_compile_options(pose_estimation_3d2d PRIVATE -mpopcnt)
target_include_directories( pose_estimation_3d2d PRIVATE ${OpenCV_INCLUDE_DIRS} "/usr/include/eigen3")
target_link_libraries( pose_estimation_3d2d PRIVATE ${OpenCV_LIBS} Sophus::Sophus g2o::core g2o::stuff g2o::solver_dense)

add_executable( pose_estimation_3d3d pose_estimation_3d3d.cpp )
target_compile_options(pose_estimation_3d3d PRIVATE -mpopcnt)
target_include_directories( pose_estimation_3d3d PRIVATE ${OpenCV_INCLUDE_DIRS} "/usr/include/eigen3")
target_link_libraries( pose_estimation_3d3d PRIVATE ${OpenCV_LIBS} Sophus::Sophus g2o::core g2o::stuff g2o::solver_dense)