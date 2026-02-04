cmake_minimum_required( VERSION 3.10 )

project( DENSE_RGBD )

set( CMAKE_CXX_STANDARD 14 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )

find_package( OpenCV REQUIRED )
find_package( PCL REQUIRED )
find_package( Eigen3 REQUIRED )
find_package( Octomap REQUIRED )

link_directories( ${PCL_LIBRARY_DIRS} )
add_definitions( ${PCL_DEFINITIONS} )

include_directories( ${EIGEN3_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS} ${OCTOMAP_INCLUDE_DIRS})
add_executable( pointcloud_mapping pointcloud_mapping.cpp )
target_link_libraries( pointcloud_mapping PRIVATE ${OpenCV_LIBS} ${PCL_LIBRARIES})

add_executable( surfel_mapping surfel_mapping.cpp )
target_link_libraries( surfel_mapping PRIVATE ${OpenCV_LIBS} ${PCL_LIBRARIES})

add_executable( octomap_mapping octomap_mapping.cpp )
target_link_libraries( octomap_mapping PRIVATE ${OpenCV_LIBS} ${PCL_LIBRARIES} ${OCTOMAP_LIBRARIES})
