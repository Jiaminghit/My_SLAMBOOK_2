cmake_minimum_required( VERSION 3.10 )

project( trajectoryError )

find_package( Sophus REQUIRED )
find_package(Pangolin REQUIRED )

include_directories( "/usr/include/eigen3" )
include_directories( ${Pangolin_INCLUDE_DIRS} )
add_executable( trajectoryError trajectoryError.cpp )

target_link_libraries( trajectoryError Sophus::Sophus )
target_link_libraries( trajectoryError ${Pangolin_LIBRARIES})