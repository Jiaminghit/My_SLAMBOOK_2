cmake_minimum_required( VERSION 3.10 )

project( stereoVision )

find_package( OpenCV REQUIRED )
find_package( Pangolin REQUIRED )

include_directories( ${OpenCV_INCLUDE_DIRS} ${Pangolin_INCLUDE_DIRS})
include_directories( "usr/include/eigen3" )

add_executable( stereoVision stereoVision.cpp )

target_link_libraries( stereoVision ${OpenCV_LIBS} ${Pangolin_LIBRARIES})