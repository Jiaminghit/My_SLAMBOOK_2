cmake_minimum_required( VERSION 3.10 )
project( dense_mapping )

set( CMAKE_CXX_STANDARD 14 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )

find_package( OpenCV REQUIRED )
find_package( Sophus REQUIRED )
find_package( Boost REQUIRED )
find_package( OpenMP REQUIRED )

include_directories( ${OpenCV_INCLUDE_DIRS} "/usr/include/eigen3" )

add_executable( dense_mapping dense_mapping.cpp )

target_link_libraries( dense_mapping PRIVATE ${OpenCV_LIBS} Sophus::Sophus ${Boost_LIBRARIES} OpenMP::OpenMP_CXX) 