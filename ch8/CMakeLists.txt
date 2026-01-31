cmake_minimum_required( VERSION 3.10 )
project ( ch8 )

set( CMAKE_CXX_STANDARD 14 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )

find_package( OpenCV REQUIRED )
find_package( Sophus REQUIRED )

add_executable( optical_flow optical_flow.cpp)
target_include_directories( optical_flow PRIVATE ${OpenCV_INCLUDE_DIRS} "./usr/include/eigen3")
target_link_libraries( optical_flow PRIVATE ${OpenCV_LIBS} )

add_executable( direct_method direct_method.cpp)
target_include_directories( direct_method PRIVATE ${OpenCV_INCLUDE_DIRS} "./usr/include/eigen3")
target_link_libraries( direct_method PRIVATE ${OpenCV_LIBS} Sophus::Sophus)