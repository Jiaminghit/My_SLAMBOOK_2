cmake_minimum_required( VERSION 3.10 )

project( gaussNewton )

set( CMAKE_CXX_STANDARD 14 )
set( CMAKE_CXX_STANDARD_REQUIRED ON)

find_package( OpenCV REQUIRED )
find_package( Ceres REQUIRED )
find_package( g2o REQUIRED )

add_executable( gaussNewton gaussNewton.cpp )
target_include_directories( gaussNewton PRIVATE ${OpenCV_INCLUDE_DIRS} "/usr/include/eigen3" )
target_link_libraries( gaussNewton PRIVATE ${OpenCV_LIBS})

add_executable( ceresCurveFitting ceresCurveFitting.cpp )
target_include_directories( ceresCurveFitting PRIVATE ${OpenCV_INCLUDE_DIRS} ${CERES_INCLUDE_DIRS} )
target_link_libraries( ceresCurveFitting PRIVATE ${OpenCV_LIBS} ${CERES_LIBRARIES})

add_executable( g2oCurveFitting g2oCurveFitting.cpp )
target_include_directories( g2oCurveFitting PRIVATE ${OpenCV_INCLUDE_DIRS} "/usr/include/eigen3"  )
target_link_libraries( g2oCurveFitting PRIVATE ${OpenCV_LIBS} g2o::core g2o::stuff g2o::solver_dense )