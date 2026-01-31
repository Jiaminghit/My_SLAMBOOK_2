cmake_minimum_required( VERSION 3.10 )
project( joinMap )

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package( OpenCV REQUIRED )
find_package( Pangolin REQUIRED )
find_package( Sophus REQUIRED )
find_package( Boost REQUIRED)

add_executable( joinMap joinMap.cpp )

target_include_directories(joinMap PRIVATE
    ${OpenCV_INCLUDE_DIRS} 
    ${Pangolin_INCLUDE_DIRS}
    ${Boost_INCLUDE_DIRS}
    "usr/include/eigen3" )

target_link_libraries(joinMap PRIVATE
    ${OpenCV_LIBS} 
    ${Pangolin_LIBRARIES}
    Sophus::Sophus
    ${Boost_LIBRARIES} )