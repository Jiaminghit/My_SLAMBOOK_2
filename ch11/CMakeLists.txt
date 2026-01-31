cmake_minimum_required( VERSION 3.10 )

project( ch11 )

set( CMAKE_CXX_STANDARD 14 )
set( CMAKE_CXX_STANDARD_REQUIRED ON)

set( DBoW3_INCLUDE_DIRS "/usr/local/include" )
set( DBoW3_LIBS "/usr/local/lib/libDBoW3.so" )

find_package( OpenCV REQUIRED )

include_directories( ${DBoW3_INCLUDE_DIRS} )
include_directories( ${OpenCV_INCLUDE_DIRS} )

add_executable( feature_training feature_training.cpp )
target_link_libraries( feature_training PRIVATE 
                       ${DBoW3_LIBS} ${OpenCV_LIBS})

add_executable( loop_closure loop_closure.cpp )
target_link_libraries( loop_closure PRIVATE 
                       ${DBoW3_LIBS} ${OpenCV_LIBS})                       