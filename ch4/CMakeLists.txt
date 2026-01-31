cmake_minimum_required( VERSION 3.10 )

project( useSophus )

find_package( Sophus REQUIRED )

include_directories( "usr/include/eigen3" )

add_executable( useSophus useSophus.cpp )

target_link_libraries( useSophus Sophus::Sophus )