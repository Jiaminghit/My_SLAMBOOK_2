cmake_minimum_required( VERSION 3.10 )

project( UseGeometry )

include_directories( "/usr/include/eigen3" )

add_executable( useGeometry useGeometry.cpp )