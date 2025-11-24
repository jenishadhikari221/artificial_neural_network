# Konfiguration des Buildsystems CMake
#-------------------------------------------#

# Minimale Version des Buildsystems
cmake_minimum_required(VERSION 3.28)
# Name des Projekts
project(Artifical_Neural_Network)

# Optionen
#-------------------------------------------#

# Setzte verwendeten C++-Standard auf C++20
set(CMAKE_CXX_STANDARD 23 )
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "-std=c++23 -O3")
option(HIGHFIVE_USE_EIGEN "Enable Eigen testing" ${USE_EIGEN})

# Prüfe ob Heapspeicher gefunden wird,
# der nicht freigegeben wurde
add_compile_options(-fsanitize=address)
add_link_options(-fsanitize=address)
find_package(Eigen3)
find_package(HighFive)

# Füge selbsgeschriebene Includes hinzu
include_directories(include)
# Füge externe Includes hinzu
#include_directories(external)

# Baue Programme
#-------------------------------------------#
add_executable(ann main/ann.cpp src/ann.cpp)
target_link_libraries(ann Eigen3::Eigen HighFive::HighFive)