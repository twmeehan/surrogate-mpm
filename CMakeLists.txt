cmake_minimum_required(VERSION 3.24)
project(mpm_snow LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(mpm
  src/main.cu
  src/state.cu
  src/p2g.cu
  src/grid_update.cu
  src/collisions.cu
  src/g2p.cu
  src/plasticity.cu
  src/solver.cu
  src/io.cu
  src/dataset.cu
)
find_package(ZLIB REQUIRED)
target_link_libraries(mpm PRIVATE ZLIB::ZLIB)

# Offline renderer: frames/*.bin -> render/*.png
add_executable(render src/render.cu)
target_link_libraries(render PRIVATE ZLIB::ZLIB)
