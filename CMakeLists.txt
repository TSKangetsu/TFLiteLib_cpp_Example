cmake_minimum_required(VERSION 3.0.0)
# set(OpenCV_DIR "/opt/intel/openvino_2021/opencv/cmake")
# set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-rpath -Wl,/opt/intel/openvino_2021/inference_engine/lib/armv7l")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -pthread")

project(tftest VERSION 0.1.0)

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories("src/thirdparty/tensorflow/")
add_subdirectory("src/thirdparty/tensorflow/tensorflow/lite")

add_executable(tftest main.cpp)
target_link_libraries(tftest ${OpenCV_LIBS})
target_link_libraries(tftest tensorflow-lite)