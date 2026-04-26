cmake_minimum_required(VERSION 3.18)
project(RealCarADASMonitor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

set(ONNXRUNTIME_ROOT "C:/onnxruntime" CACHE PATH "")
set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
set(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_ROOT}/lib")
find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS "${ONNXRUNTIME_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

include(FetchContent)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_Declare(googletest GIT_REPOSITORY https://github.com/google/googletest.git GIT_TAG v1.14.0)
FetchContent_MakeAvailable(googletest)

file(GLOB_RECURSE REALCAR_SRC CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/*.cpp")
add_executable(RealCarMonitor ${REALCAR_SRC})
target_include_directories(RealCarMonitor PRIVATE "${CMAKE_SOURCE_DIR}/src" "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(RealCarMonitor PRIVATE ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}")

add_executable(DashboardDemo "${CMAKE_SOURCE_DIR}/tools/dashboard_demo.cpp" "${CMAKE_SOURCE_DIR}/src/dashboard.cpp")
target_include_directories(DashboardDemo PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(DashboardDemo PRIVATE ${OpenCV_LIBS})

add_executable(DMSDemo
  "${CMAKE_SOURCE_DIR}/tools/dms_demo.cpp"
  "${CMAKE_SOURCE_DIR}/src/dms_monitor.cpp"
  "${CMAKE_SOURCE_DIR}/src/dms_hud.cpp")
target_include_directories(DMSDemo PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(DMSDemo PRIVATE ${OpenCV_LIBS})

add_executable(OnnxCsvEval
  "${CMAKE_SOURCE_DIR}/tools/onnx_csv_eval.cpp"
  "${CMAKE_SOURCE_DIR}/src/obd_parser.cpp"
  "${CMAKE_SOURCE_DIR}/src/onnx_classifier.cpp")
target_include_directories(OnnxCsvEval PRIVATE "${CMAKE_SOURCE_DIR}/src" "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(OnnxCsvEval PRIVATE "${ONNXRUNTIME_LIBRARY}")

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
endif()

enable_testing()
add_executable(RunTests
  "${CMAKE_SOURCE_DIR}/tests/test_obd_parser.cpp"
  "${CMAKE_SOURCE_DIR}/tests/test_dms_monitor.cpp"
  "${CMAKE_SOURCE_DIR}/src/obd_parser.cpp"
  "${CMAKE_SOURCE_DIR}/src/dms_monitor.cpp")
target_include_directories(RunTests PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(RunTests PRIVATE GTest::gtest_main ${OpenCV_LIBS})

include(GoogleTest)
gtest_discover_tests(RunTests WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" DISCOVERY_MODE PRE_TEST)
