cmake_minimum_required(VERSION 3.18)
project(xianzhikrylov_bench_suite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_XK_RUNNER "Build the XianzhiKrylov benchmark runner" ON)
option(BUILD_GINKGO_RUNNER "Build the Ginkgo benchmark runner" ON)

set(XIANZHIKRYLOV_ROOT "" CACHE PATH "Root directory of an unpacked XianzhiKrylov SDK")
set(GINKGO_ROOT "" CACHE PATH "Root or build directory of Ginkgo")
set(GINKGO_SOURCE_INCLUDE "" CACHE PATH "Optional Ginkgo source include directory (for uninstalled build trees)")

find_package(OpenMP QUIET)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

if(BUILD_XK_RUNNER)
    if(NOT XIANZHIKRYLOV_ROOT)
        if(DEFINED ENV{XK_ROOT} AND NOT "$ENV{XK_ROOT}" STREQUAL "")
            set(XIANZHIKRYLOV_ROOT "$ENV{XK_ROOT}")
        elseif(DEFINED ENV{XIANZHIKRYLOV_ROOT} AND NOT "$ENV{XIANZHIKRYLOV_ROOT}" STREQUAL "")
            set(XIANZHIKRYLOV_ROOT "$ENV{XIANZHIKRYLOV_ROOT}")
        endif()
    endif()
    if(NOT XIANZHIKRYLOV_ROOT)
        message(FATAL_ERROR "BUILD_XK_RUNNER=ON requires -DXIANZHIKRYLOV_ROOT=/path/to/XianzhiKrylov")
    endif()

    find_path(XK_INCLUDE_DIR
        NAMES XianzhiKrylovAPI.h
        PATHS "${XIANZHIKRYLOV_ROOT}/include"
        NO_DEFAULT_PATH
        REQUIRED
    )
    find_library(XK_LIBRARY
        NAMES XianzhiKrylov
        PATHS "${XIANZHIKRYLOV_ROOT}/lib" "${XIANZHIKRYLOV_ROOT}/lib64"
        NO_DEFAULT_PATH
        REQUIRED
    )
    get_filename_component(XK_LIB_DIR "${XK_LIBRARY}" DIRECTORY)

    add_executable(xk_runner src/xk_runner.cpp)
    target_include_directories(xk_runner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_include_directories(xk_runner SYSTEM PRIVATE "${XK_INCLUDE_DIR}")
    target_link_libraries(xk_runner PRIVATE "${XK_LIBRARY}" CUDA::cudart ${CMAKE_DL_LIBS})
    if(OpenMP_CXX_FOUND)
        target_link_libraries(xk_runner PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(xk_runner PRIVATE -O3 -Wall -Wextra)
    set_target_properties(xk_runner PROPERTIES
        BUILD_RPATH "${XK_LIB_DIR};${CUDAToolkit_LIBRARY_DIR}"
        INSTALL_RPATH "${XK_LIB_DIR};${CUDAToolkit_LIBRARY_DIR}"
    )
endif()

if(BUILD_GINKGO_RUNNER)
    add_executable(gko_runner src/gko_runner.cpp)
    target_include_directories(gko_runner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_options(gko_runner PRIVATE -O3 -Wall -Wextra)

    set(_gko_rpaths "${CUDAToolkit_LIBRARY_DIR}")
    set(_gko_used_package FALSE)
    if(NOT GINKGO_SOURCE_INCLUDE)
        if(GINKGO_ROOT)
            find_package(Ginkgo QUIET CONFIG PATHS "${GINKGO_ROOT}" "${GINKGO_ROOT}/lib/cmake/Ginkgo" NO_DEFAULT_PATH)
        else()
            find_package(Ginkgo QUIET CONFIG)
        endif()
        if(TARGET Ginkgo::ginkgo)
            set(_gko_used_package TRUE)
            target_link_libraries(gko_runner PRIVATE Ginkgo::ginkgo CUDA::cudart ${CMAKE_DL_LIBS})
            if(GINKGO_ROOT AND EXISTS "${GINKGO_ROOT}/lib")
                list(APPEND _gko_rpaths "${GINKGO_ROOT}/lib")
            endif()
            if(GINKGO_ROOT AND EXISTS "${GINKGO_ROOT}/lib64")
                list(APPEND _gko_rpaths "${GINKGO_ROOT}/lib64")
            endif()
        endif()
    endif()

    if(NOT _gko_used_package)
        if(NOT GINKGO_ROOT)
            message(FATAL_ERROR "Ginkgo package not found; pass -DGINKGO_ROOT=/path/to/ginkgo")
        endif()
        set(_gko_inc "${GINKGO_ROOT}/include")
        if(GINKGO_SOURCE_INCLUDE)
            list(APPEND _gko_inc "${GINKGO_SOURCE_INCLUDE}")
        endif()
        target_include_directories(gko_runner SYSTEM PRIVATE ${_gko_inc})

        set(_gko_lib_dir "${GINKGO_ROOT}/lib")
        if(NOT EXISTS "${_gko_lib_dir}" AND EXISTS "${GINKGO_ROOT}/lib64")
            set(_gko_lib_dir "${GINKGO_ROOT}/lib64")
        endif()
        list(APPEND _gko_rpaths "${_gko_lib_dir}")

        foreach(_lib IN ITEMS ginkgo ginkgo_cuda ginkgo_reference ginkgo_omp ginkgo_device)
            find_library(_found_${_lib} NAMES ${_lib} PATHS "${_gko_lib_dir}" NO_DEFAULT_PATH REQUIRED)
            target_link_libraries(gko_runner PRIVATE "${_found_${_lib}}")
        endforeach()
        foreach(_opt_lib IN ITEMS ginkgo_hip ginkgo_dpcpp)
            find_library(_found_${_opt_lib} NAMES ${_opt_lib} PATHS "${_gko_lib_dir}" NO_DEFAULT_PATH)
            if(_found_${_opt_lib})
                target_link_libraries(gko_runner PRIVATE "${_found_${_opt_lib}}")
            endif()
        endforeach()
        target_link_libraries(gko_runner PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
    endif()

    if(OpenMP_CXX_FOUND)
        target_link_libraries(gko_runner PRIVATE OpenMP::OpenMP_CXX)
    endif()
    set_target_properties(gko_runner PROPERTIES
        BUILD_RPATH "${_gko_rpaths}"
        INSTALL_RPATH "${_gko_rpaths}"
    )
endif()
