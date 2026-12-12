cmake_minimum_required(VERSION 3.20)
project(mlc VERSION 1.2.0 LANGUAGES C)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_library(mlc src/mlc.c src/dense.c src/gru.c src/adamw.c)
add_library(mlc::mlc ALIAS mlc)
set_target_properties(mlc PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF
    C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON
    VERSION "${PROJECT_VERSION}" SOVERSION "${PROJECT_VERSION_MAJOR}")
target_include_directories(mlc PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
if(BUILD_SHARED_LIBS)
    target_compile_definitions(mlc PRIVATE MLC_EXPORTS PUBLIC MLC_SHARED)
endif()
if(MSVC)
    target_compile_options(mlc PRIVATE /W4 /fp:precise)
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mlc PRIVATE -Wall -Wextra -ffp-contract=off)
endif()
if(NOT WIN32)
    target_link_libraries(mlc PRIVATE m)
endif()

option(MLC_SIMD "Enable SIMD kernels on supported targets" ON)
if(NOT MLC_SIMD)
    target_compile_definitions(mlc PRIVATE MLC_NO_SIMD)
endif()

# Embedded builds can carry just the allocation-free core.
set(mlc_matrix_default OFF)
set(mlc_torch_default OFF)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/matrix/CMakeLists.txt")
    set(mlc_matrix_default ON)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/torch/CMakeLists.txt")
        set(mlc_torch_default ON)
    endif()
endif()
option(MLC_BUILD_MATRIX "Build the standalone matrix kernels" ${mlc_matrix_default})
option(MLC_BUILD_TORCH "Build the PyTorch importer and executor (includes matrix)" ${mlc_torch_default})
set(mlc_llm_default OFF)
if(MLC_BUILD_TORCH AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/llm/CMakeLists.txt")
    set(mlc_llm_default ON)
endif()
option(MLC_BUILD_LLM "Build the Llama decoder (includes torch and matrix)" ${mlc_llm_default})
set(mlc_native_default OFF)
if(MLC_BUILD_TORCH AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/mlc-native/CMakeLists.txt")
    set(mlc_native_default ON)
endif()
option(MLC_BUILD_NATIVE "Build the native training graph (includes torch and matrix)" ${mlc_native_default})
if(MLC_BUILD_MATRIX OR MLC_BUILD_TORCH OR MLC_BUILD_LLM OR MLC_BUILD_NATIVE)
    add_subdirectory(matrix)
endif()
if(MLC_BUILD_TORCH OR MLC_BUILD_LLM OR MLC_BUILD_NATIVE)
    add_subdirectory(torch)
endif()
if(MLC_BUILD_LLM)
    add_subdirectory(llm)
endif()

if(MLC_BUILD_NATIVE)
    add_subdirectory(mlc-native)
    install(TARGETS mlc_native EXPORT mlcTargets
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(FILES mlc-native/mlc_native.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
endif()

option(MLC_BUILD_BENCHMARK "Build the standalone CPU benchmark" OFF)
if(MLC_BUILD_BENCHMARK)
    add_executable(mlc_bench bench/bench.c)
    target_compile_features(mlc_bench PRIVATE c_std_11)
    target_link_libraries(mlc_bench PRIVATE mlc::mlc)
endif()

install(TARGETS mlc EXPORT mlcTargets
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES include/mlc.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/mlc")
set(mlc_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/mlc")
install(EXPORT mlcTargets NAMESPACE mlc:: DESTINATION "${mlc_package_dir}")
configure_package_config_file(cmake/mlcConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/mlcConfig.cmake" INSTALL_DESTINATION "${mlc_package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/mlcConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mlcConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/mlcConfigVersion.cmake" DESTINATION "${mlc_package_dir}")
