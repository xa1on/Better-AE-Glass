cmake_minimum_required(VERSION 3.24)

project(BetterAEGlass VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BETTER_GLASS_BUILD_PLUGIN
    "Build the native After Effects plug-in (requires the Adobe SDK)"
    ON)
option(BETTER_GLASS_ENABLE_CUDA
    "Build the feature-equivalent CUDA renderer on Windows"
    OFF)

include(CTest)
if(BUILD_TESTING)
    add_executable(BetterAEGlassCoreTests tests/BetterAEGlassCoreTests.cpp)
    target_include_directories(BetterAEGlassCoreTests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    if(MSVC)
        target_compile_options(BetterAEGlassCoreTests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/openmp>)
    endif()
    add_test(NAME BetterAEGlassCoreTests COMMAND BetterAEGlassCoreTests)
endif()

if(NOT BETTER_GLASS_BUILD_PLUGIN)
    return()
endif()

file(GLOB AE_SDK_CANDIDATES
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/*AfterEffectsSDK")
list(LENGTH AE_SDK_CANDIDATES AE_SDK_COUNT)
if(AE_SDK_COUNT EQUAL 0)
    message(FATAL_ERROR "After Effects SDK not found under third_party/*AfterEffectsSDK")
endif()
list(GET AE_SDK_CANDIDATES 0 AE_SDK_ROOT)
set(AE_EXAMPLES "${AE_SDK_ROOT}/Examples")

if(NOT EXISTS "${AE_EXAMPLES}/Headers/AE_Effect.h")
    message(FATAL_ERROR "AE_Effect.h not found in ${AE_EXAMPLES}/Headers")
endif()

if(BETTER_GLASS_ENABLE_CUDA AND NOT WIN32)
    message(FATAL_ERROR "The CUDA renderer is currently supported on Windows only.")
endif()

if(BETTER_GLASS_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit 13.3 REQUIRED)
    if(BUILD_TESTING)
        add_executable(BetterAEGlassCudaTests
            tests/BetterAEGlassCudaTests.cpp
            src/gpu/BetterAEGlassCuda.cu
            src/gpu/BetterAEGlassGpuShared.h)
        target_include_directories(BetterAEGlassCudaTests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(BetterAEGlassCudaTests PRIVATE
            CUDA::cudart_static)
        set_target_properties(BetterAEGlassCudaTests PROPERTIES
            CXX_STANDARD 17
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES "86")
        target_compile_options(BetterAEGlassCudaTests PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
        add_test(NAME BetterAEGlassCudaTests COMMAND BetterAEGlassCudaTests)
    endif()
endif()

set(GLASS_SOURCES
    src/BetterAEGlass.cpp
    src/BetterAEGlass.h
    src/BetterAEGlassCore.h
    "${AE_EXAMPLES}/Util/AEGP_SuiteHandler.cpp"
    "${AE_EXAMPLES}/Util/MissingSuiteError.cpp"
    "${AE_EXAMPLES}/Util/Smart_Utils.cpp")

if(BETTER_GLASS_ENABLE_CUDA)
    list(APPEND GLASS_SOURCES
        src/gpu/BetterAEGlassGpu.cpp
        src/gpu/BetterAEGlassGpu.h
        src/gpu/BetterAEGlassGpuShared.h
        src/gpu/BetterAEGlassCuda.cu)
    set(PIPL_ENABLE_GPU 1)
else()
    set(PIPL_ENABLE_GPU 0)
endif()

if(WIN32)
    set(PIPL_RC "${CMAKE_CURRENT_BINARY_DIR}/generated/BetterAEGlassPiPL.rc")
    add_custom_command(
        OUTPUT "${PIPL_RC}"
        COMMAND
            powershell -NoProfile -ExecutionPolicy Bypass
            -File "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompilePiPL.ps1"
            -SdkRoot "${AE_SDK_ROOT}"
            -InputFile "${CMAKE_CURRENT_SOURCE_DIR}/src/BetterAEGlassPiPL.r"
            -OutputFile "${PIPL_RC}"
            -EnableGpu ${PIPL_ENABLE_GPU}
        DEPENDS
            src/BetterAEGlassPiPL.r
            cmake/CompilePiPL.ps1
        VERBATIM)
    list(APPEND GLASS_SOURCES "${PIPL_RC}")
endif()

add_library(BetterAEGlass MODULE ${GLASS_SOURCES})

target_include_directories(BetterAEGlass PRIVATE
    "${AE_EXAMPLES}/Headers"
    "${AE_EXAMPLES}/Headers/SP"
    "${AE_EXAMPLES}/Resources"
    "${AE_EXAMPLES}/Util"
    "${CMAKE_CURRENT_SOURCE_DIR}/src")

target_compile_definitions(BetterAEGlass PRIVATE
    PF_DEEP_COLOR_AWARE=1)

if(BETTER_GLASS_ENABLE_CUDA)
    target_compile_definitions(BetterAEGlass PRIVATE
        BETTER_GLASS_ENABLE_CUDA=1)
    target_link_libraries(BetterAEGlass PRIVATE CUDA::cudart_static)
    set_target_properties(BetterAEGlass PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "75;86;89;90;100;120")
    target_compile_options(BetterAEGlass PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
endif()

if(MSVC)
    target_include_directories(BetterAEGlass PRIVATE
        "${AE_EXAMPLES}/Headers/Win")
    target_compile_definitions(BetterAEGlass PRIVATE
        MSWindows
        WIN32
        _WINDOWS
        NOMINMAX)
    target_compile_options(BetterAEGlass PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->
        $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>
        $<$<COMPILE_LANGUAGE:CXX>:/openmp>)
    set_target_properties(BetterAEGlass PROPERTIES
        PREFIX ""
        SUFFIX ".aex"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/dist"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/dist")
    foreach(CONFIGURATION Debug Release RelWithDebInfo MinSizeRel)
        string(TOUPPER "${CONFIGURATION}" CONFIGURATION_UPPER)
        set_target_properties(BetterAEGlass PROPERTIES
            "RUNTIME_OUTPUT_DIRECTORY_${CONFIGURATION_UPPER}"
                "${CMAKE_CURRENT_SOURCE_DIR}/dist"
            "LIBRARY_OUTPUT_DIRECTORY_${CONFIGURATION_UPPER}"
                "${CMAKE_CURRENT_SOURCE_DIR}/dist")
    endforeach()
elseif(APPLE)
    if(NOT CMAKE_GENERATOR STREQUAL "Xcode")
        message(FATAL_ERROR "The macOS Metal target must be generated with -G Xcode.")
    endif()
    target_sources(BetterAEGlass PRIVATE
        src/BetterAEGlassPiPL.r)
    set_source_files_properties(src/BetterAEGlassPiPL.r PROPERTIES
        XCODE_EXPLICIT_FILE_TYPE "sourcecode.rez")
    target_compile_options(BetterAEGlass PRIVATE
        -Wall
        -Wextra
        -Wno-unused-parameter)
    set_target_properties(BetterAEGlass PROPERTIES
        BUNDLE TRUE
        BUNDLE_EXTENSION "plugin"
        PREFIX ""
        SUFFIX ""
        MACOSX_BUNDLE_INFO_PLIST
            "${CMAKE_CURRENT_SOURCE_DIR}/mac/BetterAEGlass.plugin-Info.plist"
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "com.betterae.glass"
        XCODE_ATTRIBUTE_REZ_PREPROCESSOR_DEFINITIONS "__MACH__"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/dist")
else()
    message(FATAL_ERROR "Better AE Glass supports Windows/MSVC and macOS/Xcode.")
endif()

