cmake_minimum_required(VERSION 3.12)

project(OBSYC_FW_PROBE)

find_package(ObsycFramework REQUIRED CONFIGS ObsycFramework.cmake)

if(WIN32)
get_target_property(ObsycFramework_LIBRARIES ObsycFramework::ObsycFramework IMPORTED_IMPLIB_RELEASE)
get_target_property(ObsycToolkit_LIBRARIES ObsycFramework::ObsycToolkit IMPORTED_IMPLIB_RELEASE)
endif(WIN32)
if(UNIX)
get_target_property(ObsycFramework_LIBRARIES ObsycFramework::ObsycFramework IMPORTED_LOCATION_RELEASE)
get_target_property(ObsycToolkit_LIBRARIES ObsycFramework::ObsycToolkit IMPORTED_LOCATION_RELEASE)
endif(UNIX)

get_target_property(ObsycFramework_INCLUDE_DIRS ObsycFramework::ObsycFramework INTERFACE_INCLUDE_DIRECTORIES)

add_executable(OBSYC_FW_PROBE obsyc_framework_probe.cpp)

target_link_libraries(OBSYC_FW_PROBE ObsycFramework)

message("IncludeDir=${ObsycFramework_INCLUDE_DIRS}")
message("ObsycFrameworkLibraries=${ObsycFramework_LIBRARIES}")
message("ObsycToolkitLibraries=${ObsycToolkit_LIBRARIES}")
