# SPDX-License-Identifier: BSD-3-Clause
# PoseLib's locked CMake recipe treats all non-cl.exe frontends as Unix
# compilers. AMD's GNU-style Clang targets the Windows MSVC ABI, which
# rejects -fPIC. Correct only this target's build option, after the upstream
# target is created. No COLMAP/PoseLib source files are edited.
if(NOT WIN32 OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
   OR NOT CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC"
   OR NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "GNU"
   OR NOT PROJECT_NAME STREQUAL "PoseLib")
  message(FATAL_ERROR "Windows HIP PoseLib compatibility hook used in the wrong project/toolchain")
endif()

function(ooosplat_poselib_windows_hip_flags)
  if(NOT TARGET PoseLib)
    message(FATAL_ERROR "PoseLib target not found; review the compatibility hook")
  endif()
  get_target_property(options PoseLib COMPILE_OPTIONS)
  list(FILTER options INCLUDE REGEX "^-fPIC$")
  list(LENGTH options count)
  if(NOT count EQUAL 1)
    message(FATAL_ERROR "PoseLib recipe changed; review the Windows HIP -fPIC compatibility hook")
  endif()
  get_target_property(options PoseLib COMPILE_OPTIONS)
  list(REMOVE_ITEM options "-fPIC")
  set_property(TARGET PoseLib PROPERTY COMPILE_OPTIONS "${options}")
  message(STATUS "PoseLib: removed unsupported -fPIC for Windows Clang/MSVC ABI")
endfunction()

cmake_language(DEFER CALL ooosplat_poselib_windows_hip_flags)
