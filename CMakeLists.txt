cmake_minimum_required(VERSION 3.24)
# The single source of truth for the version. Bump it here and add a matching
# "## [x.y.z]" section to CHANGELOG.md; tagging vX.Y.Z publishes a release.
project(SimdShowcase VERSION 0.15.0 LANGUAGES C CXX RC)

set(SIMD_TARGET_ARM64 OFF)
if(CMAKE_GENERATOR_PLATFORM MATCHES "^(ARM64|arm64)$"
   OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|AARCH64|aarch64)$"
   OR MSVC_CXX_ARCHITECTURE_ID MATCHES "^(ARM64|arm64)$"
   OR CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(ARM64|arm64)$")
  set(SIMD_TARGET_ARM64 ON)
endif()
if(NOT SIMD_TARGET_ARM64)
  enable_language(ASM_MASM)
endif()

# Short commit hash for "About" text and --selftest (checked on every build; only rewrites version.h on change).
set(SIMD_VERSION_H "${CMAKE_BINARY_DIR}/generated/version.h")
execute_process(
  COMMAND ${CMAKE_COMMAND}
    -DSOURCE_DIR=${CMAKE_SOURCE_DIR}
    -DBINARY_DIR=${CMAKE_BINARY_DIR}
    -DPROJECT_VERSION=${PROJECT_VERSION}
    -DPROJECT_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    -DPROJECT_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    -DPROJECT_VERSION_PATCH=${PROJECT_VERSION_PATCH}
    -P ${CMAKE_SOURCE_DIR}/cmake/git_version.cmake
)
configure_file(src/version.rc.in ${CMAKE_BINARY_DIR}/generated/version.rc @ONLY)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Static CRT (/MT): the exe depends only on system DLLs, so the portable single exe runs on a clean
# machine without the VC++ redistributable.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")

set(IMGUI_DIR ${CMAKE_SOURCE_DIR}/third_party/imgui)

add_library(dear_imgui STATIC
  ${IMGUI_DIR}/imgui.cpp
  ${IMGUI_DIR}/imgui_draw.cpp
  ${IMGUI_DIR}/imgui_tables.cpp
  ${IMGUI_DIR}/imgui_widgets.cpp
  ${IMGUI_DIR}/backends/imgui_impl_win32.cpp
  ${IMGUI_DIR}/backends/imgui_impl_dx11.cpp
)
target_include_directories(dear_imgui PUBLIC ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_compile_definitions(dear_imgui PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
  target_compile_options(dear_imgui PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W0 /utf-8 /EHsc /Zi>)
endif()

if(SIMD_TARGET_ARM64)
  set(KERNEL_SOURCES
    src/kernels/k_scalar.cpp
    src/kernels/k_neon.cpp
  )
else()
  set(KERNEL_SOURCES
    src/kernels/k_scalar.cpp
    src/kernels/k_mmx.cpp
    src/kernels/k_mmx.asm
    src/kernels/k_3dnow.cpp
    src/kernels/k_3dnow.asm
    src/kernels/k_sse.cpp
    src/kernels/k_sse2.cpp
    src/kernels/k_sse3.cpp
    src/kernels/k_sse41.cpp
    src/kernels/k_avx.cpp
    src/kernels/k_fma4.cpp
    src/kernels/k_avx2.cpp
    src/kernels/k_avx512vl.cpp
    src/kernels/k_avx512.cpp
    src/kernels/k_avx512_fp16.cpp
    src/kernels/k_avx10_1.cpp
    src/kernels/k_avx10_2.cpp
    src/kernels/k_adx.asm
  )
endif()

add_executable(simd_showcase WIN32
  src/main.cpp
  src/app.cpp
  src/app_paths.cpp
  src/cpu_features.cpp
  src/thread_pool.cpp
  src/gpu_fractal.cpp
  src/gpu_adapter.cpp
  src/gpu_d3d12.cpp
  src/gpu_d3d9.cpp
  src/gpu_d3d10.cpp
  src/gpu_opengl.cpp
  src/gpu_opencl.cpp
  src/gpu_vulkan.cpp
  src/gpu_hip.cpp
  src/audio_capture.cpp
  src/visualizer.cpp
  src/vis_classic.cpp
  src/vis_modern.cpp
  src/tensor_lab.cpp
  src/updater.cpp
  src/settings_store.cpp
  src/cli_options.cpp
  src/settings_ui.cpp
  src/cuda_driver.cpp
  src/gpu_cuda.cpp
  src/ext_lab.cpp
  src/badges.cpp
  src/hw_stats.cpp
  src/sys_hw_info.cpp
  src/silicon_view.cpp
  src/glass_ui.cpp
  src/hdr_output.cpp
  src/app_ui.cpp
  src/app_shell.cpp
  src/bench_profile.cpp
  src/app_bench.cpp
  src/command_palette.cpp
  src/perturb.cpp
  src/fractal_ui.cpp
  src/fractal_color.cpp
  src/tiers.cpp
  src/selftest.cpp
  src/shader_cache.cpp
  src/startup.cpp
  src/logo.cpp
  src/logo_export.cpp
  ${CMAKE_BINARY_DIR}/generated/version.rc
  ${KERNEL_SOURCES}
)

# Demos mode: every .cpp under src/demos registers itself (REGISTER_DEMO), so new demos need no list edits.
file(GLOB DEMO_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/demos/*.cpp)
target_sources(simd_showcase PRIVATE ${DEMO_SOURCES} src/app_demos.cpp)
# Per-file SIMD flags for demo CPU kernels (dispatched at runtime from CPUID).
if(NOT SIMD_TARGET_ARM64)
  set_source_files_properties(src/demos/life_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/demos/neural_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/demos/blackhole_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/demos/mpm_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/demos/rigidbody_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/demos/cloth_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/demos/fdtd_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/demos/surrogate_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/demos/life_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/demos/blackhole_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/demos/mpm_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/demos/rigidbody_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/demos/cloth_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/demos/fdtd_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/demos/surrogate_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
endif()

# Demo shaders: HLSL text for the D3D11 path and, when dxc.exe is available, DXIL for the D3D12 path.
include(cmake/demo_shaders.cmake)
simd_shader(gpu12 FILES bind.hlsli gpu12.hlsl ENTRIES CSMip:cs CSTest:cs)
simd_shader(ocean FILES bind.hlsli ocean.hlsl ENTRIES CSSpectrum:cs CSFFTH:cs CSFFTV:cs CSFinalize:cs CSDown:cs CSBlur:cs CSPost:cs
            VSWater:vs PSWater:ps VSSky:vs PSSky:ps)
foreach(k gen:CSGen fwd:CSFwd bwddata:CSBwdData wgrad:CSWGrad loss:CSLoss eval:CSEval reduce:CSReduce hashbwd:CSHashBwd adam:CSAdam wvis:CSWVis target:CSTarget compose:CSCompose)
  string(REPLACE ":" ";" kv "${k}")
  list(GET kv 0 name)
  list(GET kv 1 entry)
  set(entries ${entry}:cs)
  if(name MATCHES "^(gen|fwd|bwddata|wgrad|adam|wvis)$")
    list(APPEND entries ${entry}:cs:fp16)
  endif()
  simd_shader(neural_${name} FILES bind.hlsli neural_pre.hlsl neural_${name}.hlsl ENTRIES ${entries})
endforeach()
simd_shader(galaxy_sim FILES bind.hlsli galaxy_sim.hlsl ENTRIES CSKick:cs CSAcc:cs CSAcc:cs:wave CSAcc:cs:fp16 CSAcc:cs:fp16wave)
simd_shader(galaxy_stat FILES bind.hlsli galaxy_stat.hlsl ENTRIES CSStat:cs)
simd_shader(galaxy_render FILES bind.hlsli galaxy_render.hlsl ENTRIES CSSplat:cs CSResolve:cs)
simd_shader(galaxy_post FILES bind.hlsli galaxy_post.hlsl ENTRIES CSDown:cs CSBlur:cs CSTone:cs)
simd_shader(life FILES bind.hlsli life.hlsl ENTRIES CSStep:cs CSEdit:cs CSHeat:cs CSReduce:cs CSDisplay:cs)
simd_shader(living FILES bind.hlsli living.hlsl ENTRIES CSClearDep:cs CSAgentInit:cs CSAgent:cs CSDiffuse:cs CSSlimeDisp:cs CSRdInit:cs CSRdStep:cs CSRdDisp:cs)
simd_shader(pathtracer_trace FILES bind.hlsli pathtracer_trace.hlsl ENTRIES CSTrace:cs)
simd_shader(pathtracer_post FILES bind.hlsli pathtracer_post.hlsl ENTRIES CSPost:cs CSBloomDown:cs CSBlurH:cs CSBlurV:cs CSAtrous:cs)
simd_shader(windtunnel_sim FILES bind.hlsli windtunnel_common.hlsli windtunnel_sim.hlsl ENTRIES CSInitVel:cs CSInitDye:cs CSAdvVel:cs CSMcVel:cs CSCurl:cs CSForce:cs CSDiv:cs CSCoef:cs CSPressR:cs CSPressB:cs CSResidual:cs CSRestrict:cs CSCoarsen:cs CSProlong:cs CSProj:cs CSAdvDye:cs CSMcDye:cs)
simd_shader(windtunnel_render FILES bind.hlsli windtunnel_common.hlsli windtunnel_render.hlsl ENTRIES CSRef:cs CSAvgCp:cs CSRowStats:cs CSSumStats:cs CSPartInit:cs CSClearAccum:cs CSPartStep:cs CSTrail:cs CSDisplay:cs)
simd_shader(dxr FILES bind.hlsli dxr.hlsl ENTRIES CSTraceDXR:cs:dxr CSTraceD3D11:cs CSPost:cs)

# Helper to compile Shader Model 6.8 Work Graph DXIL libraries (lib_6_8) into shadergen/ when dxc supports it.
function(simd_shader_lib prog entry variant)
  if(NOT dxc)
    return()
  endif()
  set(probe_wg ${SHADER_GEN}/probe_wg.hlsl)
  file(WRITE ${probe_wg} "struct R { float4 v; }; [Shader(\"node\")][NodeLaunch(\"thread\")] void N(ThreadNodeInputRecord<R> i) { }\n")
  execute_process(COMMAND "${dxc}" -nologo -T lib_6_8 -HV 2018 -Fo ${SHADER_GEN}/probe_wg.cso ${probe_wg}
                  RESULT_VARIABLE wg_rc OUTPUT_QUIET ERROR_QUIET)
  if(NOT wg_rc EQUAL 0)
    message(STATUS "dxc does not support lib_6_8 Work Graphs; building compute fallback only.")
    return()
  endif()
  set(hlsl ${SHADER_GEN}/${prog}.hlsl)
  set(sym dxil_${prog}_${entry}_${variant})
  set(out ${SHADER_GEN}/${sym}.h)
  add_custom_command(OUTPUT ${out}
    COMMAND "${dxc}" -nologo -T lib_6_8 -O3 -HV 2018 -D WORK_GRAPH=1 -Vn ${sym} -Fh ${out} ${hlsl}
    DEPENDS ${hlsl}
    COMMENT "DXIL lib_6_8 ${prog} (${variant})" VERBATIM)
  list(APPEND SHADER_HEADERS ${out})
  string(APPEND SHADER_INCLUDES "#include \"${sym}.h\"\n")
  string(APPEND SHADER_DXIL_CASES "    { \"${prog}\", \"${entry}\", \"${variant}\", ${sym}, sizeof(${sym}) },\n")
  set(SHADER_HEADERS "${SHADER_HEADERS}" PARENT_SCOPE)
  set(SHADER_INCLUDES "${SHADER_INCLUDES}" PARENT_SCOPE)
  set(SHADER_DXIL_CASES "${SHADER_DXIL_CASES}" PARENT_SCOPE)
endfunction()

simd_shader(workgraph FILES bind.hlsli workgraph.hlsl ENTRIES CSInitCores:cs CSEmitFallback:cs CSFractureFallback:cs CSSparkFallback:cs CSResolve:cs)
simd_shader_lib(workgraph lib wg)
simd_shader_table(simd_showcase)

if(dxc)
  foreach(entry CSMainF CSMainD)
    set(sym dxil_fractal12_${entry})
    set(out ${SHADER_GEN}/${sym}.h)
    add_custom_command(OUTPUT ${out}
      COMMAND "${dxc}" -nologo -T cs_6_6 -E ${entry} -O3 -HV 2018 -Vn ${sym} -Fh ${out} ${CMAKE_SOURCE_DIR}/src/shaders/fractal12_sm6.hlsl
      DEPENDS ${CMAKE_SOURCE_DIR}/src/shaders/fractal12_sm6.hlsl
      COMMENT "DXIL cs_6_6 fractal12 ${entry}" VERBATIM)
    target_sources(simd_showcase PRIVATE ${out})
  endforeach()
  target_compile_definitions(simd_showcase PRIVATE SIMD_HAS_FRACTAL12_SM6=1)
endif()

target_include_directories(simd_showcase PRIVATE src ${CMAKE_BINARY_DIR}/generated)
target_compile_definitions(simd_showcase PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
  target_compile_options(simd_showcase PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W3 /utf-8 /permissive- /EHsc /Zi>)
  target_link_options(simd_showcase PRIVATE /DEBUG $<$<NOT:$<CONFIG:Debug>>:/OPT:REF> $<$<NOT:$<CONFIG:Debug>>:/OPT:ICF>)
endif()
target_link_libraries(simd_showcase PRIVATE dear_imgui d3d11 d3d12 dxgi d3dcompiler windowscodecs ole32 pdh winmm winhttp crypt32 bcrypt shell32)

# Each ISA tier lives in its own translation unit with its own /arch flag, so the
# compiler can never leak wider instructions into the narrower tiers. Kernel TUs
# include no STL headers, which avoids ODR clashes between inline functions
# compiled for different ISAs. (On x64, SSE/SSE2 are the baseline: no flag.)
if(NOT SIMD_TARGET_ARM64)
  set_source_files_properties(src/kernels/k_avx.cpp     PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  set_source_files_properties(src/kernels/k_fma4.cpp    PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  set_source_files_properties(src/kernels/k_avx2.cpp    PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/kernels/k_avx512vl.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/k_avx512.cpp  PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/k_avx512_fp16.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/k_avx10_1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX10.1")
  set_source_files_properties(src/kernels/k_avx10_2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX10.2")
endif()


# Re-embed the icon when the .ico changes.
set_source_files_properties(${CMAKE_BINARY_DIR}/generated/version.rc PROPERTIES OBJECT_DEPENDS ${CMAKE_SOURCE_DIR}/resources/app.ico)

add_custom_target(update_git_version ALL
  COMMAND ${CMAKE_COMMAND}
    -DSOURCE_DIR=${CMAKE_SOURCE_DIR}
    -DBINARY_DIR=${CMAKE_BINARY_DIR}
    -DPROJECT_VERSION=${PROJECT_VERSION}
    -DPROJECT_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    -DPROJECT_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    -DPROJECT_VERSION_PATCH=${PROJECT_VERSION_PATCH}
    -P ${CMAKE_SOURCE_DIR}/cmake/git_version.cmake
  BYPRODUCTS "${SIMD_VERSION_H}"
  COMMENT "Checking git commit hash for version.h"
)
add_dependencies(simd_showcase update_git_version)
