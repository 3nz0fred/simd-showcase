# Generates ${BINARY_DIR}/generated/version.h from src/version.h.in at configure and build time.
# Only updates version.h when its content actually changes so incremental builds do not recompile needlessly.
execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE SIMD_GIT_HASH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

file(MAKE_DIRECTORY "${BINARY_DIR}/generated")
configure_file("${SOURCE_DIR}/src/version.h.in" "${BINARY_DIR}/generated/version.h.tmp" @ONLY)
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${BINARY_DIR}/generated/version.h.tmp"
        "${BINARY_DIR}/generated/version.h"
)
