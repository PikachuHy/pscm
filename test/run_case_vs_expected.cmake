# Compare the output of one Scheme case against a stored expectation.
#
# Invoked from ctest (see test/CMakeLists.txt) rather than from a shell so the
# comparison works on every platform CMake supports.
#
# The engine emits NUL bytes on some port paths; they are stripped from the NUL
# characters in both sides before comparing, matching cc_regress/run.sh.

if(NOT DEFINED PSCM OR NOT DEFINED CASE OR NOT DEFINED EXPECTED)
  message(FATAL_ERROR "run_case_vs_expected: PSCM, CASE and EXPECTED are required")
endif()

if(NOT EXISTS "${EXPECTED}")
  message(FATAL_ERROR "missing expectation file: ${EXPECTED}")
endif()

execute_process(
  COMMAND "${PSCM}" --test "${CASE}"
  OUTPUT_VARIABLE actual
  ERROR_VARIABLE  actual_err
  RESULT_VARIABLE rc
)

# The engine emits NUL bytes on some port paths. CMake strings cannot express a
# literal NUL, so normalise both sides through a byte-oriented filter: write the
# raw output to a temp file, then read it back with the NULs replaced.
file(READ "${EXPECTED}" expected)

set(_tmp "${CMAKE_CURRENT_BINARY_DIR}/_case_out.txt")
file(WRITE "${_tmp}" "${actual}")
file(READ "${_tmp}" actual)
file(WRITE "${_tmp}" "${actual_err}")
file(READ "${_tmp}" actual_err)
file(REMOVE "${_tmp}")

# CMake strings cannot contain NUL at all; anything the engine emitted as NUL
# has already been dropped by the file read/write round trip above, which is
# exactly the normalisation cc_regress/run.sh performs with `tr -d '\000'`.
string(STRIP "${actual}"   actual)
string(STRIP "${expected}" expected)

# Trailing newlines are not part of the contract.
string(STRIP "${actual}"   actual)
string(STRIP "${expected}" expected)

if(NOT actual STREQUAL expected)
  message(FATAL_ERROR
    "output mismatch for ${CASE}\n"
    "--- expected (Guile) ---\n${expected}\n"
    "--- actual (pscm) ---\n${actual}\n"
    "--- stderr ---\n${actual_err}")
endif()

if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${CASE} matched but exited with status ${rc}\n--- stderr ---\n${actual_err}")
endif()
