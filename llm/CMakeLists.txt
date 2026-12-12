add_library(mlc_llm llama.c)
add_library(mlc::llm ALIAS mlc_llm)
set_target_properties(mlc_llm PROPERTIES EXPORT_NAME llm C_STANDARD 11
    C_STANDARD_REQUIRED YES C_EXTENSIONS OFF C_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON)
target_link_libraries(mlc_llm PUBLIC mlc::torch PRIVATE mlc::matrix)
if(MLC_MATRIX_THREADS)
    target_compile_definitions(mlc_llm PRIVATE MLC_TORCH_THREADS)
    if(NOT WIN32)
        target_link_libraries(mlc_llm PRIVATE -pthread)
        target_compile_options(mlc_llm PRIVATE -pthread)
    endif()
endif()
configure_file(llama.h "include/mlc/llm/llama.h" COPYONLY)
target_include_directories(mlc_llm PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
if(BUILD_SHARED_LIBS)
    target_compile_definitions(mlc_llm PRIVATE MLC_LLM_EXPORTS PUBLIC MLC_LLM_SHARED)
endif()
if(MSVC)
    target_compile_options(mlc_llm PRIVATE /W4 /fp:precise)
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mlc_llm PRIVATE -Wall -Wextra -ffp-contract=off)
endif()
if(NOT WIN32)
    target_link_libraries(mlc_llm PRIVATE m)
endif()
install(TARGETS mlc_llm EXPORT mlcTargets
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES llama.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/mlc/llm")
