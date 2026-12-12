find_package(OpenVINO CONFIG REQUIRED COMPONENTS Runtime)
target_sources(mlc_native PRIVATE npu.c)
target_link_libraries(mlc_native PRIVATE openvino::runtime::c)
if(MSVC)
    # OpenVINO checks the C++ compiler ID in C-only builds. Opt out of its GCC warning flag.
    set_property(TARGET mlc_native PROPERTY TREAT_DEPRECATED_DECLARATIONS_AS_ERRORS TRUE)
endif()
