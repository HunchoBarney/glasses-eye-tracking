cmake_minimum_required(VERSION 3.25)
project(EyeTrackSDK VERSION 0.1.0 LANGUAGES C CXX)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

# For Release builds. MSVC cannot combine it with the checks its Debug builds have.
option(EYETRACK_MEMORY_CHECK "Build so that the C++ and C tests stop at the first memory error" OFF)
if(EYETRACK_MEMORY_CHECK)
    if(MSVC)
        add_compile_options(/fsanitize=address /Zi)
        add_link_options(/DEBUG /INCREMENTAL:NO)
    else()
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer -g)
        add_link_options(-fsanitize=address)
    endif()
endif()

add_library(eyetrack_sdk SHARED
    src/sdk.cpp src/samples.cpp src/virtual_source.cpp src/capture.cpp src/capture_state.cpp
    src/experimental.cpp src/calibration.cpp
    src/pupil/image.cpp src/pupil/ellipse.cpp src/pupil/candidates.cpp
    src/pupil/robust_fit.cpp src/pupil/measure.cpp src/pupil/detector.cpp)
add_library(eyetrack::sdk ALIAS eyetrack_sdk)
target_compile_features(eyetrack_sdk PRIVATE cxx_std_20)
target_compile_definitions(eyetrack_sdk PRIVATE EYETRACK_BUILDING_SDK)
target_link_libraries(eyetrack_sdk PRIVATE Threads::Threads)
if(WIN32)
    target_sources(eyetrack_sdk PRIVATE src/capture_windows.cpp src/windows_stream.cpp)
    target_compile_definitions(eyetrack_sdk PRIVATE
        EYETRACK_HAS_NATIVE_CAPTURE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(eyetrack_sdk PRIVATE mfplat mfreadwrite mf mfuuid ole32 cfgmgr32 uuid)
elseif(APPLE)
    enable_language(OBJCXX)
    target_sources(eyetrack_sdk PRIVATE src/capture_macos.mm)
    target_compile_definitions(eyetrack_sdk PRIVATE EYETRACK_HAS_NATIVE_CAPTURE)
    set_target_properties(eyetrack_sdk PROPERTIES
        OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED YES OBJCXX_EXTENSIONS OFF)
    target_compile_options(eyetrack_sdk PRIVATE "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc;-fblocks>")
    foreach(framework AVFoundation Foundation CoreMedia CoreVideo)
        find_library(EYETRACK_${framework}_FRAMEWORK ${framework} REQUIRED)
        target_link_libraries(eyetrack_sdk PRIVATE "${EYETRACK_${framework}_FRAMEWORK}")
    endforeach()
else()
    target_sources(eyetrack_sdk PRIVATE src/capture_stub.cpp)
endif()
target_include_directories(eyetrack_sdk PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
if(APPLE)
    set_target_properties(eyetrack_sdk PROPERTIES INSTALL_NAME_DIR "@rpath")
endif()
set_target_properties(eyetrack_sdk PROPERTIES
    EXPORT_NAME sdk
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    DEBUG_POSTFIX d
)

function(eyetrack_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endfunction()
eyetrack_warnings(eyetrack_sdk)

if(BUILD_TESTING)
    # Builds tests/<suite>_tests.cpp. CTest runs each of its cases on its own.
    function(eyetrack_test suite)
        cmake_parse_arguments(PARSE_ARGV 1 TEST "" "" "SOURCES;LIBRARIES;CASES")
        set(program ${suite}_tests)
        add_executable(${program} tests/${program}.cpp ${TEST_SOURCES})
        target_compile_features(${program} PRIVATE cxx_std_20)
        target_link_libraries(${program} PRIVATE ${TEST_LIBRARIES} Threads::Threads)
        if(TEST_SOURCES)
            target_include_directories(${program} PRIVATE src)
        endif()
        if(WIN32)
            target_compile_definitions(${program} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        endif()
        eyetrack_warnings(${program})
        foreach(case IN LISTS TEST_CASES)
            add_test(NAME ${suite}.${case} COMMAND ${program} ${case})
        endforeach()
    endfunction()

    eyetrack_test(orientation LIBRARIES eyetrack::sdk
        CASES abi dimensions points inverse off_image point_errors gray_images color_images padding
              raw_immutable input_errors small_buffers overlap metadata_errors all_grid_points)
    eyetrack_test(samples LIBRARIES eyetrack::sdk
        CASES layouts clocks frames validity freshness predictions replay latest replay_errors concurrent_reads)
    eyetrack_test(calibration LIBRARIES eyetrack::sdk
        CASES recovers_curve extrapolation undetermined damaged_model)
    eyetrack_test(detector LIBRARIES eyetrack::sdk
        CASES every_layout corner_regions pupils_at_edges clutter refused_calls)
    eyetrack_test(capture SOURCES src/capture_state.cpp LIBRARIES eyetrack::sdk
        CASES rows ownership release_pixels latest buffers failure selection camera_entries timing overflow)
    # Contains the capture interface itself, so a made-up platform can stand in.
    eyetrack_test(capture_open
        SOURCES src/capture.cpp src/capture_state.cpp src/sdk.cpp src/samples.cpp
        CASES opens refused out_of_memory unexpected_error failed_while_opening)
    target_compile_definitions(capture_open_tests PRIVATE EYETRACK_BUILDING_SDK)
    target_include_directories(capture_open_tests PRIVATE include)
    if(WIN32)
        add_test(NAME capture.windows_errors COMMAND capture_tests windows_errors)
        eyetrack_test(windows_stream SOURCES src/windows_stream.cpp src/capture_state.cpp
            LIBRARIES eyetrack::sdk mfplat mfreadwrite mf mfuuid ole32
            CASES frames busy unplugged unsupported_mode format_change silent closing)
        eyetrack_test(windows_cameras
            SOURCES src/capture_windows.cpp src/windows_stream.cpp src/capture_state.cpp
            LIBRARIES eyetrack::sdk mfplat mfreadwrite mf mfuuid ole32
            CASES nameless overlong_id invalid_name not_usb)
        # Lets the test define a function that normally comes from cfgmgr32.dll.
        target_compile_definitions(windows_cameras_tests PRIVATE _CFGMGR32_)
    endif()

    add_executable(c_api_smoke tests/c_api_smoke.c)
    target_compile_features(c_api_smoke PRIVATE c_std_11)
    target_link_libraries(c_api_smoke PRIVATE eyetrack::sdk)
    eyetrack_warnings(c_api_smoke)

    add_test(NAME abi.c_consumer COMMAND c_api_smoke)

    # Python itself is built without the memory check, so only the C++ and C tests run with it.
    if(NOT EYETRACK_MEMORY_CHECK)
        find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
        add_test(NAME bindings.python
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_CURRENT_SOURCE_DIR}/tests/python -v
        )
        set_tests_properties(bindings.python PROPERTIES ENVIRONMENT
            "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/bindings/python;EYETRACK_LIBRARY=$<TARGET_FILE:eyetrack_sdk>"
        )
        add_test(NAME diagnostic.simulated_dot
            COMMAND ${Python3_EXECUTABLE} -m eyetrack_sdk.gaze_dot
                --library $<TARGET_FILE:eyetrack_sdk> --simulate --headless)
        add_test(NAME diagnostic.waiting_for_live
            COMMAND ${Python3_EXECUTABLE} -m eyetrack_sdk.gaze_dot
                --library $<TARGET_FILE:eyetrack_sdk> --headless)
        set_tests_properties(diagnostic.simulated_dot diagnostic.waiting_for_live PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/bindings/python")
    elseif(MSVC)
        # The checker's own library is next to the compiler.
        get_filename_component(compiler_folder "${CMAKE_CXX_COMPILER}" DIRECTORY)
        get_property(tests DIRECTORY PROPERTY TESTS)
        set_tests_properties(${tests} PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${compiler_folder}")
    endif()
endif()

install(TARGETS eyetrack_sdk EXPORT eyetrackTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES include/eyetrack/sdk.h include/eyetrack/samples.h include/eyetrack/capture.h
    include/eyetrack/experimental.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eyetrack)
install(EXPORT eyetrackTargets NAMESPACE eyetrack::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/eyetrack
)
configure_package_config_file(cmake/eyetrackConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/eyetrackConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/eyetrack
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/eyetrackConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/eyetrackConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/eyetrackConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/eyetrack
)
