cmake_minimum_required(VERSION 3.25)
project(EyeTrackSDK VERSION 0.1.0 LANGUAGES C CXX)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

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
    add_executable(orientation_tests tests/orientation_tests.cpp)
    target_compile_features(orientation_tests PRIVATE cxx_std_20)
    target_link_libraries(orientation_tests PRIVATE eyetrack::sdk)
    eyetrack_warnings(orientation_tests)

    add_executable(samples_tests tests/samples_tests.cpp)
    target_compile_features(samples_tests PRIVATE cxx_std_20)
    target_link_libraries(samples_tests PRIVATE eyetrack::sdk Threads::Threads)
    eyetrack_warnings(samples_tests)

    add_executable(calibration_tests tests/calibration_tests.cpp)
    target_compile_features(calibration_tests PRIVATE cxx_std_20)
    target_link_libraries(calibration_tests PRIVATE eyetrack::sdk)
    eyetrack_warnings(calibration_tests)

    add_executable(capture_tests tests/capture_tests.cpp src/capture_state.cpp)
    target_compile_features(capture_tests PRIVATE cxx_std_20)
    target_include_directories(capture_tests PRIVATE src)
    target_link_libraries(capture_tests PRIVATE eyetrack::sdk Threads::Threads)
    eyetrack_warnings(capture_tests)

    # Contains the capture interface itself, so a made-up platform can stand in.
    add_executable(capture_open_tests tests/capture_open_tests.cpp
        src/capture.cpp src/capture_state.cpp src/sdk.cpp src/samples.cpp)
    target_compile_features(capture_open_tests PRIVATE cxx_std_20)
    target_compile_definitions(capture_open_tests PRIVATE EYETRACK_BUILDING_SDK)
    target_include_directories(capture_open_tests PRIVATE include src)
    target_link_libraries(capture_open_tests PRIVATE Threads::Threads)
    eyetrack_warnings(capture_open_tests)

    if(WIN32)
        target_compile_definitions(capture_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)

        add_executable(windows_stream_tests tests/windows_stream_tests.cpp
            src/windows_stream.cpp src/capture_state.cpp)
        target_compile_features(windows_stream_tests PRIVATE cxx_std_20)
        target_compile_definitions(windows_stream_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        target_include_directories(windows_stream_tests PRIVATE src)
        target_link_libraries(windows_stream_tests PRIVATE eyetrack::sdk
            mfplat mfreadwrite mf mfuuid ole32)
        eyetrack_warnings(windows_stream_tests)
    endif()

    add_executable(c_api_smoke tests/c_api_smoke.c)
    target_compile_features(c_api_smoke PRIVATE c_std_11)
    target_link_libraries(c_api_smoke PRIVATE eyetrack::sdk)
    eyetrack_warnings(c_api_smoke)

    if(WIN32)
        foreach(target orientation_tests c_api_smoke)
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:eyetrack_sdk> $<TARGET_FILE_DIR:${target}>
                VERBATIM
            )
        endforeach()
    endif()

    foreach(case abi dimensions points inverse off_image point_errors
        gray_images color_images padding raw_immutable
        input_errors small_buffers overlap metadata_errors all_grid_points)
        add_test(NAME native.${case} COMMAND orientation_tests ${case})
    endforeach()
    add_test(NAME abi.c_consumer COMMAND c_api_smoke)
    foreach(case layouts clocks frames validity freshness predictions replay latest
        replay_errors concurrent_reads)
        add_test(NAME samples.${case} COMMAND samples_tests ${case})
    endforeach()
    foreach(case recovers_curve extrapolation undetermined damaged_model)
        add_test(NAME calibration.${case} COMMAND calibration_tests ${case})
    endforeach()
    foreach(case rows ownership latest buffers failure selection camera_entries timing overflow)
        add_test(NAME capture.${case} COMMAND capture_tests ${case})
    endforeach()
    foreach(case opens refused failed_while_opening)
        add_test(NAME capture_open.${case} COMMAND capture_open_tests ${case})
    endforeach()
    if(WIN32)
        add_test(NAME capture.windows_errors COMMAND capture_tests windows_errors)
        foreach(case frames busy unplugged unsupported_mode format_change silent closing)
            add_test(NAME windows_stream.${case} COMMAND windows_stream_tests ${case})
        endforeach()
    endif()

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
