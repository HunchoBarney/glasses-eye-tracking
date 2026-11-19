cmake_minimum_required(VERSION 3.25)
project(EyeTrackPackageConsumer LANGUAGES C)
enable_testing()
find_package(eyetrack 0.1 CONFIG REQUIRED)
add_executable(consumer main.c)
target_compile_features(consumer PRIVATE c_std_11)
set_target_properties(consumer PROPERTIES C_EXTENSIONS OFF)
target_link_libraries(consumer PRIVATE eyetrack::sdk)
if(WIN32)
    add_custom_command(TARGET consumer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:eyetrack::sdk> $<TARGET_FILE_DIR:consumer>
        VERBATIM
    )
endif()
add_test(NAME installed.c_consumer COMMAND consumer)
