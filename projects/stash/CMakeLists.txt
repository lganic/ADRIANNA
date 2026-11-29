evodev_add_project(stash
    TITLE "Stash: remember where the nut is"
    SEED 125
    SOURCES
        stash.cpp
        brain.cpp
        readout.cpp
        physics.cpp
    LIBRARIES
        box2d
)

# Runs the simulation with no window, for experiments. See headless.cpp.
add_executable(stash_headless headless.cpp)
target_link_libraries(stash_headless PRIVATE stash_sim)
set_target_properties(stash_headless PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

if(NOT MSVC)
    target_compile_options(stash_headless PRIVATE -O2)
endif()
