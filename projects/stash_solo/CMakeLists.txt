# stash, with one organism in one world, learning from its one life. The same code as stash, built
# with STASH_SOLO, which picks stash::solo_options(). Experiments use stash_headless --solo.
evodev_add_project(stash_solo
    TITLE "Stash, solo: one organism, one world, one life"
    SEED 125
    SOURCES
        ../stash/stash.cpp
        ../stash/brain.cpp
        ../stash/readout.cpp
        ../stash/physics.cpp
    LIBRARIES
        box2d
)

target_compile_definitions(stash_solo_sim PRIVATE STASH_SOLO)
target_include_directories(stash_solo_sim PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../stash)
