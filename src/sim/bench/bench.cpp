// Runs a project flat out with no GUI, to time step() on its own:
//
//   cmake --build --preset msys2-ucrt64 --target chase_target_bench
//   ./build/chase_target_bench.exe [steps] [seed]
//
// Prints how fast it went, and the total of every history graph. Those totals only stay the same
// between two builds if the simulation did exactly the same thing in both, which is how to tell a
// change that only made it faster from one that also changed what it does.

#include <sim/project.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

int main(int argc, char* argv[])
{
    const uint64_t steps = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000000;
    const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : EVODEV_SEED;

    sim::Ui ui;

    const std::unique_ptr<sim::Project> project = sim::create_project(ui, seed);

    const double time_step = project->time_step();

    double t = 0;

    const auto start = std::chrono::steady_clock::now();

    for (uint64_t step = 0; step < steps; step++) {
        t += time_step;

        project->step(t);
    }

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    std::printf("%llu steps in %.3f s: %.0f steps/s, %.0fx real time\n",
                static_cast<unsigned long long>(steps), seconds, steps / seconds, t / seconds);

    for (const sim::HistoryGraphState& graph : ui.history_graphs) {
        std::printf("  %-40s %.17g\n", graph.options.title.c_str(), graph.sum);
    }

    return 0;
}
