// Runs stash with no window, for experiments, and prints what happened as CSV.
//
//   stash_headless --seed 1 --hours 20 --report 30 --trace 1 --test 600
//
// --seed N           Which run. Default 1.
// --hours H          How long to train for, in simulated hours. Default 10.
// --report M         Print a row every M simulated minutes. Default 30.
// --solo             Start from stash_solo's settings: one world and a learning rate of 3e-4.
//                    Anything else given still changes them.
// --fetch S          How long the fetch lasts, in seconds. Default 3.
// --worlds N         How many worlds train the brain at once. Default 16. With 1, the swap test gives
//                    it its own memory from the trial before, instead of another world's.
// --memory 0|1       0 swaps the LSTM for a dense layer of the same size. Default 1.
// --trace 0|1        Whether learning reaches back past each stretch. Default 1.
// --freeze-memory 1  Keep the LSTM at its random starting weights, and only learn what comes after it.
// --lr X             Learning rate. Default 1e-3.
// --stretch N        Steps of backprop in each update. Default 32.
// --set "label=v"    Set a slider before starting. The label only has to be part of the slider's
//                    label, as long as it only matches one.
// --test N           After training, stop learning and run trials until each condition has had N:
//                    the memory left alone, wiped at the drop, and swapped for another world's.
// --test-busy S      How long the busy phase lasts in the test, in seconds. Default: the longest
//                    that it kept up with in training, or where it got to if it never kept up.
// --snapshot P       After training, carry on until the world shown is halfway through being busy,
//                    and save what the window would show then as P_world.png and P_cells.png.
//                    Needs GTK, but no window.
//
// Every row is the averages over recent trials. The test prints one line per condition at the end.

#include "stash.hpp"

#include <sim/ui.hpp>

#include <gtk/gtk.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace stash;

namespace {

std::string lower(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool set_slider(sim::Ui& ui, const std::string& setting)
{
    const std::size_t equals = setting.rfind('=');

    if (equals == std::string::npos) {
        std::fprintf(stderr, "--set needs label=value, not %s\n", setting.c_str());
        return false;
    }

    const std::string label = lower(setting.substr(0, equals));
    const double value = std::atof(setting.c_str() + equals + 1);

    sim::ControlState* found = nullptr;

    for (sim::ControlState& control : ui.controls) {
        if (lower(control.options.label).find(label) != std::string::npos) {
            if (found) {
                std::fprintf(stderr, "%s matches more than one slider\n", label.c_str());
                return false;
            }

            found = &control;
        }
    }

    if (!found) {
        std::fprintf(stderr, "no slider matches %s\n", label.c_str());
        return false;
    }

    found->value.store(value);
    return true;
}

}

int main(int argc, char* argv[])
{
    uint64_t seed = 1;
    double hours = 10;
    double report_minutes = 30;
    int test_trials = 0;
    double test_busy = -1;
    std::string snapshot;

    StashOptions options;
    std::vector<std::string> settings;

    // First, so that the rest can change what it sets, whatever order they come in.
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--solo") {
            options = solo_options();
        }
    }

    for (int i = 1; i < argc; i++) {
        const std::string flag = argv[i];

        if (flag == "--solo") {
            continue;
        }

        if (i + 1 >= argc) {
            std::fprintf(stderr, "%s needs a value\n", flag.c_str());
            return 2;
        }

        const char* value = argv[++i];

        if (flag == "--seed") {
            seed = std::strtoull(value, nullptr, 10);
        } else if (flag == "--hours") {
            hours = std::atof(value);
        } else if (flag == "--report") {
            report_minutes = std::atof(value);
        } else if (flag == "--worlds") {
            options.worlds = std::atoi(value);
        } else if (flag == "--fetch") {
            options.fetch_time = std::atof(value);
        } else if (flag == "--memory") {
            options.brain.memory = std::atoi(value) != 0;
        } else if (flag == "--freeze-memory") {
            options.brain.freeze_memory = std::atoi(value) != 0;
        } else if (flag == "--trace") {
            options.brain.trace = std::atoi(value) != 0;
        } else if (flag == "--lr") {
            options.brain.learning_rate = static_cast<float>(std::atof(value));
        } else if (flag == "--stretch") {
            options.brain.stretch_steps = std::atoi(value);
        } else if (flag == "--set") {
            settings.push_back(value);
        } else if (flag == "--test") {
            test_trials = std::atoi(value);
        } else if (flag == "--snapshot") {
            snapshot = value;
        } else if (flag == "--test-busy") {
            test_busy = std::atof(value);
        } else {
            std::fprintf(stderr, "unknown flag %s\n", flag.c_str());
            return 2;
        }
    }

    sim::Ui ui;
    Stash stash(ui, seed, options);

    if (!snapshot.empty()) {
        gtk_init(nullptr, nullptr);
        ui.create_buffers();

        stash.setup_world(*ui.world_buffer);

        for (sim::LiveGraphState& graph : ui.live_graphs) {
            if (graph.options.setup) {
                graph.options.setup(*graph.buffer);
            }
        }
    }

    for (const std::string& setting : settings) {
        if (!set_slider(ui, setting)) {
            return 2;
        }
    }

    const long long steps = static_cast<long long>(hours * 3600 / DT);
    const long long report_steps = std::max(1LL, static_cast<long long>(report_minutes * 60 / DT));

    std::printf("hours,busy_s,busy_steps,best_steps,found,miss,middle_miss,readout_miss,trace_norm,trials,steps_per_s\n");

    const auto start = std::chrono::steady_clock::now();
    auto last = start;

    double t = 0;

    for (long long step = 0; step < steps; step++) {
        t += DT;
        stash.step(t);

        if ((step + 1) % report_steps == 0) {
            const auto now = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(now - last).count();
            last = now;

            std::printf("%.2f,%.2f,%.0f,%d,%.3f,%.3f,%.3f,%.3f,%.4g,%lld,%.0f\n", t / 3600, stash.busy_time,
                        stash.busy_time / DT, stash.best_busy_steps, stash.recent_found, stash.recent_miss,
                        stash.recent_middle_miss, stash.recent_readout_error, stash.brain.trace_norm(), stash.trials,
                        report_steps / seconds);
            std::fflush(stdout);
        }
    }

    if (!snapshot.empty()) {
        // The busy phase is the interesting part: the nut is hidden, and the readout should still have it.
        for (int tries = 0; tries < 100000; tries++) {
            const World& shown = stash.worlds.front();

            if (shown.phase == Phase::Busy && shown.steps_left == shown.busy_steps / 2) {
                break;
            }

            t += DT;
            stash.step(t);
        }

        stash.draw(*ui.world_buffer);

        ui.world_buffer->export_image(snapshot + "_world.png", 700, 700);
        ui.live_graphs.front().buffer->export_image(snapshot + "_cells.png", 900, 700);
    }

    if (test_trials > 0) {
        if (test_busy < 0) {
            test_busy = stash.best_busy_steps > 0 ? stash.best_busy_steps * DT : stash.busy_time;
        }

        stash.start_test(test_busy);

        auto enough = [&] {
            for (const ConditionResults& results : stash.test_results) {
                if (results.trials < test_trials) {
                    return false;
                }
            }

            return true;
        };

        while (!enough()) {
            t += DT;
            stash.step(t);
        }

        const char* names[NUM_CONDITIONS] = {"normal", "wiped", "transplanted"};

        std::printf("\ntest at busy %.2f s (%.0f steps)\n", test_busy, test_busy / DT);
        std::printf("condition,trials,found,miss,found_donor,miss_donor,nearer_donor\n");

        for (int c = 0; c < NUM_CONDITIONS; c++) {
            const ConditionResults& r = stash.test_results[c];
            const double n = std::max(1, r.trials);

            std::printf("%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n", names[c], r.trials, r.found / n, r.miss / n, r.found_donor / n,
                        r.miss_donor / n, r.nearer_donor / n);
        }
    }

    return 0;
}
