#ifndef STASH_HPP
#define STASH_HPP

#include "brain.hpp"
#include "physics.hpp"
#include "readout.hpp"

#include <sim/project.hpp>

#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace stash {

constexpr double BOX_SIZE = 2;
constexpr double ORGANISM_RADIUS = .2;

constexpr double DT = 0.2;

constexpr double VEL_SCALE = 5;

constexpr int INPUT_SIZE = 15;
constexpr int OUTPUT_SIZE = 4;

// How many copies of the world get simulated, unless told otherwise. All of them train the one brain,
// each with a memory of its own, and the first one is what goes on screen. With just one, it is one
// organism learning from its one life, the same as an animal would.
constexpr int DEFAULT_WORLDS = 16;

struct StashOptions {
    BrainOptions brain;
    int worlds = DEFAULT_WORLDS;
    double fetch_time = 3; // Seconds from the drop to when it gets judged on how close it is to the nut.
};

// One organism, in one world, learning from nothing but its one life. See projects/stash_solo.
StashOptions solo_options();

enum class Phase { Show, Busy, Fetch };

// What happens to the memory at the teleport, in a test.
enum class Condition { Normal, Wipe, Transplant };

constexpr int NUM_CONDITIONS = 3;

struct World {
    World();

    PhysicsObject phys_obj;

    Phase phase = Phase::Fetch;
    int steps_left = 1; // After this one, before the phase ends.
    int busy_steps = 0; // How long the busy phase of this trial is.

    Point nut;
    Point fly;
    Point fly_vel;

    bool counted = false; // The first trial starts halfway through, so it doesn't count.
    Condition condition = Condition::Normal;

    bool transplanted = false;
    Point donor_nut; // Where the nut was in the memory it got, if it got someone else's, or its own from an earlier trial.

    std::array<double, OUTPUT_SIZE> output_vec{}; // What the brain asked for on the last step. Up, down, left, right.
    double score = 0;
};

// A memory, as it was at a teleport, along with where the nut really was.
struct Snapshot {
    bool valid = false;
    std::vector<float> memory;
    Point nut;
};

// How the trials of one condition went, in a test.
struct ConditionResults {
    int trials = 0;
    int found = 0; // Finished close enough to the nut.
    double miss = 0; // Total of how far from the nut it finished.

    // For transplants, the same but for the nut in the memory it got.
    int found_donor = 0;
    double miss_donor = 0;
    int nearer_donor = 0; // Finished closer to the donor's nut than to its own.
};

// An organism gets shown where a nut is, while it is held still. Then the nut is hidden, and a fly
// buzzes around that it gets paid to stay close to. Then it gets dropped somewhere at random, and has
// to go and get the nut. Holding still means it can't point itself at the nut, the fly means it can't
// sit and wait by it, and the drop means that wherever it was, and however it was moving, says
// nothing about where the nut is. So the only place left to keep the nut is in its LSTM.
//
// How long it has to stay busy for grows while it keeps finding the nut, to find out how long it can
// hold on to it. The tests then show that the nut really is in the LSTM: wiping it should make the
// organism no better than guessing the middle, and swapping in another world's memory should send it
// to that world's nut instead. With only one world, it gets its own memory from the trial before,
// which should send it to the nut from then.
class Stash : public sim::Project {
public:
    Stash(sim::Ui& ui, uint64_t seed, const StashOptions& options = StashOptions());

    double time_step() const override;
    void setup_world(plotato::Graph& graph) override;

    void step(double t) override;
    void draw(plotato::Graph& world) override;

    // Stops learning, holds the busy time where it is told, and gives each trial from then on one of the
    // conditions in turn. Results go in to test_results.
    void start_test(double busy_seconds);

    std::array<ConditionResults, NUM_CONDITIONS> test_results{};

    const int num_worlds;
    const double fetch_time;

    std::deque<World> worlds; // A deque, since physics objects can't move.

    Brain brain;

    double busy_time; // How long the busy phase lasts at the moment, on average, in seconds.
    int best_busy_steps = 0; // The longest that it has kept up with, in steps.

    // Averages over recent trials.
    double recent_found = 0;
    double recent_miss = 0;
    double recent_middle_miss = 0; // How far off it would have been by just going to the middle.
    double recent_readout_error = 0; // How far from the nut the readout puts it, late in the busy phase.
    long long trials = 0;

private:
    void read_inputs(const World& world, std::vector<float>& inputs) const;
    void end_phase(int index);
    void finish_trial(World& world);
    void judge(bool found);
    void transplant(int index);
    void record_strip();

    Point random_point();

    cdn::Rng rng;

    Readout readout;
    int steps_since_solve = 0;

    std::vector<Snapshot> bank; // The memory of each world at its last teleport.

    bool testing = false;
    int next_condition = 0;

    int judged = 0;
    int judged_found = 0;
    double last_round = 0; // How many it found in the last round that got judged.
    int rounds_passed = 0;

    // The cells of the world on screen, for the last while.
    std::deque<std::vector<float>> strip;
    std::deque<Phase> strip_phases;

    sim::HistoryGraph busy_graph;
    sim::HistoryGraph miss_graph;
    sim::HistoryGraph middle_graph;
    sim::HistoryGraph readout_graph;
    sim::LiveGraph cells_graph;

    sim::Field busy_field;
    sim::Field round_field;
    sim::Field passed_field;
    sim::Field best_field;
    sim::Field found_field;
    sim::Field miss_field;
    sim::Field middle_field;
    sim::Field readout_field;

    sim::Control fly_reward;
    sim::Control fetch_reward;
    sim::Control wall_punish;
    sim::Control effort_punish;
    sim::Control busy_growth;
    sim::Control transplant_control;
};

}

#endif // STASH_HPP
