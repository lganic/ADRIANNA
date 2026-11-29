#include "stash.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>

namespace stash {

// Nuts, flies, and drops are all somewhere in here, so that none of them are right up against a wall.
constexpr double SPAWN = 1.6;

constexpr double SHOW_TIME = 1;

constexpr double START_BUSY_TIME = 1;

// Each busy phase is a random length, from this much shorter than the busy time to this much longer.
// Otherwise it could count the steps, instead of waiting to be told it is time to fetch.
constexpr double BUSY_SPREAD = .25;

// It has found the nut if it finishes the fetch this close to it. Going to the middle gets this close
// about 8% of the time.
constexpr double FOUND_DISTANCE = .5;

// How the busy time follows along. Every JUDGE_TRIALS trials, if it found the nut in enough of them,
// it gets longer, and if it found it in too few, it gets shorter, so that it stays at the edge of
// what the memory can do, instead of getting stuck past it with nothing to learn from.
constexpr int JUDGE_TRIALS = 160;
constexpr double PASS_RATE = .75;
constexpr double FAIL_RATE = .4;
constexpr double BACK_OFF = .9;

// Flies wander about at random, tugged back towards standing still, and bounce off of the edge.
constexpr double FLY_PULL = .5;
constexpr double FLY_JITTER = .6;

constexpr double RECENT_RATE = .005; // Per trial.
constexpr double READOUT_RATE = 1e-3; // Per sample.

constexpr int SOLVE_EVERY = 500;

constexpr int STRIP_STEPS = 250;

static int to_steps(double seconds)
{
    return std::max(1, static_cast<int>(seconds / DT + .5));
}

static double distance(Point a, Point b)
{
    return std::hypot(a.x - b.x, a.y - b.y);
}

World::World() : phys_obj({0, 0}, {0, 0}, BOX_SIZE, ORGANISM_RADIUS) {}

StashOptions solo_options()
{
    StashOptions options;

    options.worlds = 1;

    // With one world, each update comes from one stretch of one life, which is much noisier. At 1e-3,
    // two seeds out of three never learned to fetch at all.
    options.brain.learning_rate = 3e-4f;

    // 6 s was tried as well, and was worse: with the trace, 3 s got to 108 to 190 steps in 3000 hours,
    // and 6 s to 67 to 109. See projects/stash_solo/README.md.
    options.fetch_time = 3;

    return options;
}

Stash::Stash(sim::Ui& ui, uint64_t seed, const StashOptions& options)
    : num_worlds(options.worlds),
      fetch_time(options.fetch_time),
      brain(INPUT_SIZE, OUTPUT_SIZE, options.worlds, options.brain, seed),
      busy_time(START_BUSY_TIME),
      rng(seed + 1),
      readout(2 * std::max(1, brain.units()), 2),
      bank(num_worlds),
      busy_graph(ui.add_history_graph({"How long it stays busy", "Seconds"})),
      miss_graph(ui.add_history_graph({"How far from the nut it finishes", "Distance"})),
      middle_graph(ui.add_history_graph({"How far off going to the middle would be", "Distance"})),
      readout_graph(ui.add_history_graph({"How far off the readout is, late in the busy phase", "Distance"})),
      cells_graph(ui.add_live_graph({"Memory cells of the world shown", "Cell", sim::Page::World, "Seconds ago", true,
                                     [](plotato::Graph& graph) { graph.set_bounds({-STRIP_STEPS * DT, 0, -2.5, 32}); }})),
      busy_field(ui.add_field({"Busy time (s)"})),
      round_field(ui.add_field({"Found in the last round (75% makes it longer)"})),
      passed_field(ui.add_field({"Rounds passed", sim::Page::World, "%.0f"})),
      best_field(ui.add_field({"Longest kept up with (steps)", sim::Page::World, "%.0f"})),
      found_field(ui.add_field({"Recently found"})),
      miss_field(ui.add_field({"Recent miss"})),
      middle_field(ui.add_field({"Miss from going to the middle"})),
      readout_field(ui.add_field({"Readout miss"})),
      fly_reward(ui.add_slider({"Fly reward", 0, 2, .3, .05})),
      fetch_reward(ui.add_slider({"Fetch reward", 0, 5, 1, .1})),
      wall_punish(ui.add_slider({"Wall punishment", 0, 20, 5, .5})),
      effort_punish(ui.add_slider({"Effort punishment", 0, 1, .1, .01})),
      busy_growth(ui.add_slider({"Busy time growth (% per pass)", 0, 20, 5, .5})),
      transplant_control(ui.add_slider({"Give the world shown other worlds' memories (pauses learning)", 0, 1, 0, 1}))
{
    for (int i = 0; i < num_worlds; i++) {
        World& world = worlds.emplace_back();

        // Partway through a fetch, so that the worlds aren't all in step with each other.
        world.phase = Phase::Fetch;
        world.steps_left = rng.randint(1, to_steps(fetch_time));
        world.nut = random_point();
        world.phys_obj.teleport(random_point());
    }
}

double Stash::time_step() const
{
    return DT;
}

void Stash::setup_world(plotato::Graph& graph)
{
    graph.equal_aspect_framing = true;
    graph.set_bounds({-BOX_SIZE * 1.2, BOX_SIZE * 1.2, -BOX_SIZE * 1.2, BOX_SIZE * 1.2});
}

Point Stash::random_point()
{
    return {rng.uniform(-SPAWN, SPAWN), rng.uniform(-SPAWN, SPAWN)};
}

void Stash::start_test(double busy_seconds)
{
    testing = true;
    busy_time = busy_seconds;
    next_condition = 0;
    test_results = {};

    // Trials already going were set up for whatever the busy time was before.
    for (World& world : worlds) {
        world.counted = false;
    }
}

// Make the input vector
// * Top, bottom, left, and right distance raycasts
// * Where it is
// * Its velocity
// * Where the nut is, but only while it is being shown
// * Where the fly is from here, but only while busy
// * Which phase it is in: shown, busy, fetching
void Stash::read_inputs(const World& world, std::vector<float>& inputs) const
{
    const RaycastDistances distances = world.phys_obj.raycast();
    const Point pos = world.phys_obj.pos;

    const bool show = world.phase == Phase::Show;
    const bool busy = world.phase == Phase::Busy;
    const bool fetch = world.phase == Phase::Fetch;

    const double input_vec[INPUT_SIZE] = {
        distances.top / (2 * BOX_SIZE),
        distances.bottom / (2 * BOX_SIZE),
        distances.left / (2 * BOX_SIZE),
        distances.right / (2 * BOX_SIZE),
        pos.x / BOX_SIZE,
        pos.y / BOX_SIZE,
        world.phys_obj.vel.x / VEL_SCALE,
        world.phys_obj.vel.y / VEL_SCALE,
        show ? world.nut.x / BOX_SIZE : 0.0,
        show ? world.nut.y / BOX_SIZE : 0.0,
        busy ? (world.fly.x - pos.x) / BOX_SIZE : 0.0,
        busy ? (world.fly.y - pos.y) / BOX_SIZE : 0.0,
        show ? 1.0 : 0.0,
        busy ? 1.0 : 0.0,
        fetch ? 1.0 : 0.0,
    };

    // An organism going very fast would otherwise feed itself bigger and bigger updates.
    for (double input : input_vec) {
        inputs.push_back(static_cast<float>(std::min(1.0, std::max(-1.0, input))));
    }
}

void Stash::step(double)
{
    const bool showing_transplants = transplant_control.value() > .5;

    brain.learning = !testing && !showing_transplants;

    std::vector<float> inputs;
    std::vector<float> scores;

    inputs.reserve(num_worlds * INPUT_SIZE);
    scores.reserve(num_worlds);

    for (const World& world : worlds) {
        read_inputs(world, inputs);
        scores.push_back(static_cast<float>(world.score));
    }

    const cdn::Tensor actions = brain.run(scores, cdn::Tensor({num_worlds, INPUT_SIZE}, std::move(inputs)));

    const int units = brain.units();
    std::vector<float> features(2 * std::max(1, units), 0);

    for (int i = 0; i < num_worlds; i++) {
        World& world = worlds[i];

        std::copy_n(actions.ptr() + i * OUTPUT_SIZE, OUTPUT_SIZE, world.output_vec.begin());

        const std::array<double, OUTPUT_SIZE>& output = world.output_vec;

        world.score = 0;

        // Held still while it is being shown the nut, so that it can't just point itself at it.
        if (world.phase != Phase::Show) {
            if (world.phys_obj.sim(output[0], output[1], output[2], output[3], DT)) {
                world.score -= wall_punish.value();
            }

            for (double thrust : output) {
                world.score -= std::max(0.0, thrust) * effort_punish.value();
            }
        }

        if (world.phase == Phase::Busy) {
            const double jitter = FLY_JITTER * std::sqrt(DT);

            world.fly_vel.x += -FLY_PULL * world.fly_vel.x * DT + rng.normal(0, jitter);
            world.fly_vel.y += -FLY_PULL * world.fly_vel.y * DT + rng.normal(0, jitter);

            world.fly.x += world.fly_vel.x * DT;
            world.fly.y += world.fly_vel.y * DT;

            if (std::abs(world.fly.x) > SPAWN) {
                world.fly.x = std::copysign(2 * SPAWN, world.fly.x) - world.fly.x;
                world.fly_vel.x = -world.fly_vel.x;
            }

            if (std::abs(world.fly.y) > SPAWN) {
                world.fly.y = std::copysign(2 * SPAWN, world.fly.y) - world.fly.y;
                world.fly_vel.y = -world.fly_vel.y;
            }

            world.score -= fly_reward.value() * distance(world.phys_obj.pos, world.fly);

            if (units > 0) {
                std::copy_n(brain.hidden() + i * units, units, features.begin());
                std::copy_n(brain.cells() + i * units, units, features.begin() + units);

                const double target[2] = {world.nut.x, world.nut.y};

                // Late in the busy phase is the hardest place for the nut to still be in there.
                if (readout.ready() && world.steps_left <= world.busy_steps / 4) {
                    double guess[2];
                    readout.predict(features.data(), guess);

                    recent_readout_error += READOUT_RATE * (distance({guess[0], guess[1]}, world.nut) - recent_readout_error);
                    readout_graph.add(distance({guess[0], guess[1]}, world.nut));
                }

                readout.add(features.data(), target);
            }
        }

        if (world.phase == Phase::Fetch) {
            world.score -= fetch_reward.value() * distance(world.phys_obj.pos, world.nut);
        }

        world.steps_left--;

        if (world.steps_left <= 0) {
            end_phase(i);
        }
    }

    if (units > 0 && ++steps_since_solve >= SOLVE_EVERY) {
        readout.solve();
        steps_since_solve = 0;
    }

    busy_graph.add(busy_time);

    record_strip();
}

void Stash::end_phase(int index)
{
    World& world = worlds[index];

    switch (world.phase) {
    case Phase::Show:
        world.phase = Phase::Busy;
        world.busy_steps = to_steps(busy_time * rng.uniform(1 - BUSY_SPREAD, 1 + BUSY_SPREAD));
        world.steps_left = world.busy_steps;
        world.fly = random_point();
        world.fly_vel = {0, 0};
        break;

    case Phase::Busy: {
        // Kept to one side until after any transplant, so that with only one world, the memory it
        // gets is the one from its trial before.
        Snapshot now;

        if (brain.has_memory()) {
            now = {true, brain.memory(index), world.nut};
        }

        world.transplanted = false;
        world.condition = testing ? static_cast<Condition>(next_condition++ % NUM_CONDITIONS) : Condition::Normal;

        if (world.condition == Condition::Wipe && brain.has_memory()) {
            brain.set_memory(index, std::vector<float>(2 * brain.units(), 0));
        }

        if (world.condition == Condition::Transplant || (!testing && index == 0 && !brain.learning)) {
            transplant(index);
        }

        if (now.valid) {
            bank[index] = std::move(now);
        }

        // Wherever it ended up chasing the fly, and however fast, says nothing about the nut now.
        world.phys_obj.teleport(random_point());

        world.phase = Phase::Fetch;
        world.steps_left = to_steps(fetch_time);
        break;
    }

    case Phase::Fetch:
        finish_trial(world);

        world.nut = random_point();
        world.phys_obj.teleport(world.phys_obj.pos);
        world.counted = true;

        world.phase = Phase::Show;
        world.steps_left = to_steps(SHOW_TIME);
        break;
    }
}

void Stash::transplant(int index)
{
    if (!brain.has_memory()) {
        return;
    }

    // On its own, the only other memory there is is its own, from the trial before, with that trial's nut.
    if (num_worlds == 1) {
        if (bank[index].valid) {
            brain.set_memory(index, bank[index].memory);

            worlds[index].transplanted = true;
            worlds[index].donor_nut = bank[index].nut;
        }

        return;
    }

    for (int tries = 0; tries < 4 * num_worlds; tries++) {
        const int donor = rng.randint(0, num_worlds - 1);

        if (donor != index && bank[donor].valid) {
            brain.set_memory(index, bank[donor].memory);

            worlds[index].transplanted = true;
            worlds[index].donor_nut = bank[donor].nut;
            return;
        }
    }
}

void Stash::finish_trial(World& world)
{
    if (!world.counted) {
        return;
    }

    const double miss = distance(world.phys_obj.pos, world.nut);
    const bool found = miss < FOUND_DISTANCE;

    if (testing) {
        ConditionResults& results = test_results[static_cast<int>(world.condition)];

        results.trials++;
        results.found += found;
        results.miss += miss;

        if (world.transplanted) {
            const double miss_donor = distance(world.phys_obj.pos, world.donor_nut);

            results.found_donor += miss_donor < FOUND_DISTANCE;
            results.miss_donor += miss_donor;
            results.nearer_donor += miss_donor < miss;
        }

        return;
    }

    if (world.transplanted) {
        return; // Not its own memory, so it says nothing about how good its memory is.
    }

    trials++;

    const double middle_miss = std::hypot(world.nut.x, world.nut.y);

    recent_found += RECENT_RATE * ((found ? 1.0 : 0.0) - recent_found);
    recent_miss += RECENT_RATE * (miss - recent_miss);
    recent_middle_miss += RECENT_RATE * (middle_miss - recent_middle_miss);

    miss_graph.add(miss);
    middle_graph.add(middle_miss);

    if (brain.learning) {
        judge(found);
    }
}

void Stash::judge(bool found)
{
    judged++;
    judged_found += found;

    if (judged < JUDGE_TRIALS) {
        return;
    }

    const double rate = static_cast<double>(judged_found) / judged;

    last_round = rate;

    if (rate >= PASS_RATE) {
        rounds_passed++;
        best_busy_steps = std::max(best_busy_steps, to_steps(busy_time));
        busy_time *= 1 + busy_growth.value() / 100;
    } else if (rate < FAIL_RATE) {
        busy_time = std::max(START_BUSY_TIME, busy_time * BACK_OFF);
    }

    judged = 0;
    judged_found = 0;
}

void Stash::record_strip()
{
    if (!brain.has_memory()) {
        return;
    }

    const int units = brain.units();

    strip.emplace_back(brain.cells(), brain.cells() + units);
    strip_phases.push_back(worlds.front().phase);

    while (static_cast<int>(strip.size()) > STRIP_STEPS) {
        strip.pop_front();
        strip_phases.pop_front();
    }
}

void Stash::draw(plotato::Graph& graph)
{
    constexpr double box = BOX_SIZE;

    const World& world = worlds.front();

    plotato::PlotStyle wall_style;
    wall_style.line_color = plotato::Color(0, 0, 255);

    plotato::PlotStyle thrust_style;
    thrust_style.line_color = plotato::Color(255, 0, 0);

    plotato::ShapeStyle organism_style;
    organism_style.fill = plotato::Color(0, 200, 0);
    organism_style.outline = organism_style.fill;

    const plotato::Color nut_color(140, 85, 30);

    // Solid while it is being shown. After that it is still drawn, faintly, so that it is easy to see
    // whether the organism goes to the right place, but the organism can't see it.
    plotato::ShapeStyle nut_style;
    nut_style.outline = nut_color;
    nut_style.fill = world.phase == Phase::Show ? nut_color : plotato::Color(140, 85, 30, 40);

    const double x = world.phys_obj.pos.x;
    const double y = world.phys_obj.pos.y;

    graph.plot({-box, -box, box, box, -box}, {-box, box, box, -box, -box}, wall_style);

    graph.circle(world.nut.x, world.nut.y, .12, nut_style);

    if (world.transplanted) {
        plotato::ShapeStyle donor_style;
        donor_style.fill = plotato::Color(150, 0, 200);
        donor_style.outline = donor_style.fill;

        graph.circle(world.donor_nut.x, world.donor_nut.y, .12, donor_style);
    }

    // Where the readout says the memory has the nut.
    if (readout.ready() && brain.has_memory()) {
        const int units = brain.units();

        std::vector<float> features(2 * units);
        std::copy_n(brain.hidden(), units, features.begin());
        std::copy_n(brain.cells(), units, features.begin() + units);

        double guess[2];
        readout.predict(features.data(), guess);

        plotato::ShapeStyle ghost_style;
        ghost_style.fill = plotato::Color(255, 150, 0, 90);
        ghost_style.outline = plotato::Color(255, 150, 0);
        ghost_style.outline_width = 1;

        graph.circle(guess[0], guess[1], .16, ghost_style);
    }

    if (world.phase == Phase::Busy) {
        plotato::ShapeStyle fly_style;
        fly_style.fill = plotato::Color(0, 0, 0);
        fly_style.outline = fly_style.fill;

        graph.circle(world.fly.x, world.fly.y, .06, fly_style);
    }

    graph.circle(x, y, ORGANISM_RADIUS, organism_style);

    // Clamped, so these show what the thrusters really did.
    const double up = std::max(0.0, world.output_vec[0]);
    const double down = std::max(0.0, world.output_vec[1]);
    const double left = std::max(0.0, world.output_vec[2]);
    const double right = std::max(0.0, world.output_vec[3]);

    // Thrusters go on last, so that they show up on top of the organism.
    if (world.phase != Phase::Show) {
        graph.plot({x, x}, {y, y + up}, thrust_style);
        graph.plot({x, x}, {y, y - down}, thrust_style);
        graph.plot({x, x - left}, {y, y}, thrust_style);
        graph.plot({x, x + right}, {y, y}, thrust_style);
    }

    // Each cell is a line, which goes flat when it holds on to something. The dots along the bottom
    // are the phases: brown for being shown the nut, black for busy, and green for fetching.
    if (!strip.empty()) {
        plotato::Graph& cells = cells_graph.graph();

        const int units = brain.units();
        const int steps = static_cast<int>(strip.size());

        std::vector<double> times(steps);

        for (int s = 0; s < steps; s++) {
            times[s] = (s - steps + 1) * DT;
        }

        plotato::PlotStyle cell_style;
        cell_style.line_width = 1;
        cell_style.line_color = plotato::Color(40, 40, 160);

        for (int j = 0; j < units; j++) {
            std::vector<double> values(steps);

            for (int s = 0; s < steps; s++) {
                values[s] = j + .45 * std::tanh(strip[s][j]);
            }

            cells.plot(times, values, cell_style);
        }

        const plotato::Color phase_colors[] = {nut_color, plotato::Color(0, 0, 0), plotato::Color(0, 170, 0)};

        for (int p = 0; p < 3; p++) {
            std::vector<double> xs;
            std::vector<double> ys;

            for (int s = 0; s < steps; s++) {
                if (static_cast<int>(strip_phases[s]) == p) {
                    xs.push_back(times[s]);
                    ys.push_back(-1.5);
                }
            }

            if (!xs.empty()) {
                plotato::MarkerStyle marker;
                marker.fill = phase_colors[p];
                marker.outline = phase_colors[p];
                marker.size = 3;

                cells.scatter(xs, ys, marker);
            }
        }
    }

    busy_field.set(busy_time);
    round_field.set(last_round);
    passed_field.set(rounds_passed);
    best_field.set(best_busy_steps);
    found_field.set(recent_found);
    miss_field.set(recent_miss);
    middle_field.set(recent_middle_miss);
    readout_field.set(recent_readout_error);
}

}

std::unique_ptr<sim::Project> sim::create_project(sim::Ui& ui, uint64_t seed)
{
#ifdef STASH_SOLO
    return std::make_unique<stash::Stash>(ui, seed, stash::solo_options());
#else
    return std::make_unique<stash::Stash>(ui, seed);
#endif
}
