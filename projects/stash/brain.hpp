#ifndef STASH_BRAIN_HPP
#define STASH_BRAIN_HPP

#include <sim/cell_trace.hpp>

#include <codeepneat/network.hpp>
#include <codeepneat/optim.hpp>
#include <codeepneat/rng.hpp>
#include <codeepneat/tensor.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace stash {

struct BrainOptions {
    bool memory = true; // Without it, there is no LSTM, which is what shows what can be done with no memory at all.
    bool trace = true; // Whether learning reaches back past each stretch. See sim::CellTrace.

    // Leave the LSTM with the random weights it started with, and only learn what comes after it. A
    // random LSTM holds on to recent inputs for a while all by itself, so this is what shows whether
    // the memory was learned, or was there all along.
    bool freeze_memory = false;
    // 3e-4 learns too, but took about half as long again before it kept up with anything longer than 1 s.
    float learning_rate = 1e-3f;
    int stretch_steps = 32; // How far back backprop reaches, and how many steps go in to each update.
};

// memory_chase's MemoryOrganism, with sim::CellTrace on its LSTM, so that it can learn to hold on to
// something for longer than the stretches it learns from.
//
// It can also have its memory read and written, one world at a time, which is how the tests show
// that the nut is in the LSTM, and not somewhere in the world. That only works while it isn't
// learning, since a stretch can't have its memory changed halfway through.
class Brain {
public:
    Brain(int num_inputs, int num_outputs, int num_worlds, const BrainOptions& options, uint64_t seed);

    // Takes the score each world got for the last action, and the states as [num_worlds, num_inputs].
    // Returns the actions as [num_worlds, num_outputs].
    cdn::Tensor run(const std::vector<float>& scores, const cdn::Tensor& states);

    // Switching it off throws away the stretch so far. Switching it back on starts a new one.
    bool learning = true;

    bool has_memory() const { return options.memory; }
    int units() const;

    // The hidden state, then the cell state, of one world.
    std::vector<float> memory(int world) const;
    void set_memory(int world, const std::vector<float>& memory);

    // The cell state of every world, [num_worlds, units].
    const float* cells() const;
    const float* hidden() const;

    // How big the gradient was that came from before the last stretch.
    float trace_norm() const { return trace ? trace->last_norm() : 0; }

private:
    void learn(const cdn::Tensor& next_states);
    void start_stretch();
    void clear_stretch();

    BrainOptions options;
    int num_worlds;

    cdn::Rng rng;

    cdn::Network net;
    std::unique_ptr<cdn::Optimizer> optimizer;
    std::unique_ptr<sim::CellTrace> trace;

    int mean_head;
    int log_std_head;
    int value_head;

    bool acted = false; // Whether the scores coming in are for an action of ours yet.
    bool was_learning = true;

    // The stretch so far. One entry per step, where each one has a value for every world.
    std::vector<cdn::Tensor> log_probs;
    std::vector<cdn::Tensor> values;
    std::vector<cdn::Tensor> entropies;
    std::vector<float> rewards; // [steps * num_worlds]
};

}

#endif // STASH_BRAIN_HPP
