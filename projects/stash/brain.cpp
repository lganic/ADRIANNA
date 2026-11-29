#include "brain.hpp"

#include <codeepneat/layers.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace stash {

constexpr int MEMORY_UNITS = 32;
constexpr int MIX_UNITS = 64;

constexpr float GAMMA = .98f;

constexpr float VALUE_WEIGHT = .5f;
constexpr float ENTROPY_WEIGHT = 1e-3f;
constexpr float MAX_GRAD_NORM = 1;

// The same as memory_chase. Values come out about 50 times bigger than scores otherwise.
constexpr float SCORE_SCALE = .1f;

constexpr float MIN_LOG_STD = -2;
constexpr float MAX_LOG_STD = 1;

static cdn::NetworkGraph build_graph(int num_inputs, int num_outputs, bool memory)
{
    cdn::HyperparamValues first;
    first.set_int("units", MEMORY_UNITS);

    cdn::HyperparamValues mix;
    mix.set_int("units", MIX_UNITS);
    mix.set_choice("activation", "tanh");

    cdn::NetworkGraph graph;

    const int input = graph.add_input("state", {num_inputs});

    // Without memory, a dense layer of the same size goes where the LSTM would, so that the only
    // difference is being able to remember.
    if (!memory) {
        first.set_choice("activation", "tanh");
    }

    const int before = graph.add_layer("memory", memory ? "lstm" : "dense", first, {input});

    // The memory has to be combined with where it is now, to work out which way the nut is.
    const int body = graph.add_layer("mix", "dense", mix, {input, before});

    // Small starting weights, so that it starts out with no opinion on what to do.
    graph.add_output("mean", body, num_outputs, "linear", .1f);
    graph.add_output("log_std", body, num_outputs, "linear", .1f);
    graph.add_output("value", body, 1);

    return graph;
}

Brain::Brain(int num_inputs, int num_outputs, int num_worlds, const BrainOptions& options, uint64_t seed)
    : options(options),
      num_worlds(num_worlds),
      rng(seed),
      net(build_graph(num_inputs, num_outputs, options.memory), cdn::BuildOptions(), seed),
      optimizer(cdn::make_optimizer("adam", net.named_parameters(), options.learning_rate)),
      mean_head(net.output_index("mean")),
      log_std_head(net.output_index("log_std")),
      value_head(net.output_index("value"))
{
    if (options.memory && options.freeze_memory) {
        net.set_trainable("memory.", false);
    }

    if (options.memory && options.trace && !options.freeze_memory) {
        trace = std::make_unique<sim::CellTrace>(net, "memory");
    }

    net.reset_state(num_worlds);
    start_stretch();
}

int Brain::units() const
{
    return options.memory ? MEMORY_UNITS : 0;
}

void Brain::start_stretch()
{
    net.detach_state();

    if (trace) {
        trace->start_stretch();
    }
}

void Brain::clear_stretch()
{
    log_probs.clear();
    values.clear();
    entropies.clear();
    rewards.clear();
}

cdn::Tensor Brain::run(const std::vector<float>& scores, const cdn::Tensor& states)
{
    if (!learning) {
        if (was_learning) {
            clear_stretch();
            acted = false;
            was_learning = false;
        }

        cdn::NoGradGuard no_grad;

        const std::vector<cdn::Tensor> outputs = net.forward(std::vector<cdn::Tensor>{states});

        const cdn::Tensor& mean = outputs[mean_head];
        const cdn::Tensor std_dev = cdn::exp(cdn::clamp(outputs[log_std_head], MIN_LOG_STD, MAX_LOG_STD));

        return mean + std_dev * cdn::Tensor::randn(mean.shape(), rng);
    }

    if (!was_learning) {
        // What happened while it wasn't learning can't be learned from, since none of it is in the graph.
        if (trace) {
            trace->reset();
        }

        start_stretch();
        was_learning = true;
    }

    if (acted) {
        for (float score : scores) {
            rewards.push_back(score * SCORE_SCALE);
        }
    }

    if (static_cast<int>(values.size()) == options.stretch_steps) {
        learn(states);
    }

    const std::vector<cdn::Tensor> outputs = net.forward(std::vector<cdn::Tensor>{states});

    if (trace) {
        trace->step();
    }

    const cdn::Tensor& mean = outputs[mean_head];
    const cdn::Tensor log_std = cdn::clamp(outputs[log_std_head], MIN_LOG_STD, MAX_LOG_STD);
    const cdn::Tensor std_dev = cdn::exp(log_std);

    // Detached, since the actions are something that happened, rather than something to differentiate through.
    const cdn::Tensor action = (mean + std_dev * cdn::Tensor::randn(mean.shape(), rng)).detach();

    // Log probability of that action. The constant in it is left out, since it has no gradient.
    const cdn::Tensor z = (action - mean) / std_dev;

    log_probs.push_back(cdn::sum(-.5f * cdn::square(z) - log_std, 1));
    entropies.push_back(cdn::sum(log_std, 1));
    values.push_back(cdn::reshape(outputs[value_head], {num_worlds}));

    acted = true;

    return action;
}

void Brain::learn(const cdn::Tensor& next_states)
{
    // What the state after the stretch is worth. The memory is put back afterwards, since this
    // step is about to go through the network again for real.
    std::vector<float> running(num_worlds);

    {
        cdn::NoGradGuard no_grad;

        const std::vector<cdn::NamedTensor> saved = net.get_state();
        const std::vector<cdn::Tensor> outputs = net.forward(std::vector<cdn::Tensor>{next_states});

        for (int world = 0; world < num_worlds; world++) {
            running[world] = outputs[value_head].data()[world];
        }

        net.set_state(saved);
    }

    const int steps = static_cast<int>(values.size());

    std::vector<float> returns(rewards.size());

    for (int step = steps - 1; step >= 0; step--) {
        for (int world = 0; world < num_worlds; world++) {
            const std::size_t index = static_cast<std::size_t>(step) * num_worlds + world;

            running[world] = rewards[index] + GAMMA * running[world];
            returns[index] = running[world];
        }
    }

    const cdn::Tensor target({steps * num_worlds}, std::move(returns));

    const cdn::Tensor value = cdn::concat(values, 0);
    const cdn::Tensor advantage = target - value.detach();

    const cdn::Tensor policy_loss = -cdn::mean(cdn::concat(log_probs, 0) * advantage);
    const cdn::Tensor value_loss = cdn::mean(cdn::square(target - value));
    const cdn::Tensor entropy = cdn::mean(cdn::concat(entropies, 0));

    cdn::Tensor loss = policy_loss + value_loss * VALUE_WEIGHT - entropy * ENTROPY_WEIGHT;

    optimizer->zero_grad();
    loss.backward();

    if (trace) {
        trace->add_gradients();
    }

    cdn::clip_grad_norm(net.parameters(), MAX_GRAD_NORM);
    optimizer->step();

    clear_stretch();

    // Otherwise the next stretch would hold on to this entire graph.
    start_stretch();
}

std::vector<float> Brain::memory(int world) const
{
    std::vector<float> out;

    if (!options.memory) {
        return out;
    }

    for (const cdn::NamedTensor& part : net.get_state()) {
        const float* row = part.tensor.ptr() + static_cast<std::size_t>(world) * MEMORY_UNITS;
        out.insert(out.end(), row, row + MEMORY_UNITS);
    }

    return out;
}

void Brain::set_memory(int world, const std::vector<float>& memory)
{
    if (!options.memory) {
        return;
    }

    if (learning) {
        throw std::logic_error("Brain::set_memory: only while it isn't learning");
    }

    std::vector<cdn::NamedTensor> state = net.get_state();

    if (memory.size() != state.size() * MEMORY_UNITS) {
        throw std::invalid_argument("Brain::set_memory: wrong size");
    }

    for (std::size_t part = 0; part < state.size(); part++) {
        cdn::Tensor changed = state[part].tensor.detach();

        std::copy_n(memory.begin() + static_cast<std::ptrdiff_t>(part * MEMORY_UNITS), MEMORY_UNITS,
                    changed.ptr() + static_cast<std::size_t>(world) * MEMORY_UNITS);

        state[part].tensor = changed;
    }

    net.set_state(state);
}

const float* Brain::cells() const
{
    if (!options.memory) {
        return nullptr;
    }

    return dynamic_cast<const cdn::LSTMLayer*>(net.layer("memory"))->cell().ptr();
}

const float* Brain::hidden() const
{
    if (!options.memory) {
        return nullptr;
    }

    return dynamic_cast<const cdn::LSTMLayer*>(net.layer("memory"))->hidden().ptr();
}

}
