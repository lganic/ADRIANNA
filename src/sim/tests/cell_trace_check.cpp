// Checks sim::CellTrace two ways:
//
//   cmake --build --preset msys2-ucrt64 --target cell_trace_check
//   ./build/cell_trace_check.exe grad
//   ./build/cell_trace_check.exe recall [--trace 0|1] [--seed N] [--steps N] [--stretch N] [--delay N] [--fixed 0|1]
//
// grad    Compares the gradient that truncated backprop plus the trace gives with the gradient of
//         backprop all the way back to the start, on a small LSTM. Wherever the trace is meant to be
//         exact, they have to agree. Elsewhere, it says how close it gets.
//
// recall  Learns, with the same actor-critic as memory_chase, to say what sign it was shown a while
//         ago, with noise in between. How long ago grows every time it gets good at it, so where
//         that stops is how far back it can remember, and shrinks again if it loses track. With
//         --fixed 1, it stays at --delay, which past the stretch length leaves truncated backprop
//         with no way at all to link the recall to the cue. Every row is one report, as CSV.

#include <sim/cell_trace.hpp>

#include <codeepneat/network.hpp>
#include <codeepneat/optim.hpp>
#include <codeepneat/rng.hpp>
#include <codeepneat/tensor.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// ---- grad ----

constexpr int GRAD_BATCH = 3;
constexpr int GRAD_INPUTS = 4;
constexpr int GRAD_UNITS = 5;

std::unique_ptr<cdn::Network> small_network(uint64_t seed)
{
    cdn::HyperparamValues memory;
    memory.set_int("units", GRAD_UNITS);

    cdn::NetworkGraph graph;

    const int input = graph.add_input("x", {GRAD_INPUTS});
    const int lstm = graph.add_layer("memory", "lstm", memory, {input});

    graph.add_output("out", lstm, 2);

    return std::make_unique<cdn::Network>(graph, cdn::BuildOptions(), seed);
}

struct Grads {
    std::vector<float> weight;
    std::vector<float> bias;
};

Grads lstm_grads(cdn::Network& net)
{
    cdn::Tensor weight = net.parameter("memory.weight");
    cdn::Tensor bias = net.parameter("memory.bias");

    return {weight.grad().data(), bias.grad().data()};
}

std::vector<float> flat(const Grads& grads)
{
    std::vector<float> all = grads.weight;
    all.insert(all.end(), grads.bias.begin(), grads.bias.end());
    return all;
}

double dot(const std::vector<float>& a, const std::vector<float>& b)
{
    double total = 0;

    for (std::size_t k = 0; k < a.size(); k++) {
        total += static_cast<double>(a[k]) * b[k];
    }

    return total;
}

std::vector<float> minus(const std::vector<float>& a, const std::vector<float>& b)
{
    std::vector<float> out(a.size());

    for (std::size_t k = 0; k < a.size(); k++) {
        out[k] = a[k] - b[k];
    }

    return out;
}

// Runs `before` steps, then a stretch of `after` steps that the loss is on, and returns the gradient
// three ways: backprop all the way, backprop of just the stretch, and the stretch plus the trace.
struct Comparison {
    std::vector<float> full;
    std::vector<float> stretch;
    std::vector<float> traced;
};

Comparison compare(int before, int after, bool hidden_feeds_back, uint64_t seed)
{
    const std::unique_ptr<cdn::Network> net = small_network(seed);

    if (!hidden_feeds_back) {
        cdn::Tensor weight = net->parameter("memory.weight");

        const int width = GRAD_INPUTS + GRAD_UNITS;

        for (int row = 0; row < 4 * GRAD_UNITS; row++) {
            for (int k = GRAD_INPUTS; k < width; k++) {
                weight.data()[static_cast<std::size_t>(row) * width + k] = 0;
            }
        }
    } else {
        // Bigger weights on the hidden state, so that what the trace leaves out isn't too small to notice.
        cdn::Tensor weight = net->parameter("memory.weight");

        for (float& w : weight.data()) {
            w *= 2;
        }
    }

    cdn::Rng rng(seed + 100);

    const int steps = before + after;

    std::vector<cdn::Tensor> inputs;
    std::vector<cdn::Tensor> loss_weights;

    for (int t = 0; t < steps; t++) {
        inputs.push_back(cdn::Tensor::randn({GRAD_BATCH, GRAD_INPUTS}, rng));
        loss_weights.push_back(cdn::Tensor::randn({GRAD_BATCH, 2}, rng));
    }

    Comparison result;

    // All the way back.
    {
        net->reset_state(GRAD_BATCH);

        cdn::Tensor loss = cdn::Tensor::scalar(0);

        for (int t = 0; t < steps; t++) {
            const cdn::Tensor out = net->forward(inputs[t]);

            if (t >= before) {
                loss = loss + cdn::sum(out * loss_weights[t]);
            }
        }

        net->zero_grad();
        loss.backward();

        result.full = flat(lstm_grads(*net));
    }

    // Truncated at the start of the stretch, with and without the trace.
    for (int with_trace = 0; with_trace < 2; with_trace++) {
        sim::CellTrace trace(*net, "memory");

        net->reset_state(GRAD_BATCH);
        trace.reset();

        for (int t = 0; t < before; t++) {
            cdn::NoGradGuard no_grad;

            net->forward(inputs[t]);
            trace.step();
        }

        net->detach_state();
        trace.start_stretch();

        cdn::Tensor loss = cdn::Tensor::scalar(0);

        for (int t = before; t < steps; t++) {
            const cdn::Tensor out = net->forward(inputs[t]);
            trace.step();

            loss = loss + cdn::sum(out * loss_weights[t]);
        }

        net->zero_grad();
        loss.backward();

        if (with_trace) {
            trace.add_gradients();
            result.traced = flat(lstm_grads(*net));
        } else {
            result.stretch = flat(lstm_grads(*net));
        }
    }

    return result;
}

// How much of what came from before the stretch the trace got, as the cosine between them, and the
// biggest difference from the real gradient as a fraction of its biggest value.
void report(const char* name, const Comparison& c, bool should_match, int& failures)
{
    const std::vector<float> wanted = minus(c.full, c.stretch);
    const std::vector<float> got = minus(c.traced, c.stretch);

    const double cosine = dot(wanted, got) / std::sqrt(dot(wanted, wanted) * dot(got, got) + 1e-30);

    double biggest = 0;
    double worst = 0;

    for (std::size_t k = 0; k < c.full.size(); k++) {
        biggest = std::max(biggest, static_cast<double>(std::fabs(c.full[k])));
        worst = std::max(worst, static_cast<double>(std::fabs(c.full[k] - c.traced[k])));
    }

    const double share = std::sqrt(dot(wanted, wanted) / (dot(c.full, c.full) + 1e-30));
    const double error = worst / (biggest + 1e-30);

    const bool passed = !should_match || error < 1e-4;

    std::printf("%-44s from before: %5.1f%% of the gradient   cosine %.6f   worst error %.2e   %s\n", name,
                100 * share, cosine, error, should_match ? (passed ? "ok" : "FAILED") : "(approximate)");

    if (!passed) {
        failures++;
    }
}

int run_grad()
{
    int failures = 0;

    for (uint64_t seed = 1; seed <= 3; seed++) {
        std::printf("seed %llu\n", static_cast<unsigned long long>(seed));

        report("  no hidden feedback, 30 steps before", compare(30, 10, false, seed), true, failures);
        report("  no hidden feedback, 200 steps before", compare(200, 10, false, seed), true, failures);
        report("  hidden feedback, 1 step before", compare(1, 10, true, seed), true, failures);
        report("  hidden feedback, 30 steps before", compare(30, 10, true, seed), false, failures);
    }

    std::printf(failures ? "%d FAILED\n" : "all exact where they should be\n", failures);

    return failures ? 1 : 0;
}

// ---- recall ----

constexpr int RECALL_INPUTS = 5; // Cue, what the sign is, recall, and two of noise.
constexpr int RECALL_WORLDS = 16;
constexpr int RECALL_UNITS = 32;
constexpr int RECALL_MIX = 64;

constexpr float GAMMA = .98f;
constexpr float VALUE_WEIGHT = .5f;
constexpr float ENTROPY_WEIGHT = 1e-3f;
constexpr float MAX_GRAD_NORM = 1;
constexpr float MIN_LOG_STD = -2;
constexpr float MAX_LOG_STD = 1;

// How many recalls in a row (over all worlds) go in to deciding whether it is good enough to make it harder.
constexpr int JUDGE_RECALLS = 400;
constexpr double PASS_RATE = .85;

// Below this, it has lost track, so it goes back a tenth of the way. Otherwise one bad stretch would
// leave it stuck at a length it can't do, with nothing to learn from.
constexpr double FAIL_RATE = .6;

struct RecallOptions {
    bool use_trace = true;
    uint64_t seed = 1;
    long long steps = 2000000;
    int stretch = 32;
    float learning_rate = 1e-3f;
    int start_delay = 4;
    bool fixed = false; // Keep the delay at start_delay.
    long long report_every = 20000;
};

struct Stream {
    int sign = 1;
    int delay = 0;
    int age = 0; // Steps since the cue.
};

class Learner {
public:
    Learner(const RecallOptions& options)
        : options(options),
          rng(options.seed),
          net(build_graph(), cdn::BuildOptions(), options.seed),
          optimizer(cdn::make_optimizer("adam", net.named_parameters(), options.learning_rate)),
          trace(net, "memory"),
          mean_head(net.output_index("mean")),
          log_std_head(net.output_index("log_std")),
          value_head(net.output_index("value"))
    {
        net.reset_state(RECALL_WORLDS);
        trace.reset();
        trace.start_stretch();
    }

    // Takes the rewards for the last action, and returns the mean actions too, which are what gets judged.
    cdn::Tensor run(const std::vector<float>& rewards, const cdn::Tensor& states, std::vector<float>& means)
    {
        if (acted) {
            all_rewards.insert(all_rewards.end(), rewards.begin(), rewards.end());
        }

        if (static_cast<int>(values.size()) == options.stretch) {
            learn(states);
        }

        const std::vector<cdn::Tensor> outputs = net.forward(std::vector<cdn::Tensor>{states});
        trace.step();

        const cdn::Tensor& mean = outputs[mean_head];
        const cdn::Tensor log_std = cdn::clamp(outputs[log_std_head], MIN_LOG_STD, MAX_LOG_STD);
        const cdn::Tensor std_dev = cdn::exp(log_std);

        const cdn::Tensor action = (mean + std_dev * cdn::Tensor::randn(mean.shape(), rng)).detach();
        const cdn::Tensor z = (action - mean) / std_dev;

        log_probs.push_back(cdn::sum(-.5f * cdn::square(z) - log_std, 1));
        entropies.push_back(cdn::sum(log_std, 1));
        values.push_back(cdn::reshape(outputs[value_head], {RECALL_WORLDS}));

        means = mean.data();
        acted = true;

        return action;
    }

    float trace_norm = 0;

private:
    static cdn::NetworkGraph build_graph()
    {
        cdn::HyperparamValues memory;
        memory.set_int("units", RECALL_UNITS);

        cdn::HyperparamValues mix;
        mix.set_int("units", RECALL_MIX);
        mix.set_choice("activation", "tanh");

        cdn::NetworkGraph graph;

        const int input = graph.add_input("state", {RECALL_INPUTS});
        const int lstm = graph.add_layer("memory", "lstm", memory, {input});
        const int body = graph.add_layer("mix", "dense", mix, {input, lstm});

        graph.add_output("mean", body, 1, "linear", .1f);
        graph.add_output("log_std", body, 1, "linear", .1f);
        graph.add_output("value", body, 1);

        return graph;
    }

    void learn(const cdn::Tensor& next_states)
    {
        std::vector<float> running(RECALL_WORLDS);

        {
            cdn::NoGradGuard no_grad;

            const std::vector<cdn::NamedTensor> saved = net.get_state();
            const std::vector<cdn::Tensor> outputs = net.forward(std::vector<cdn::Tensor>{next_states});

            for (int world = 0; world < RECALL_WORLDS; world++) {
                running[world] = outputs[value_head].data()[world];
            }

            net.set_state(saved);
        }

        const int steps = static_cast<int>(values.size());

        std::vector<float> returns(all_rewards.size());

        for (int step = steps - 1; step >= 0; step--) {
            for (int world = 0; world < RECALL_WORLDS; world++) {
                const std::size_t index = static_cast<std::size_t>(step) * RECALL_WORLDS + world;

                running[world] = all_rewards[index] + GAMMA * running[world];
                returns[index] = running[world];
            }
        }

        const cdn::Tensor target({steps * RECALL_WORLDS}, std::move(returns));

        const cdn::Tensor value = cdn::concat(values, 0);
        const cdn::Tensor advantage = target - value.detach();

        const cdn::Tensor policy_loss = -cdn::mean(cdn::concat(log_probs, 0) * advantage);
        const cdn::Tensor value_loss = cdn::mean(cdn::square(target - value));
        const cdn::Tensor entropy = cdn::mean(cdn::concat(entropies, 0));

        cdn::Tensor loss = policy_loss + value_loss * VALUE_WEIGHT - entropy * ENTROPY_WEIGHT;

        optimizer->zero_grad();
        loss.backward();

        if (options.use_trace) {
            trace.add_gradients();
            trace_norm = trace.last_norm();
        }

        cdn::clip_grad_norm(net.parameters(), MAX_GRAD_NORM);
        optimizer->step();

        log_probs.clear();
        values.clear();
        entropies.clear();
        all_rewards.clear();

        net.detach_state();
        trace.start_stretch();
    }

    RecallOptions options;

    cdn::Rng rng;
    cdn::Network net;
    std::unique_ptr<cdn::Optimizer> optimizer;
    sim::CellTrace trace;

    int mean_head;
    int log_std_head;
    int value_head;

    bool acted = false;

    std::vector<cdn::Tensor> log_probs;
    std::vector<cdn::Tensor> values;
    std::vector<cdn::Tensor> entropies;
    std::vector<float> all_rewards;
};

int run_recall(const RecallOptions& options)
{
    Learner learner(options);

    cdn::Rng rng(options.seed + 1);

    int delay = options.start_delay;

    std::vector<Stream> streams(RECALL_WORLDS);

    for (Stream& stream : streams) {
        stream.sign = rng.uniform(0, 1) < .5 ? -1 : 1;
        stream.delay = delay;
        // Spread out, so that the streams aren't all recalling at once.
        stream.age = rng.randint(0, delay + 1);
    }

    std::vector<float> rewards(RECALL_WORLDS, 0);
    std::vector<float> means;

    int judged = 0;
    int right = 0;
    int best_delay = 0; // The longest delay that it has been right often enough at.

    long long report_recalls = 0;
    long long report_right = 0;

    std::printf("step,delay,best_delay,stretch,trace,recent_right,trace_norm\n");

    for (long long step = 0; step < options.steps; step++) {
        std::vector<float> inputs;
        inputs.reserve(RECALL_WORLDS * RECALL_INPUTS);

        for (Stream& stream : streams) {
            const bool cue = stream.age == 0;
            const bool recall = stream.age == stream.delay + 1;

            inputs.push_back(cue ? 1.0f : 0.0f);
            inputs.push_back(cue ? static_cast<float>(stream.sign) : 0.0f);
            inputs.push_back(recall ? 1.0f : 0.0f);
            inputs.push_back(static_cast<float>(rng.normal(0, .5)));
            inputs.push_back(static_cast<float>(rng.normal(0, .5)));
        }

        const cdn::Tensor actions = learner.run(rewards, cdn::Tensor({RECALL_WORLDS, RECALL_INPUTS}, std::move(inputs)), means);

        for (int world = 0; world < RECALL_WORLDS; world++) {
            Stream& stream = streams[world];

            rewards[world] = 0;

            if (stream.age == stream.delay + 1) {
                const float said = actions.data()[world];
                const float miss = said - static_cast<float>(stream.sign);

                rewards[world] = -std::min(4.0f, miss * miss);

                const bool was_right = (means[world] > 0) == (stream.sign > 0);

                right += was_right;
                judged++;

                report_right += was_right;
                report_recalls++;

                stream.sign = rng.uniform(0, 1) < .5 ? -1 : 1;
                stream.delay = delay;
                stream.age = 0;
            } else {
                stream.age++;
            }
        }

        if (judged >= JUDGE_RECALLS) {
            const double rate = static_cast<double>(right) / judged;

            if (rate >= PASS_RATE) {
                best_delay = std::max(best_delay, delay);
            }

            if (options.fixed) {
            } else if (rate >= PASS_RATE) {
                delay++;
            } else if (rate < FAIL_RATE) {
                delay = std::max(options.start_delay, delay - std::max(1, delay / 10));
            }

            judged = 0;
            right = 0;
        }

        if ((step + 1) % options.report_every == 0) {
            std::printf("%lld,%d,%d,%d,%d,%.3f,%.4g\n", step + 1, delay, best_delay, options.stretch, options.use_trace ? 1 : 0,
                        report_recalls ? static_cast<double>(report_right) / report_recalls : 0.0, learner.trace_norm);
            std::fflush(stdout);

            report_recalls = 0;
            report_right = 0;
        }
    }

    return 0;
}

}

int main(int argc, char* argv[])
{
    if (argc < 2 || std::strcmp(argv[1], "grad") == 0) {
        return run_grad();
    }

    if (std::strcmp(argv[1], "recall") != 0) {
        std::fprintf(stderr, "usage: cell_trace_check grad | recall [--trace 0|1] [--seed N] [--steps N] [--stretch N] [--lr X] [--delay N] [--fixed 0|1]\n");
        return 2;
    }

    RecallOptions options;

    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        const char* value = argv[i + 1];

        if (flag == "--trace") {
            options.use_trace = std::atoi(value) != 0;
        } else if (flag == "--seed") {
            options.seed = std::strtoull(value, nullptr, 10);
        } else if (flag == "--steps") {
            options.steps = std::atoll(value);
        } else if (flag == "--stretch") {
            options.stretch = std::atoi(value);
        } else if (flag == "--lr") {
            options.learning_rate = static_cast<float>(std::atof(value));
        } else if (flag == "--delay") {
            options.start_delay = std::atoi(value);
        } else if (flag == "--fixed") {
            options.fixed = std::atoi(value) != 0;
        } else if (flag == "--report") {
            options.report_every = std::atoll(value);
        } else {
            std::fprintf(stderr, "unknown flag %s\n", flag.c_str());
            return 2;
        }
    }

    return run_recall(options);
}
