#include <sim/cell_trace.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace sim {

// Which block of the trace each gate gets. The output gate has none.
constexpr int INPUT_GATE = 0;
constexpr int FORGET_GATE = 1;
constexpr int CANDIDATE_GATE = 2;

// Rows of the LSTM's weights are in the order input, forget, candidate, output.
constexpr int OUTPUT_ROWS = 3;

CellTrace::CellTrace(cdn::Network& net, const std::string& lstm_node)
    : net(net),
      lstm(dynamic_cast<cdn::LSTMLayer*>(net.layer(lstm_node)))
{
    if (!lstm) {
        throw std::invalid_argument("CellTrace: " + lstm_node + " is not an LSTM");
    }

    if (lstm->num_cell_skips() > 0) {
        throw std::invalid_argument("CellTrace: " + lstm_node + " has memory cell skips, which it can't follow");
    }

    units = lstm->units();
    width = lstm->input_features() + units + 1;

    // Before the LSTM runs, so that what it held from the step before is still there.
    hook_id = net.add_forward_pre_hook(
        [this](const cdn::NodeInfo&, cdn::Tensor& input) {
            const int rows = input.shape()[0];
            const cdn::Tensor& hidden = lstm->hidden();
            const cdn::Tensor& cell = lstm->cell();

            seen_input = input.data();

            if (hidden.shape()[0] == rows) {
                seen_hidden = hidden.data();
                seen_cell = cell.data();
            } else {
                // The LSTM is about to start over from nothing, since the batch changed.
                seen_hidden.assign(static_cast<std::size_t>(rows) * units, 0);
                seen_cell.assign(static_cast<std::size_t>(rows) * units, 0);
            }

            seen = true;
        },
        [lstm_node](const cdn::NodeInfo& node) { return node.name == lstm_node; });
}

CellTrace::~CellTrace()
{
    net.remove_hook(hook_id);
}

void CellTrace::resize(int rows)
{
    batch = rows;

    trace.assign(static_cast<std::size_t>(batch) * 3 * units * width, 0);
    last_output_gate.assign(static_cast<std::size_t>(batch) * units, 0);
    last_seen.assign(static_cast<std::size_t>(batch) * width, 0);
}

void CellTrace::reset()
{
    resize(batch);

    start_trace.clear();
    start_output_gate.clear();
    start_seen.clear();

    start_hidden = cdn::Tensor();
    start_cell = cdn::Tensor();

    seen = false;
}

void CellTrace::step()
{
    if (!seen) {
        throw std::logic_error("CellTrace::step: the LSTM hasn't run since the last step");
    }

    seen = false;

    const int inputs = lstm->input_features();
    const int rows = static_cast<int>(seen_input.size()) / inputs;

    if (rows != batch) {
        resize(rows);
    }

    const std::map<std::string, cdn::Tensor>& gates = lstm->last_gates();

    const float* in_gate = gates.at("i").ptr();
    const float* forget = gates.at("f").ptr();
    const float* candidate = gates.at("g").ptr();
    const float* out_gate = gates.at("o").ptr();

    for (int b = 0; b < batch; b++) {
        float* seen_row = &last_seen[static_cast<std::size_t>(b) * width];

        std::copy_n(&seen_input[static_cast<std::size_t>(b) * inputs], inputs, seen_row);
        std::copy_n(&seen_hidden[static_cast<std::size_t>(b) * units], units, seen_row + inputs);
        seen_row[width - 1] = 1;

        for (int j = 0; j < units; j++) {
            const std::size_t unit = static_cast<std::size_t>(b) * units + j;

            const float i = in_gate[unit];
            const float f = forget[unit];
            const float g = candidate[unit];

            // c = f * c_before + i * g, so this is how much c moves for a nudge to what goes in to each gate.
            const float by_gate[3] = {
                g * i * (1 - i),
                seen_cell[unit] * f * (1 - f),
                i * (1 - g * g),
            };

            for (int gate = 0; gate < 3; gate++) {
                float* row = &trace[((static_cast<std::size_t>(b) * 3 + gate) * units + j) * width];
                const float push = by_gate[gate];

                for (int k = 0; k < width; k++) {
                    row[k] = f * row[k] + push * seen_row[k];
                }
            }

            last_output_gate[unit] = out_gate[unit];
        }
    }
}

void CellTrace::start_stretch()
{
    start_hidden = lstm->hidden().detach();
    start_cell = lstm->cell().detach();

    start_hidden.set_requires_grad(true);
    start_cell.set_requires_grad(true);

    lstm->set_state({start_hidden, start_cell});

    if (start_cell.shape()[0] != batch) {
        // Nothing has happened in this batch yet, so nothing before it to give credit to.
        resize(start_cell.shape()[0]);
    }

    start_trace = trace;
    start_output_gate = last_output_gate;
    start_seen = last_seen;
}

void CellTrace::add_gradients()
{
    last_norm_ = 0;

    if (!start_cell.defined() || start_trace.empty()) {
        return;
    }

    const std::size_t cells = static_cast<std::size_t>(batch) * units;

    std::vector<float> to_cell(cells, 0);
    std::vector<float> to_hidden(cells, 0);

    if (start_cell.has_grad()) {
        to_cell = start_cell.grad_data();
    }

    if (start_hidden.has_grad()) {
        to_hidden = start_hidden.grad_data();
    }

    const int seen_width = width - 1;
    const float* cell = start_cell.ptr();

    // What gets added, worked out in full first so that its size can be measured.
    std::vector<float> weight_add(static_cast<std::size_t>(4) * units * seen_width, 0);
    std::vector<float> bias_add(static_cast<std::size_t>(4) * units, 0);

    for (int b = 0; b < batch; b++) {
        const float* seen_row = &start_seen[static_cast<std::size_t>(b) * width];

        for (int j = 0; j < units; j++) {
            const std::size_t unit = static_cast<std::size_t>(b) * units + j;

            // The hidden state the stretch started with came from this cell, through the output gate.
            const float squashed = std::tanh(cell[unit]);
            const float o = start_output_gate[unit];

            const float through_cell = to_cell[unit] + to_hidden[unit] * o * (1 - squashed * squashed);

            for (int gate = 0; gate < 3; gate++) {
                const float* row = &start_trace[((static_cast<std::size_t>(b) * 3 + gate) * units + j) * width];
                const std::size_t weight_row = static_cast<std::size_t>(gate) * units + j;

                float* add = &weight_add[weight_row * seen_width];

                for (int k = 0; k < seen_width; k++) {
                    add[k] += through_cell * row[k];
                }

                bias_add[weight_row] += through_cell * row[seen_width];
            }

            const float through_output = to_hidden[unit] * squashed * o * (1 - o);
            const std::size_t weight_row = static_cast<std::size_t>(OUTPUT_ROWS) * units + j;

            float* add = &weight_add[weight_row * seen_width];

            for (int k = 0; k < seen_width; k++) {
                add[k] += through_output * seen_row[k];
            }

            bias_add[weight_row] += through_output;
        }
    }

    cdn::Tensor weight = lstm->weight();
    cdn::Tensor bias = lstm->bias();

    std::vector<float>& weight_grad = weight.grad_data();
    std::vector<float>& bias_grad = bias.grad_data();

    weight_grad.resize(weight.numel(), 0);
    bias_grad.resize(bias.numel(), 0);

    double total = 0;

    for (std::size_t k = 0; k < weight_add.size(); k++) {
        weight_grad[k] += weight_add[k];
        total += static_cast<double>(weight_add[k]) * weight_add[k];
    }

    for (std::size_t k = 0; k < bias_add.size(); k++) {
        bias_grad[k] += bias_add[k];
        total += static_cast<double>(bias_add[k]) * bias_add[k];
    }

    last_norm_ = static_cast<float>(std::sqrt(total));
}

}
