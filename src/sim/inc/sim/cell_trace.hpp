#ifndef SIM_CELL_TRACE_HPP
#define SIM_CELL_TRACE_HPP

#include <codeepneat/layers.hpp>
#include <codeepneat/network.hpp>
#include <codeepneat/tensor.hpp>

#include <string>
#include <vector>

namespace sim {

// Lets an LSTM learn from further back than the stretch it backpropagates through.
//
// Truncated backprop cuts the memory off from the graph at the start of each stretch, so nothing in a
// stretch can teach the weights that wrote what the memory held when it started. This keeps, for
// every cell, how much its value depends on each of its own gate weights, carried forward a step at a
// time. Each step, the old amount gets multiplied by the forget gate, and what this step's gates did
// gets added on. So for as long as a cell holds on to something, it holds on to how it got there.
//
// At the end of a stretch, the gradient of the loss with respect to the memory it started with,
// times that, is the gradient for everything before the stretch. That only follows each cell back
// through itself, and leaves out the ways that cells feed each other through the hidden state. That
// is how the original LSTM learned (Hochreiter and Schmidhuber 1997). It is exact when the hidden
// state doesn't feed back in to the gates, and costs about as much as a forward pass.
//
// Every step whose memory gets kept:
//
//   net.forward(...)      // Every forward goes through the hook, peeks included.
//   trace.step()          // Only after the ones that get kept.
//
// Every stretch:
//
//   net.detach_state();
//   trace.start_stretch();
//   ... the steps of the stretch ...
//   loss.backward();
//   trace.add_gradients();   // Before clipping.
//
// Peeking ahead with a forward and then putting the memory back is fine, as long as step() isn't
// called for it. The LSTM can't have memory cell skips, and only one LSTM is followed.
class CellTrace {
public:
    CellTrace(cdn::Network& net, const std::string& lstm_node);
    ~CellTrace();

    CellTrace(const CellTrace&) = delete;
    CellTrace& operator=(const CellTrace&) = delete;

    // Moves the trace on by the forward that just happened.
    void step();

    // Makes the memory the stretch starts with something that gradients reach, and remembers how it got there.
    void start_stretch();

    // Adds the gradient for everything before the stretch on to the LSTM's weights.
    void add_gradients();

    // Forgets everything. Call it along with reset_state().
    void reset();

    // How big the gradient that add_gradients() added last time was, for keeping an eye on it.
    float last_norm() const { return last_norm_; }

private:
    void resize(int batch);

    cdn::Network& net;
    cdn::LSTMLayer* lstm;
    int hook_id;

    int batch = 0;
    int units;
    int width; // How many things each gate sees: the input, the hidden state, and one for the bias.

    // What the last forward was given, captured by the hook.
    std::vector<float> seen_input; // [batch, input]
    std::vector<float> seen_hidden; // [batch, units]
    std::vector<float> seen_cell; // [batch, units]
    bool seen = false;

    // How much each cell depends on each weight of its input, forget, and candidate gates. [batch, 3, units, width]
    std::vector<float> trace;

    // The output gate only acts on the step it is on, so that only needs what the last step saw.
    std::vector<float> last_output_gate; // [batch, units]
    std::vector<float> last_seen; // [batch, width]

    // Copies of those, from the start of the stretch.
    std::vector<float> start_trace;
    std::vector<float> start_output_gate;
    std::vector<float> start_seen;

    cdn::Tensor start_hidden;
    cdn::Tensor start_cell;

    float last_norm_ = 0;
};

}

#endif // SIM_CELL_TRACE_HPP
