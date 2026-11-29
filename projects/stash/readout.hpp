#ifndef STASH_READOUT_HPP
#define STASH_READOUT_HPP

#include <vector>

namespace stash {

// Reads something back out of the memory with a straight line fit (ridge regression), which is how
// the ghost nut gets drawn where the memory says the nut is. It only ever looks at the memory, so if
// it can find the nut, the nut is in there.
//
// It fits to what it has seen lately, with older samples counting for less and less, since the
// memory keeps changing how it holds things as it learns.
class Readout {
public:
    Readout(int features, int outputs);

    void add(const float* features, const double* target);

    // Fit again to everything added so far. Too slow for every sample, but fine every few hundred.
    void solve();

    // Nothing until the first solve().
    bool ready() const { return solved; }

    void predict(const float* features, double* out) const;

private:
    int size; // The features, and one for the offset.
    int outputs;

    std::vector<double> products; // [size, size], the features times themselves, summed.
    std::vector<double> towards; // [size, outputs], the features times the targets, summed.
    std::vector<double> weights; // [size, outputs]
    std::vector<double> row;

    bool solved = false;
};

}

#endif // STASH_READOUT_HPP
