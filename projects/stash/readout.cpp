#include "readout.hpp"

#include <cmath>
#include <cstddef>

namespace stash {

// How much each sample fades by, every time a new one comes in. About the last 20000 samples count.
constexpr double FADE = 1 - 5e-5;

// Keeps the fit from going wild in directions that the memory hardly uses.
constexpr double RIDGE = 1e-2;

Readout::Readout(int features, int outputs)
    : size(features + 1),
      outputs(outputs),
      products(static_cast<std::size_t>(size) * size, 0),
      towards(static_cast<std::size_t>(size) * outputs, 0),
      weights(static_cast<std::size_t>(size) * outputs, 0),
      row(size, 0) {}

void Readout::add(const float* features, const double* target)
{
    for (int i = 0; i < size - 1; i++) {
        row[i] = features[i];
    }

    row[size - 1] = 1;

    for (int i = 0; i < size; i++) {
        double* products_row = &products[static_cast<std::size_t>(i) * size];

        // Only the lower half, since it is symmetric.
        for (int j = 0; j <= i; j++) {
            products_row[j] = FADE * products_row[j] + row[i] * row[j];
        }

        for (int k = 0; k < outputs; k++) {
            double& total = towards[static_cast<std::size_t>(i) * outputs + k];
            total = FADE * total + row[i] * target[k];
        }
    }
}

void Readout::solve()
{
    // Cholesky, on the lower half.
    std::vector<double> factor(products.size(), 0);

    for (int i = 0; i < size; i++) {
        for (int j = 0; j <= i; j++) {
            double total = products[static_cast<std::size_t>(i) * size + j] + (i == j ? RIDGE : 0);

            for (int k = 0; k < j; k++) {
                total -= factor[static_cast<std::size_t>(i) * size + k] * factor[static_cast<std::size_t>(j) * size + k];
            }

            if (i == j) {
                if (total <= 0) {
                    return; // Not enough to go on yet.
                }

                factor[static_cast<std::size_t>(i) * size + i] = std::sqrt(total);
            } else {
                factor[static_cast<std::size_t>(i) * size + j] = total / factor[static_cast<std::size_t>(j) * size + j];
            }
        }
    }

    for (int k = 0; k < outputs; k++) {
        std::vector<double> y(size);

        for (int i = 0; i < size; i++) {
            double total = towards[static_cast<std::size_t>(i) * outputs + k];

            for (int j = 0; j < i; j++) {
                total -= factor[static_cast<std::size_t>(i) * size + j] * y[j];
            }

            y[i] = total / factor[static_cast<std::size_t>(i) * size + i];
        }

        for (int i = size - 1; i >= 0; i--) {
            double total = y[i];

            for (int j = i + 1; j < size; j++) {
                total -= factor[static_cast<std::size_t>(j) * size + i] * weights[static_cast<std::size_t>(j) * outputs + k];
            }

            weights[static_cast<std::size_t>(i) * outputs + k] = total / factor[static_cast<std::size_t>(i) * size + i];
        }
    }

    solved = true;
}

void Readout::predict(const float* features, double* out) const
{
    for (int k = 0; k < outputs; k++) {
        double total = weights[static_cast<std::size_t>(size - 1) * outputs + k];

        for (int i = 0; i < size - 1; i++) {
            total += features[i] * weights[static_cast<std::size_t>(i) * outputs + k];
        }

        out[k] = total;
    }
}

}
