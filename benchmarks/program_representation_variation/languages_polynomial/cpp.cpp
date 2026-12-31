#include <Eigen/Dense>

void kernel(const double *x, double *out, int n) {
    Eigen::Map<const Eigen::ArrayXd> input(x, n);
    Eigen::ArrayXd a = 1.5 * input - 0.25;
    Eigen::ArrayXd b = a * input + 0.75;
    Eigen::ArrayXd result = b * input - 2.0;
    Eigen::Map<Eigen::ArrayXd> output(out, n);
    output = result;
}
