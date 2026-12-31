#include <Eigen/Dense>

void kernel(const double *x, double *out, int n) {
    Eigen::Map<const Eigen::ArrayXd> input(x, n);
    Eigen::ArrayXd a = -0.5 * input;
    Eigen::ArrayXd b = input + 0.125 * a;
    Eigen::ArrayXd c = -0.5 * b;
    Eigen::ArrayXd result = b + 0.125 * c;
    Eigen::Map<Eigen::ArrayXd> output(out, n);
    output = result;
}
