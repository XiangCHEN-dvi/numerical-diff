#include <Eigen/Dense>

void kernel(const double *x, double *out, int n) {
    Eigen::Map<const Eigen::ArrayXd> input(x, n);
    Eigen::ArrayXd a = input - 0.25;
    Eigen::ArrayXd b = a * a;
    Eigen::ArrayXd result = 0.5 * b;
    Eigen::Map<Eigen::ArrayXd> output(out, n);
    output = result;
}
