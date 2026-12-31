#include <Eigen/Dense>

void kernel(const double *x, double *out, int n) {
    Eigen::Map<const Eigen::ArrayXd> input(x, n);
    Eigen::ArrayXd a = -input;
    Eigen::ArrayXd b = a.exp();
    Eigen::ArrayXd c = 1.0 + b;
    Eigen::ArrayXd result = 1.0 / c;
    Eigen::Map<Eigen::ArrayXd> output(out, n);
    output = result;
}
