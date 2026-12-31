#include <Eigen/Dense>

void kernel(const double *x, double *out, int n) {
    Eigen::Map<const Eigen::ArrayXd> input(x, n);
    Eigen::ArrayXd a = input * 1.01;
    Eigen::ArrayXd b = a * 1.01;
    Eigen::ArrayXd result = b * 1.01;
    Eigen::Map<Eigen::ArrayXd> output(out, n);
    output = result;
}
