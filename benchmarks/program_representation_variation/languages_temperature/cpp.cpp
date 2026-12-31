#include <Eigen/Dense>

void kernel(const double *x, double *out, int n) {
    Eigen::Map<const Eigen::ArrayXd> input(x, n);
    Eigen::ArrayXd a = input - 32.0;
    Eigen::ArrayXd b = a * 5.0;
    Eigen::ArrayXd result = b / 9.0;
    Eigen::Map<Eigen::ArrayXd> output(out, n);
    output = result;
}
