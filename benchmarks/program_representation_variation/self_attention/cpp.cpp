#include <Eigen/Dense>
#include <cstdlib>

void kernel(const double *x, double *out, int n) {
    if (n != 4) std::abort();
    using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<const RowMatrix> input(x, 2, 2);
    Eigen::MatrixXd tokens = input;
    Eigen::MatrixXd scores = tokens * tokens.transpose();
    Eigen::MatrixXd scaled = scores / std::sqrt(2.0);
    Eigen::MatrixXd shifted = scaled.array().colwise() - scaled.rowwise().maxCoeff().array();
    Eigen::MatrixXd weights = shifted.array().exp();
    Eigen::MatrixXd probabilities = weights.array().colwise() / weights.rowwise().sum().array();
    Eigen::MatrixXd attended = probabilities * tokens;
    Eigen::VectorXd result = (Eigen::VectorXd(4) << attended(0, 0), attended(0, 1),
                              attended(1, 0), attended(1, 1)).finished();
    Eigen::Map<Eigen::VectorXd> output(out, n);
    output = result;
}
