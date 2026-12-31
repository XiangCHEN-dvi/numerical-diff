function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: out(4), tokens(2,2), scores(2,2), row_max(2,2), probabilities(2,2)
  tokens = transpose(reshape(x, [2,2]))
  scores = matmul(tokens, transpose(tokens)) * (1.0d0 / sqrt(2.0d0))
  row_max = spread(maxval(scores, dim=2), dim=2, ncopies=2)
  probabilities = exp(scores - row_max)
  probabilities = probabilities / spread(sum(probabilities, dim=2), dim=2, ncopies=2)
  out = reshape(transpose(matmul(probabilities, tokens)), [4])
end function
