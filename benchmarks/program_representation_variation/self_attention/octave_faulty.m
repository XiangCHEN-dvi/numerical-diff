function out = kernel(x)
  tokens = reshape(x, 2, 2).';
  scores = tokens * tokens.';
  shifted = scores - max(scores, [], 2);
  weights = exp(shifted);
  probabilities = weights ./ sum(weights, 2);
  attended = probabilities * tokens;
  out = reshape(attended.', 4, 1);
end
