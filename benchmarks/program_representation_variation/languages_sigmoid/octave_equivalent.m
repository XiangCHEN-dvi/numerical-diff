function out = kernel(x)
  exponential = exp(x);
  out = exponential ./ (1.0 + exponential);
end
