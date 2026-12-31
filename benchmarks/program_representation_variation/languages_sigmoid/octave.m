function out = kernel(x)
  a = -x;
  b = exp(a);
  c = 1.0 + b;
  out = 1.0 ./ c;
end
