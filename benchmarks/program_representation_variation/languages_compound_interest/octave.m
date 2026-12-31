function out = kernel(x)
  a = x .* 1.01;
  b = a .* 1.01;
  out = b .* 1.01;
end
