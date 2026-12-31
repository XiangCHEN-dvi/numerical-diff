function out = kernel(x)
  a = x - 0.25;
  b = a .* a;
  out = 0.5 .* b;
end
