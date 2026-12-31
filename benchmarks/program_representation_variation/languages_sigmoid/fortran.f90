function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: a(size(x)), b(size(x)), c(size(x)), out(size(x))
  a = -x
  b = exp(a)
  c = 1.0d0 + b
  out = 1.0d0 / c
end function
