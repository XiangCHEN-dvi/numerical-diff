function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: a(size(x)), b(size(x)), c(size(x)), out(size(x))
  a = -0.5d0 * x
  b = x + 0.125d0 * a
  c = -0.5d0 * b
  out = b + 0.125d0 * c
end function
