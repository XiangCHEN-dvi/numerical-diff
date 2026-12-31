function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: a(size(x)), b(size(x)), out(size(x))
  a = 1.5d0 * x - 0.25d0
  b = a * x + 0.75d0
  out = b * x - 2.0d0
end function
