function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: a(size(x)), b(size(x)), out(size(x))
  a = x - 0.25d0
  b = a * a
  out = 0.5d0 * b
end function
