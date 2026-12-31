function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: first(size(x)), out(size(x))
  first = x + 0.25d0 * (-0.5d0 * x)
  out = first + 0.25d0 * (-0.5d0 * first)
end function
