function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: out(size(x))
  out = 1.5d0*x**3 - 0.25d0*x**2 + 0.5d0*x - 2.0d0
end function
