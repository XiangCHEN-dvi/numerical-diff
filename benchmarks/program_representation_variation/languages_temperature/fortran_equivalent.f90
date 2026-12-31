function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: out(size(x))
  out = (x - 32.0d0) * (5.0d0 / 9.0d0)
end function
