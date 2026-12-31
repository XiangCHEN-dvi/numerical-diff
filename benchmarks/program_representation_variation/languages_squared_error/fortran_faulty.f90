function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: out(size(x))
  out = 0.5d0 * (x - 0.5d0) ** 2
end function
