function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: out(size(x))
  out = x * 1.01d0 * 1.01d0
end function
