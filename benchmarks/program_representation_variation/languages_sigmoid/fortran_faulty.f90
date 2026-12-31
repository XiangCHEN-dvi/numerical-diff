function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: out(size(x))
  out = 1.0d0 / (1.0d0 + exp(x))
end function
