function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: a(size(x)), b(size(x)), out(size(x))
  a = x * 1.01d0
  b = a * 1.01d0
  out = b * 1.01d0
end function
