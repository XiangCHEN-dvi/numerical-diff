function kernel(x) result(out)
  implicit none
  real(8), intent(in) :: x(:)
  real(8) :: a(size(x)), b(size(x)), out(size(x))
  a = x - 32.0d0
  b = a * 5.0d0
  out = b / 9.0d0
end function
