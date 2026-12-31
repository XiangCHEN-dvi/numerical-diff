"""fparser2 instrumentation of standalone real(8) Fortran functions."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import executable
from .common import execute, read_trace, write_request


def runtime_source():
    source = '''module nd_runtime
  use iso_fortran_env, only: error_unit
  implicit none
  type nd_replacement
    integer :: index, rank, dims(2)=1
    real(8), allocatable :: values(:)
  end type
  integer :: nd_index=0, nd_log, nd_rank, nd_dims(2)=1
  real(8), allocatable :: nd_input(:)
  type(nd_replacement), allocatable :: nd_replacements(:)
  interface nd_point
    module procedure nd_scalar, nd_vector, nd_matrix
  end interface
contains
  subroutine nd_init()
    integer :: f,n,i,j,dummy
    open(newunit=f,file='request.txt',status='old',action='read')
    read(f,*) nd_rank
    if(nd_rank==0) then
      read(f,*) dummy
    else
      read(f,*) nd_dims(1:nd_rank)
    end if
    allocate(nd_input(product(nd_dims)))
    read(f,*) nd_input
    read(f,*) n
    allocate(nd_replacements(n))
    do i=1,n
      read(f,*) nd_replacements(i)%index
      read(f,*) nd_replacements(i)%rank
      if(nd_replacements(i)%rank==0) then
        read(f,*) dummy
      else
        read(f,*) nd_replacements(i)%dims(1:nd_replacements(i)%rank)
      end if
      allocate(nd_replacements(i)%values(product(nd_replacements(i)%dims)))
      read(f,*) nd_replacements(i)%values
    end do
    close(f)
    open(newunit=nd_log,file='trace.txt',status='replace',action='write')
  end subroutine
  subroutine nd_record(line,kind,rank,dims,values)
    integer,intent(in) :: line,kind,rank,dims(:)
    real(8),intent(inout) :: values(:)
    integer :: i
    if(nd_index>=10000) error stop 'Trace event limit exceeded'
    write(nd_log,*) line,kind,' float64 ',rank,dims,values
    if(kind==0) then
      do i=1,size(nd_replacements)
        if(nd_replacements(i)%index/=nd_index) cycle
        if(nd_replacements(i)%rank/=rank) error stop 'Intervention rank mismatch'
        if(any(nd_replacements(i)%dims(1:rank)/=dims)) error stop 'Intervention shape mismatch'
        write(error_unit,*) 'ND_INTERVENTION'
        values=nd_replacements(i)%values
      end do
    end if
    nd_index=nd_index+1
  end subroutine
'''
    for rank, suffix in enumerate(("scalar", "vector", "matrix")):
        shape = "" if rank == 0 else "(" + ",".join([":"] * rank) + ")"
        size = "1" if rank == 0 else "size(v)"
        dims = "[integer ::]" if rank == 0 else "shape(v)"
        pack = "[v]" if rank == 0 else f"reshape(v,[{size}])"
        unpack = "buffer(1)" if rank == 0 else "reshape(buffer,shape(v))"
        source += f'''  subroutine nd_{suffix}(line,kind,v)
    integer,intent(in) :: line,kind
    real(8),intent(inout) :: v{shape}
    real(8) :: buffer({size})
    buffer={pack}
    call nd_record(line,kind,{rank},{dims},buffer)
    if(kind==0) v={unpack}
  end subroutine
'''
    return source + "end module\n"


def _fixed_input_shape(shape):
    if shape is None or type(shape).__name__ == "Assumed_Shape_Spec_List":
        return None
    if type(shape).__name__ != "Explicit_Shape_Spec_List":
        raise ValueError("Fortran input requires explicit or assumed shape")

    def bound(expr):
        if type(expr).__name__ == "Int_Literal_Constant":
            return int(expr.items[0])
        if type(expr).__name__ == "Level_2_Unary_Expr":
            sign, operand = expr.items
            return (-1 if sign == "-" else 1) * bound(operand)
        raise ValueError("Fortran fixed input shape requires literal integer bounds")

    return tuple(max(0, bound(upper) - (bound(lower) if lower is not None else 1) + 1)
                 for lower, upper in (dim.items for dim in shape.items))


class FortranRunner:
    def __init__(self, path: Path, name: str, directory: Path):
        try:
            from fparser.common.readfortran import FortranStringReader
            from fparser.two.parser import ParserFactory
            from fparser.two.utils import walk
        except ImportError as exc:
            raise RuntimeError(
                "Install numerical-diff[fortran] for Fortran parsing, then run "
                "`numerical-diff doctor --backend fortran`"
            ) from exc
        compiler = executable("fortran")
        self.directory = directory
        source = path.read_text(encoding="utf-8")
        tree = ParserFactory().create(std="f2008")(FortranStringReader(source))
        if len(tree.content) != 1 or type(tree.content[0]).__name__ != "Function_Subprogram":
            raise ValueError("Fortran backend requires one standalone function, not a module or program")
        nodes = list(walk(tree))
        if any(type(n).__name__ == "Name" and str(n).lower().startswith("nd_") for n in nodes):
            raise ValueError("The nd_ identifier prefix is reserved by the Fortran backend")
        headers = [n for n in nodes if type(n).__name__ == "Function_Stmt"]
        if len(headers) != 1 or str(headers[0].items[1]).lower() != name.lower():
            raise ValueError("Cannot locate a unique standalone Fortran function")
        header = headers[0]
        args = header.items[2]
        if args is None or len(args.items) != 1:
            raise ValueError("Fortran target requires exactly one input argument")
        argument = str(args.items[0]).lower()
        result = str(header.items[3].items[0]).lower() if header.items[3] else name.lower()
        declarations = {}
        separate_dims = {str(var).lower(): shape for node in nodes
                         if type(node).__name__ == "Dimension_Stmt"
                         for var, shape in node.items[0]}
        for node in nodes:
            if type(node).__name__ != "Type_Declaration_Stmt":
                continue
            dtype, attrs, entities = node.items
            dimensions = None
            for attr in attrs.items if attrs else []:
                if type(attr).__name__ == "Dimension_Attr_Spec":
                    dimensions = attr.items[1]
                if str(attr).upper() in {"POINTER", "SAVE", "PARAMETER"}:
                    raise ValueError(f"Unsupported Fortran declaration attribute: {attr}")
            for entity in entities.items:
                var, shape, _, initializer = entity.items
                if initializer is not None:
                    raise ValueError("Fortran declaration initializers have SAVE semantics and are unsupported")
                shape = shape or dimensions or separate_dims.get(str(var).lower())
                if str(var).lower() == argument:
                    self.input_shape = _fixed_input_shape(shape)
                rank = len(shape.items) if shape else 0
                if rank > 2:
                    raise ValueError("Fortran backend supports ranks 0, 1, and 2")
                declarations[str(var).lower()] = (str(dtype).upper(), rank)
        if result not in declarations and header.items[0]:
            declarations[result] = (str(header.items[0]).upper(), 0)

        def real_rank(variable):
            dtype, rank = declarations.get(variable, ("", 0))
            if dtype not in {"REAL(KIND = 8)", "REAL*8", "DOUBLE PRECISION"}:
                raise ValueError(f"Fortran observed variable {variable} must be explicitly real(8); found {dtype!r}")
            return rank

        self.input_rank = real_rank(argument)
        output_rank = real_rank(result)
        lines = source.splitlines(keepends=True)
        before, after = {}, {}
        endnode = next(n for n in nodes if type(n).__name__ == "End_Function_Stmt")
        self.function_range = {"start": header.item.span[0], "end": endnode.item.span[1]}
        after.setdefault(header.item.span[1], []).append("use nd_runtime, only: nd_point\n")
        forbidden = {"Pointer_Assignment_Stmt", "Call_Stmt", "Where_Construct", "Where_Stmt",
                     "Forall_Construct", "Forall_Stmt", "Read_Stmt", "Write_Stmt", "Print_Stmt",
                     "Stop_Stmt", "Error_Stop_Stmt", "Allocate_Stmt", "Deallocate_Stmt", "Use_Stmt",
                     "If_Stmt", "Goto_Stmt", "Internal_Subprogram_Part"}
        for node in nodes:
            kind = type(node).__name__
            if kind in forbidden:
                raise ValueError(f"Unsupported Fortran construct: {kind}")
            if kind == "Assignment_Stmt":
                target = node.items[0]
                if type(target).__name__ != "Name":
                    raise ValueError("Fortran observations currently require whole-variable assignments")
                real_rank(str(target).lower())
                a, b = node.item.span
                if ";" in "".join(lines[a-1:b]):
                    raise ValueError("Fortran requires one statement per line (continuations are allowed)")
                after.setdefault(b, []).append(f"call nd_point({a},0,{target})\n")
            elif kind == "Return_Stmt":
                if node.items and any(v is not None for v in node.items):
                    raise ValueError("Alternate Fortran returns are unsupported")
                before.setdefault(node.item.span[0], []).append(f"call nd_point({node.item.span[0]},1,{result})\n")
        before.setdefault(endnode.item.span[0], []).append(f"call nd_point({endnode.item.span[0]},1,{result})\n")
        transformed = "".join("".join(before.get(i, [])) + line + "".join(after.get(i, []))
                              for i, line in enumerate(lines, 1))
        def declaration(var, rank):
            return (f"real(8) :: {var}\n" if rank == 0 else
                    f"real(8),allocatable :: {var}({','.join([':']*rank)})\n")
        allocate = ("nd_x=nd_input(1)" if self.input_rank == 0 else
                    f"allocate(nd_x({','.join(f'nd_dims({i+1})' for i in range(self.input_rank))}))\n"
                    "nd_x=reshape(nd_input,shape(nd_x))")
        program = ("program nd_main\nuse nd_runtime\nimplicit none\n" +
                   declaration("nd_x", self.input_rank) + declaration("nd_y", output_rank) +
                   f"call nd_init()\nif(nd_rank/={self.input_rank}) error stop 'Input rank mismatch'\n" +
                   allocate + f"\nnd_y={name}(nd_x)\nclose(nd_log)\ncontains\n" +
                   transformed + "\nend program\n")
        generated = directory / "kernel.f90"
        generated.write_text(runtime_source() + program, encoding="utf-8")
        self.binary = directory / "kernel"
        execute([compiler, "-O0", "-g", "-fcheck=all", "-ffree-line-length-none", str(generated),
                 "-o", str(self.binary)], cwd=directory, timeout=60)

    def run(self, x, interventions):
        if np.asarray(x).ndim != self.input_rank:
            raise ValueError(f"Fortran input requires rank {self.input_rank}, received {np.asarray(x).ndim}")
        if self.input_shape is not None and np.shape(x) != self.input_shape:
            raise ValueError(f"Fortran input requires shape {self.input_shape}, received {np.shape(x)}")
        write_request(self.directory, x, interventions)
        execute([str(self.binary)], cwd=self.directory, speculative=bool(interventions))
        return read_trace(self.directory, interventions)
