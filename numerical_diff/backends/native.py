"""Clang AST instrumentation for real scalar kernels and flat-array C ABI kernels."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

import numpy as np

from . import executable
from .common import edits, execute, read_trace, write_request

RUNTIME = r'''
#include <stdio.h>
#include <limits.h>
#include <string.h>
#include <stdlib.h>
#include "ndarray.h"
#if defined(__cplusplus) && defined(ND_USE_EIGEN)
#include <Eigen/Dense>
#endif
#define ND_MAX_INTERVENTIONS 10000
#define ND_MAX_INTERVENTION_VALUES 1000000
static FILE *nd_log;
static int nd_index, nd_count, nd_targets[ND_MAX_INTERVENTIONS], nd_rank, nd_dims[2];
static int nd_value_ranks[ND_MAX_INTERVENTIONS], nd_value_dims[ND_MAX_INTERVENTIONS][2];
static int nd_value_offsets[ND_MAX_INTERVENTIONS], nd_value_sizes[ND_MAX_INTERVENTIONS];
static int nd_intervention_value_count;
static double nd_values[ND_MAX_INTERVENTION_VALUES], *nd_input;
static void nd_fail(const char *message) { fprintf(stderr, "%s\n", message); exit(2); }
static void nd_init(void) {
    FILE *f = fopen("request.txt", "r"); int size=1, dummy;
    if (!f || fscanf(f,"%d", &nd_rank)!=1) nd_fail("Invalid input file");
    if (nd_rank==0) fscanf(f,"%d", &dummy);
    for(int i=0;i<nd_rank;i++){ fscanf(f,"%d", &nd_dims[i]); size*=nd_dims[i]; }
    nd_input=(double*)malloc(sizeof(double)*size);
    for(int i=0;i<size;i++) if(fscanf(f,"%lf", &nd_input[i])!=1) nd_fail("Invalid input value");
    fscanf(f,"%d", &nd_count);
    if(nd_count>ND_MAX_INTERVENTIONS) nd_fail("Too many interventions");
    for(int i=0;i<nd_count;i++) {
        int value_size=1;
        if(fscanf(f,"%d%d", &nd_targets[i], &nd_value_ranks[i])!=2) nd_fail("Invalid intervention");
        if(nd_value_ranks[i]<0 || nd_value_ranks[i]>2) nd_fail("Invalid intervention rank");
        if(nd_value_ranks[i]==0) fscanf(f,"%d", &dummy);
        for(int j=0;j<nd_value_ranks[i];j++) {
            fscanf(f,"%d", &nd_value_dims[i][j]);
            value_size*=nd_value_dims[i][j];
        }
        if(nd_intervention_value_count+value_size>ND_MAX_INTERVENTION_VALUES)
            nd_fail("Intervention values exceed limit");
        nd_value_offsets[i]=nd_intervention_value_count;
        nd_value_sizes[i]=value_size;
        for(int j=0;j<value_size;j++)
            if(fscanf(f,"%lf", &nd_values[nd_intervention_value_count++])!=1)
                nd_fail("Invalid intervention value");
    }
    fclose(f); nd_log=fopen("trace.txt","w");
    if(!nd_log) nd_fail("Cannot create trace");
}
static int nd_intervention_for(int index) {
    for(int i=0;i<nd_count;i++) if(nd_targets[i]==index) return i;
    return -1;
}
static double nd_value(int line,int kind,double value,const char *dtype) {
    if(nd_index>=10000) nd_fail("Trace event limit exceeded");
    fprintf(nd_log,"%d %d %s 0 %.17g\n",line,kind,dtype,value);
    int index=nd_index++;
    int replacement=kind ? -1 : nd_intervention_for(index);
    if(replacement>=0) {
        if(nd_value_ranks[replacement]!=0) nd_fail("Scalar assignment requires a scalar donor");
        double donor=nd_values[nd_value_offsets[replacement]];
        fprintf(stderr,"ND_INTERVENTION\n");
        if(!strcmp(dtype,"int32") && (!isfinite(donor) || donor<INT_MIN || donor>INT_MAX || trunc(donor)!=donor))
            nd_fail("Invalid integer replacement");
        if(!strcmp(dtype,"float32") && isfinite(donor) && !isfinite((float)donor))
            nd_fail("Floating replacement overflow");
        return donor;
    }
    return value;
}
static void nd_write_array_event(int line,int kind,int rank,int rows,int cols,const double *values) {
    fprintf(nd_log,"%d %d float64 %d",line,kind,rank);
    if(rank==1) fprintf(nd_log," %d",rows);
    if(rank==2) fprintf(nd_log," %d %d",rows,cols);
    int size=rows*cols;
    for(int column=0;column<cols;column++)
        for(int row=0;row<rows;row++) fprintf(nd_log," %.17g",values[row*cols+column]);
    fprintf(nd_log,"\n");
}
static void nd_apply_array_intervention(int replacement,int rank,int rows,int cols,double *values) {
    if(replacement<0) return;
    int expected=rows*cols;
    if(nd_value_ranks[replacement]!=rank || nd_value_sizes[replacement]!=expected ||
       (rank>=1 && nd_value_dims[replacement][0]!=rows) ||
       (rank==2 && nd_value_dims[replacement][1]!=cols))
        nd_fail("Array assignment intervention shape mismatch");
    fprintf(stderr,"ND_INTERVENTION\n");
    int offset=nd_value_offsets[replacement];
    for(int column=0;column<cols;column++)
        for(int row=0;row<rows;row++) values[row*cols+column]=nd_values[offset++];
}
static nd_array nd_array_value(int line,int kind,nd_array value) {
    if(nd_index>=10000) nd_fail("Trace event limit exceeded");
    nd_write_array_event(line,kind,value.rank,value.rows,value.cols,value.data);
    int index=nd_index++;
    nd_apply_array_intervention(kind ? -1 : nd_intervention_for(index),
                                value.rank,value.rows,value.cols,value.data);
    return value;
}
#if defined(__cplusplus) && defined(ND_USE_EIGEN)
template <typename Derived>
static typename Derived::PlainObject nd_eigen_value(
    int line,int kind,const Eigen::DenseBase<Derived>& expression) {
    typename Derived::PlainObject value=expression;
    if(nd_index>=10000) nd_fail("Trace event limit exceeded");
    const bool vector=Derived::ColsAtCompileTime==1;
    int rank=vector ? 1 : 2;
    int rows=(int)value.rows(), cols=vector ? 1 : (int)value.cols();
    fprintf(nd_log,"%d %d float64 %d",line,kind,rank);
    if(rank==1) fprintf(nd_log," %d",rows);
    else fprintf(nd_log," %d %d",rows,cols);
    for(int column=0;column<cols;column++)
        for(int row=0;row<rows;row++) fprintf(nd_log," %.17g",value(row,column));
    fprintf(nd_log,"\n");
    int index=nd_index++;
    int replacement=kind ? -1 : nd_intervention_for(index);
    if(replacement>=0) {
        int expected=rows*cols;
        if(nd_value_ranks[replacement]!=rank || nd_value_sizes[replacement]!=expected ||
           nd_value_dims[replacement][0]!=rows ||
           (rank==2 && nd_value_dims[replacement][1]!=cols))
            nd_fail("Eigen assignment intervention shape mismatch");
        fprintf(stderr,"ND_INTERVENTION\n");
        int offset=nd_value_offsets[replacement];
        for(int column=0;column<cols;column++)
            for(int row=0;row<rows;row++) value(row,column)=nd_values[offset++];
    }
    return value;
}
#endif
'''


def walk(node):
    yield node
    for child in node.get("inner", []):
        yield from walk(child)


def _eigen_include() -> Path:
    candidates = [
        os.environ.get("EIGEN3_INCLUDE_DIR"),
        "/opt/homebrew/include/eigen3",
        "/usr/local/include/eigen3",
        "/usr/include/eigen3",
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "Eigen" / "Dense").is_file():
            return Path(candidate)
    raise RuntimeError(
        "Eigen headers were not found. Install Eigen or set EIGEN3_INCLUDE_DIR.")


def _same_length_alias(name: str, source: str) -> str:
    for offset in range(1000):
        if len(name) == 1:
            candidate = chr(ord("a") + offset % 26)
        else:
            suffix = format(offset, "x").zfill(len(name) - 1)
            candidate = ("n" + suffix)[-len(name):]
        if candidate != name and not re.search(rf"\b{re.escape(candidate)}\b", source):
            return candidate
    raise RuntimeError("Cannot create a temporary native AST function alias")


# Preserve spelling and byte offsets of non-code tokens in the temporary AST input.
_CPP_TOKENS = re.compile(
    r'(?P<directive>^[ \t]*\#(?:\\\r?\n|[^\n])*)'
    r'|//[^\n]*|/\*.*?\*/|R"(?P<tag>[^\s()\\]{0,16})\(.*?\)(?P=tag)"'
    r"""|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?P<identifier>\b[A-Za-z_]\w*)""",
    re.MULTILINE | re.DOTALL,
)


def _uses_eigen(source):
    return any(token.group("directive") and
               re.match(r'\s*#\s*include\s*[<"]Eigen/', token.group())
               for token in _CPP_TOKENS.finditer(source))


def _alias_identifiers(source, name, alias):
    return _CPP_TOKENS.sub(
        lambda token: alias if token.group("identifier") == name else token.group(), source)


class NativeRunner:
    def __init__(self, path: Path, name: str, directory: Path):
        self.directory = directory
        compiler = executable("c" if path.suffix.lower() == ".c" else "cpp")
        source = path.read_bytes()
        self.eigen = _uses_eigen(source.decode())
        include_args = ["-I", str(Path(__file__).parent), "-I", str(path.parent)]
        if self.eigen:
            eigen = _eigen_include()
            include_args.extend(["-DND_USE_EIGEN", "-I", str(eigen)])
            alias = _same_length_alias(name, source.decode())
            ast_source = directory / "ast-input.cpp"
            ast_source.write_text(_alias_identifiers(source.decode(), name, alias), encoding="utf-8")
            tree = json.loads(execute(
                [compiler, *include_args, "-Xclang", "-ast-dump=json", "-Xclang",
                 "-ast-dump-filter", "-Xclang", alias, "-fsyntax-only", str(ast_source)],
                cwd=directory, timeout=60))
            functions = [tree] if tree.get("kind") == "FunctionDecl" else []
        else:
            tree = json.loads(execute([compiler, *include_args, "-Xclang", "-ast-dump=json",
                                       "-fsyntax-only", str(path)], cwd=directory, timeout=60))
            functions = [n for n in tree.get("inner", []) if n.get("kind") == "FunctionDecl"
                         and n.get("name") == name and any(c.get("kind") == "CompoundStmt"
                         for c in n.get("inner", []))]
        if len(functions) != 1:
            raise ValueError("Native target must be one unambiguous top-level function definition")
        fn = functions[0]
        # Inspect declarations, not substrings in comments or names such as
        # second_value. References to the bundled nd_array API remain valid.
        if name.startswith("nd_") or any(
            node.get("kind", "").endswith("Decl") and node.get("name", "").startswith("nd_")
            for node in walk(fn)
        ):
            raise ValueError("The nd_ identifier prefix is reserved by the native backend")
        params = [n for n in fn["inner"] if n["kind"] == "ParmVarDecl"]
        types = [n["type"]["qualType"] for n in params]
        self.scalar = types == ["double"] and fn["type"]["qualType"].startswith("double (")
        self.vector = (types == ["const double *", "double *", "int"] and
                       fn["type"]["qualType"].startswith("void ("))
        if not self.scalar and not self.vector:
            raise ValueError("Native signatures: double kernel(double x), or "
                             "void kernel(const double *x, double *out, int n)")
        begin, end = fn["range"]["begin"]["offset"], fn["range"]["end"]["offset"]
        lineno = lambda offset: source[:offset].count(b"\n") + 1
        self.function_range = {"start": lineno(begin), "end": lineno(end)}
        body = next(n for n in fn["inner"] if n["kind"] == "CompoundStmt")
        changes = []

        def extent(node):
            a, b = node["range"]["begin"], node["range"]["end"]
            if "offset" not in a or "offset" not in b:
                raise ValueError("Macro-expanded assignments are unsupported")
            return a["offset"], b["offset"] + b["tokLen"]

        def statement_end(node):
            a, b = extent(node)
            if source[b-1:b] == b";":
                return a, b
            while b < len(source) and source[b:b+1] in b" \t\r\n":
                b += 1
            if source[b:b+1] != b";":
                raise ValueError("Expected standalone native statement")
            return a, b + 1

        def value_kind(dtype):
            if dtype in {"double", "float", "int"}:
                return "scalar"
            if dtype in {"nd_array", "struct nd_array"}:
                return "nd_array"
            if dtype in {"Eigen::ArrayXd", "Eigen::VectorXd", "Eigen::MatrixXd"}:
                return "eigen"
            return None

        def hook_text(text, dtype, line):
            kind = value_kind(dtype)
            if kind == "scalar":
                dtype_name = {"double": "float64", "float": "float32", "int": "int32"}[dtype]
                return f'{text}=({dtype})nd_value({line},0,(double)({text}),"{dtype_name}");'
            if kind == "nd_array":
                return f'{text}=nd_array_value({line},0,{text});'
            if kind == "eigen":
                return f'{text}=nd_eigen_value({line},0,{text});'
            raise ValueError(f"Unsupported assignment type: {dtype}")

        def instrument_write(target, start, end):
            dtype = target.get("type", {}).get("qualType", "")
            for part in walk(target):
                if part["kind"] not in {"DeclRefExpr", "ArraySubscriptExpr", "ImplicitCastExpr",
                                         "IntegerLiteral", "BinaryOperator", "ParenExpr"}:
                    raise ValueError("Native targets must be variables or side-effect-free array elements")
                if part.get("opcode") not in {None, "+", "-", "*"}:
                    raise ValueError("Unsupported target index expression")
            a, b = extent(target)
            text = source[a:b].decode()
            line = lineno(start)
            if any(part["kind"] == "ArraySubscriptExpr" for part in walk(target)):
                # The write can change its own index, e.g. a[a[0]] = 1.
                # Capture inside the lvalue so we preserve evaluation order
                # with respect to calls in the right-hand expression.
                if a != start or value_kind(dtype) != "scalar":
                    raise ValueError("Unsupported indexed assignment target")
                ptr = "nd_location"
                while ptr.encode() in source:
                    ptr += "_"
                return (f"{{{dtype} *{ptr}; *({ptr}=&({text}))" + source[b:end].decode()
                        + hook_text("*" + ptr, dtype, line) + "}")
            return "{" + source[start:end].decode() + hook_text(text, dtype, line) + "}"

        def reject_expression_writes(node):
            for sub in walk(node):
                if (sub.get("kind") == "CompoundAssignOperator" or
                        sub.get("opcode") in {"=", "++", "--"} or
                        sub.get("kind") in {"CXXOperatorCallExpr", "LambdaExpr"}):
                    raise ValueError("Nested writes or overloaded expressions are unsupported")

        def visit(node, parent=None):
            kind = node["kind"]
            if kind == "CXXOperatorCallExpr" and self.eigen:
                return
            if kind in {"CXXOperatorCallExpr", "LambdaExpr", "CXXNewExpr", "GotoStmt"}:
                raise ValueError(f"Unsupported native construct: {kind}")
            if kind == "ForStmt":
                # Loop initializer/update are control bindings, not observation sites.
                children = node.get("inner", [])
                for child in children[:-1]:
                    for sub in walk(child):
                        if sub.get("kind") == "CallExpr":
                            raise ValueError("Calls in native loop control are unsupported")
                visit(children[-1], node)
                return
            if kind == "CompoundAssignOperator" and node.get("opcode") not in {"+=", "-=", "*=", "/="}:
                raise ValueError(f"Unsupported assignment operator: {node.get('opcode')}")
            if kind in {"BinaryOperator", "CompoundAssignOperator"} and node.get("opcode") in {
                "=", "+=", "-=", "*=", "/="}:
                if parent is None or parent["kind"] not in {"CompoundStmt", "IfStmt", "WhileStmt", "ForStmt", "DoStmt"}:
                    raise ValueError("Assignments nested inside native expressions are unsupported")
                a, b = statement_end(node)
                target = node["inner"][0]
                # Nested assignment RHS needs its own observation boundary.
                reject_expression_writes(node["inner"][1])
                changes.append((a, b, instrument_write(target, a, b)))
                return
            if kind == "DeclStmt":
                a, b = statement_end(node)
                additions = []
                for decl in node.get("inner", []):
                    if decl.get("init"):
                        dtype = decl["type"]["qualType"]
                        observed_kind = value_kind(dtype)
                        if observed_kind is None and self.eigen and dtype.startswith("Eigen::Map<"):
                            continue
                        if len(node["inner"]) != 1 or observed_kind is None:
                            raise ValueError("Initialized native declarations require one real scalar variable")
                        if observed_kind == "scalar":
                            reject_expression_writes(decl)
                        additions.append(hook_text(decl["name"], dtype, lineno(a)))
                if additions:
                    changes.append((b, b, "".join(additions)))
                return
            if kind == "ReturnStmt":
                if self.vector:
                    raise ValueError("Array ABI kernels must return through fallthrough, not early return")
                a, b = statement_end(node)
                children = node.get("inner", [])
                if len(children) != 1:
                    raise ValueError("Native scalar kernel must return a value")
                reject_expression_writes(children[0])
                ra, rb = extent(children[0])
                changes.append((a, b, f'return nd_value({lineno(a)},1,({source[ra:rb].decode()}),"float64");'))
                return
            if kind == "UnaryOperator" and node.get("opcode") in {"++", "--"}:
                raise ValueError("Native increment updates are supported only in for-loop control")
            for child in node.get("inner", []):
                visit(child, node)

        visit(body)
        code = edits(source, changes)
        if self.scalar:
            driver = f'int main(void){{nd_init(); if(nd_rank!=0) nd_fail("Scalar kernel requires input_shape=[]"); {name}(nd_input[0]); fclose(nd_log);return 0;}}'
        else:
            driver = f'''int main(void){{nd_init(); if(nd_rank!=1) nd_fail("Array ABI requires a 1D input");
                int n=nd_dims[0]; double *out=(double*)calloc(n,sizeof(double)); {name}(nd_input,out,n);
                fprintf(nd_log,"{self.function_range['end']} 1 float64 1 %d",n);
                for(int i=0;i<n;i++) fprintf(nd_log," %.17g",out[i]); fprintf(nd_log,"\\n");
                fclose(nd_log); free(out);free(nd_input);return 0;}}'''
        generated = directory / ("kernel.c" if path.suffix.lower() == ".c" else "kernel.cpp")
        generated.write_text(RUNTIME + code + "\n" + driver, encoding="utf-8")
        self.binary = directory / ("kernel.exe" if os.name == "nt" else "kernel")
        math_lib = [] if os.name == "nt" else ["-lm"]
        execute([compiler, "-O0", "-g", *include_args,
                 str(generated), *math_lib, "-o", str(self.binary)],
                cwd=directory, timeout=60)

    def run(self, x, interventions):
        if np.asarray(x).ndim != (0 if self.scalar else 1):
            raise ValueError("Native scalar input_shape must be []; array ABI requires one dimension")
        write_request(self.directory, x, interventions)
        execute([str(self.binary)], cwd=self.directory, speculative=bool(interventions))
        return read_trace(self.directory, interventions)
