"""Tree-sitter MATLAB syntax extraction, executed by GNU Octave (not MATLAB)."""
from __future__ import annotations

from pathlib import Path

from . import executable
from .common import edits, execute, read_trace, write_request

LOAD = '''function x = nd_load()
global nd_log nd_index nd_targets nd_donors nd_ranks nd_shapes nd_inputrank;
f=fopen('request.txt','r');
nd_inputrank=str2double(fgetl(f)); dims=sscanf(fgetl(f),'%d')';
values=sscanf(fgetl(f),'%f');
if nd_inputrank==0; x=values(1);
elseif nd_inputrank==1; x=reshape(values,[dims(1),1]);
else; x=reshape(values,dims); end
n=str2double(fgetl(f)); nd_targets=zeros(1,n); nd_donors=cell(1,n);
nd_ranks=zeros(1,n); nd_shapes=cell(1,n);
for i=1:n
  nd_targets(i)=str2double(fgetl(f)); nd_ranks(i)=str2double(fgetl(f));
  nd_shapes{i}=sscanf(fgetl(f),'%d')';
  nd_donors{i}=sscanf(fgetl(f),'%f');
end
fclose(f); nd_index=0; nd_log=fopen('trace.txt','w');
end
'''
POINT = '''function v = nd_point(line,kind,v)
global nd_log nd_index nd_targets nd_donors nd_ranks nd_shapes nd_inputrank;
if ~(isa(v,'double') || isa(v,'single')) || ~isreal(v) || isempty(v) || ndims(v)>2
  error('Only nonempty real single/double scalar/vector/matrix observations are supported');
end
if nd_index>=10000; error('Trace event limit exceeded'); end
if isscalar(v); rank=0; dims=[];
elseif nd_inputrank==1 && iscolumn(v); rank=1; dims=numel(v);
else; rank=2; dims=size(v); end
if isa(v,'single'); dtype='float32'; else; dtype='float64'; end
fprintf(nd_log,'%d %d %s %d',line,kind,dtype,rank);
fprintf(nd_log,' %d',dims); fprintf(nd_log,' %.17g',double(v(:))); fprintf(nd_log,'\\n');
if kind==0
  for i=1:numel(nd_targets)
    if nd_targets(i)~=nd_index; continue; end
    if nd_ranks(i)~=rank || (rank>0 && ~isequal(nd_shapes{i},dims))
      error('Intervention shape mismatch');
    end
    fprintf(2,'ND_INTERVENTION\\n');
    v=cast(reshape(nd_donors{i},size(v)),class(v));
    if any(isfinite(nd_donors{i}(:)) & ~isfinite(v(:)))
      error('Floating replacement overflow');
    end
  end
end
nd_index=nd_index+1;
end
'''


def walk(node):
    yield node
    for child in node.named_children:
        yield from walk(child)


class OctaveRunner:
    def __init__(self, path: Path, name: str, directory: Path):
        try:
            from tree_sitter import Language, Parser
            import tree_sitter_matlab
        except ImportError as exc:
            raise RuntimeError(
                "Install numerical-diff[octave] for .m parsing, then run "
                "`numerical-diff doctor --backend octave`"
            ) from exc
        self.octave = executable("octave")
        self.directory = directory
        source = path.read_bytes()
        tree = Parser(Language(tree_sitter_matlab.language())).parse(source)
        if tree.root_node.has_error:
            raise ValueError("Cannot parse .m source with the MATLAB grammar")
        functions = [n for n in walk(tree.root_node) if n.type == "function_definition"]
        if len(functions) != 1 or functions[0].child_by_field_name("name").text.decode() != name:
            raise ValueError("Octave backend requires one standalone named function")
        fn = functions[0]
        outputs = next((n for n in fn.named_children if n.type == "function_output"), None)
        args = next((n for n in fn.named_children if n.type == "function_arguments"), None)
        if (outputs is None or len(outputs.named_children) != 1 or
                outputs.named_children[0].type != "identifier" or args is None or
                len(args.named_children) != 1 or args.named_children[0].type != "identifier"):
            raise ValueError("Octave target requires exactly one named input and one named output")
        result = outputs.named_children[0].text.decode()
        self.function_range = {"start": fn.start_point.row + 1, "end": fn.end_point.row + 1}
        changes = []
        forbidden = {"global_operator", "persistent_operator", "command", "class_definition",
                     "try_statement", "parfor_statement", "spmd_statement"}
        for node in walk(fn):
            if node.type == "identifier" and node.text.startswith(b"nd_"):
                raise ValueError("The nd_ identifier prefix is reserved by the Octave backend")
            if node.type in forbidden:
                raise ValueError(f"Unsupported Octave construct: {node.type}")
            if node.type == "assignment":
                target = node.child_by_field_name("left")
                if target.type != "identifier":
                    raise ValueError("Octave observations require whole-variable assignments, not indexing or unpacking")
                var = target.text.decode()
                changes.append((node.end_byte, node.end_byte,
                                f"; {var}=nd_point({node.start_point.row+1},0,{var})"))
            if node.type == "return_statement":
                changes.append((node.start_byte, node.start_byte,
                                f"nd_point({node.start_point.row+1},1,{result}); "))
        # Function 'end' is an unnamed syntax token, distinct from nested block endings.
        terminator = next((n for n in reversed(fn.children) if n.type == "end"), None)
        if terminator is None:
            raise ValueError("Octave functions must have an explicit closing end")
        changes.append((terminator.start_byte, terminator.start_byte,
                        f"nd_point({terminator.start_point.row+1},1,{result});\n"))
        (directory / f"{name}.m").write_text(edits(source, changes), encoding="utf-8")
        (directory / "nd_load.m").write_text(LOAD, encoding="utf-8")
        (directory / "nd_point.m").write_text(POINT, encoding="utf-8")
        (directory / "nd_run.m").write_text(
            f"nd_x=nd_load(); nd_result={name}(nd_x); global nd_log; fclose(nd_log);\n", encoding="utf-8")

    def run(self, x, interventions):
        write_request(self.directory, x, interventions)
        execute([self.octave, "--no-init-file", "--no-site-file", "--quiet", "--no-gui", "nd_run.m"],
                cwd=self.directory, speculative=bool(interventions))
        return read_trace(self.directory, interventions)
