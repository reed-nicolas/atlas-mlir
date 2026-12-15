"""Lift proved source constants without using example inputs."""

import operator

import numpy as np
import torch
from torch.export.graph_signature import InputKind, InputSpec, TensorArgument
from torch.fx import Node, map_arg

from .reference_eval.constant_rows import (
    ALIAS_EDGES, CONSTANT_EDGES, CONSTANT_ROWS, _FRESH, check_constant_row, tensor_record,
)


def _possibly_written(graph):
    """Conservatively follow alias returns and mark storage passed to a writer."""
    origins, written = {}, set()

    def sources(value):
        roots = set()
        map_arg(value, lambda node: roots.update(origins[node]))
        return roots

    for node in graph.nodes:
        origins[node] = {node}
        if node.op != "call_function":
            continue
        schema = getattr(node.target, "_schema", None)
        if schema is None:
            roots = sources((node.args, node.kwargs))
            if node.target is not operator.getitem:
                written.update(roots)
            origins[node].update(roots)
            continue
        # PT2 reload can lose storage identity, and schemas omit some aliases.
        if str(node.target) not in _FRESH:
            origins[node].update(sources((node.args, node.kwargs)))
        for i, argument in enumerate(schema.arguments):
            if argument.alias_info is not None and argument.alias_info.is_write:
                value = node.args[i] if i < len(node.args) else node.kwargs.get(argument.name)
                written.update(sources(value))
    return {node for node, roots in origins.items() if roots & written}


def _resolve_args(value, proved):
    if isinstance(value, Node):
        return proved[value]
    if isinstance(value, (tuple, list)):
        return [_resolve_args(item, proved) for item in value]
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    if isinstance(value, (torch.layout, torch.memory_format)):
        return str(value).removeprefix("torch.")
    if type(value) in (int, float, str, bool, type(None)):
        return value
    raise ValueError("constant argument is not a literal or proved source result")


def prove_constants(graph, retained=(), *, mutable=None):
    """Evaluate only operations with a bounded, immutable constructor ancestry."""
    if mutable is None:
        mutable = _possibly_written(graph)
    proved, backing = {}, {}

    for node in graph.nodes:
        target = str(node.target)
        if (node.op != "call_function" or target not in CONSTANT_ROWS | CONSTANT_EDGES or node in mutable
                or any(operand not in proved for operand in node.all_input_nodes)):
            continue
        meta = node.meta.get("val")
        if not isinstance(meta, torch.Tensor) or not meta.is_contiguous():
            continue
        try:
            proved[node] = check_constant_row(target, _resolve_args(node.args, proved),
                {key: _resolve_args(value, proved) for key, value in node.kwargs.items()},
                dict(dtype=str(meta.dtype), shape=tuple(meta.shape), device=str(meta.device)))
        except (ValueError, OverflowError, IndexError):
            # Keep the original computation when its source proof refuses it.
            continue
        size = meta.untyped_storage().nbytes()
        if target in ALIAS_EDGES and node.all_input_nodes:
            parent = node.all_input_nodes[0]
            if proved[parent].dtype == proved[node].dtype and not node.kwargs.get("copy", False):
                size = max(size, backing[parent])
        backing[node] = size
    # A new dense allocation can only replace an exposed view when its
    # complete storage geometry survives. Internal views may still fold.
    retained = {site for site, _ in retained}
    geometry_changes = {
        node for node in proved if (meta := node.meta["val"]).storage_offset() != 0
        or backing[node] != meta.numel() * meta.element_size()
    }
    while exposed := {node for node in geometry_changes if node in proved
                      and (node.name in retained or any(user not in proved for user in node.users))}:
        for node in tuple(proved):
            if node in exposed or any(operand not in proved for operand in node.all_input_nodes):
                del proved[node]
    return proved


def fold_constants(saved, retained, proved):
    """Turn observable endpoints of closed source computations into immutable bindings."""
    graph = saved.graph
    if not proved:
        return {}
    retained = {site for site, _ in retained}
    specs = saved.graph_signature.input_specs
    first_user = next((i for i, spec in enumerate(specs) if spec.kind == InputKind.USER_INPUT), len(specs))
    boundary = next(node for node in graph.nodes
                    if node.op != "placeholder" or first_user < len(specs) and node.name == specs[first_user].arg.name)
    receipt = {}
    for node, value in proved.items():
        site = node.name
        receipt[site] = dict(target=str(node.target), operands=[arg.name for arg in node.all_input_nodes],
                             **tensor_record(value))
        if site not in retained and all(user in proved for user in node.users):
            continue
        target = f"_atlas_constant_{site}"
        if target in saved.constants or target in saved.state_dict:
            raise ValueError("constant binding name collides with original state")
        meta = node.meta["val"]
        storage = torch.from_numpy(np.array(value.raw, copy=True, order="C")).view(meta.dtype)
        constant = torch.empty_strided(tuple(meta.shape), tuple(meta.stride()), dtype=meta.dtype)
        constant.copy_(storage)
        if constant.reshape(-1).view(torch.uint8).numpy().tobytes() != value.raw.tobytes():
            raise ValueError(f"constant materialization differs at {site}")
        original_users = tuple(node.users)
        with graph.inserting_before(boundary):
            binding = graph.placeholder(target)
        binding.meta["val"] = meta
        old_name = node.name
        node.name = f"{binding.name}_folded"
        binding.name = old_name
        specs.insert(first_user, InputSpec(InputKind.CONSTANT_TENSOR, TensorArgument(binding.name), target))
        first_user += 1
        saved.constants[target] = constant
        receipt[site]["binding"] = target
        for user in original_users:
            user.replace_input_with(node, binding)
    for node in reversed(proved):
        if node.users:
            raise ValueError("constant cone retains an unbound user")
        graph.erase_node(node)
    graph.lint()
    saved.graph_module.recompile()
    return receipt


def fold_math(saved, directory):
    """Lift closed FP32 math, including an exact scale and its narrowing cast."""
    from merlin.compiler.normalize.constants import fold_stored
    from merlin.runtime.host_math_supplier import HostMath
    from atlas_mlir.deployment_stages import _host_math
    from .reference_eval.constant_rows import MATH_ROWS, math_identity, _MAX_ELEMENTS
    from .reference_eval.evaluator import Tensor, _call, concat_axis

    unary = set(MATH_ROWS)
    casts = {"aten.to.dtype", "aten.to.device", "aten._to_copy.default"}
    operations = unary | casts | {"aten.cat.default", "aten.mul.Tensor"}
    if not any(str(n.target) in unary for n in saved.graph.nodes):
        return {}
    supplier = config = None

    def scale(node):
        return (str(node.target) == "aten.mul.Tensor" and len(node.args) == 2
                and type(node.args[1]) is float and node.args[1] == 1.0
                and isinstance(node.args[0], Node) and str(node.args[0].target) in {"aten.sin.default", "aten.cos.default"})

    def endpoint(node):
        return (str(node.target) in unary or scale(node)
                or str(node.target) in casts and node.args and scale(node.args[0])
                and getattr(node.meta.get("val"), "dtype", None) == torch.bfloat16)

    def dense(tensor):
        return (isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu"
                and tensor.layout == torch.strided and tensor.is_contiguous()
                and all(type(n) is int and n > 0 for n in tensor.shape)
                and tensor.numel() <= _MAX_ELEMENTS and tensor.storage_offset() == 0
                and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size())

    def read(node, data):
        meta = node.meta.get("val")
        if (dense(data) and dense(meta) and data.dtype == meta.dtype == torch.float32
                and data.shape == meta.shape and not data.is_neg()):
            raw = data.detach().numpy()
            if np.isfinite(raw).all():
                return Tensor(raw, "f32")

    def evaluate(node, values):
        nonlocal supplier, config
        meta = node.meta.get("val")
        target = str(node.target)
        if not dense(meta) or meta.dtype != (torch.bfloat16 if target in casts and endpoint(node) else torch.float32):
            return None
        if any(values[arg].dtype not in {"i64", "f32"} for arg in node.all_input_nodes):
            return None
        if supplier is None:
            config = _host_math(directory)
            supplier = HostMath(config["build_dir"])
        try:
            args = _resolve_args(node.args, values)
            kwargs = {k: _resolve_args(v, values) for k, v in node.kwargs.items()}
            if target == "aten.cat.default":
                if any(v.dtype != "f32" for v in args[0]) or sum(v.raw.size for v in args[0]) != meta.numel():
                    return None
                axis = concat_axis(args, kwargs, meta.ndim)
                result = Tensor(np.concatenate([v.raw for v in args[0]], axis=axis), "f32")
            elif target == "aten.mul.Tensor":
                from .reference_eval.host import _operand

                if kwargs or len(args) != 2 or not isinstance(args[0], Tensor):
                    return None
                if not isinstance(args[1], Tensor) and type(args[1]) is not float:
                    return None
                a, b = (_operand(arg, "f32") for arg in args)
                if np.broadcast_shapes(a.shape, b.shape) != tuple(meta.shape):
                    return None
                result = Tensor(np.multiply(a, b, dtype=np.float32), "f32")
            elif target in unary:
                if kwargs or len(args) != 1 or args[0].dtype != "f32":
                    return None
                raw = args[0].raw
                words = (supplier.call_bits(MATH_ROWS[target], int(word)) for word in raw.flat)
                result = Tensor(np.fromiter(words, dtype=np.uint32, count=raw.size).reshape(raw.shape), "f32")
            else:
                result = _call(target, args, kwargs)
        except (ValueError, OverflowError, IndexError):
            return None
        if (result.raw.shape != tuple(meta.shape) or result.dtype != ("f32" if meta.dtype == torch.float32 else "bf16")
                or result.dtype == "f32" and not np.isfinite(result.raw.view(np.float32)).all()):
            return None
        return result

    def lift(rows, roots):
        functions = sorted({MATH_ROWS[str(n.target)] for n in rows if str(n.target) in unary})
        return dict(inputs={n.name: tensor_record(v) for n, v in roots.items()},
                    supplier=math_identity(config), functions=functions,
                    rows=fold_constants(saved, (), rows))

    mutable = _possibly_written(saved.graph)
    return fold_stored(saved, prove_constants(saved.graph, mutable=mutable), mutable,
                       operations=operations, endpoint=endpoint, read=read, evaluate=evaluate, lift=lift)
