"""Levelized batched evaluation of FX-compiled circuits (ported from lmprog).

Standard FX execution issues one kernel per arithmetic op, so O(ops) kernel calls.
Levelized execution groups all ops of the same type at the same topological depth
into one gather / op / scatter over a register bank, so O(depth x op types) calls.
The arithmetic is identical; only how operations are issued to the device changes.

Execution model::

    regs[B, num_slots]                      one column per FX node output
    depth 0:   regs[:, sel_out] = x[:, sel_in]      (inputs, one gather)
               regs[:, const_slots] = const_vals    (constants, one fill)
    for each (depth d, op):
               regs[:, out] = op(regs[:, arg0], regs[:, arg1])

Supports graphs built from add, mul, sub and neg (the ops of probability-mode WMC
circuits); `compile_levelized` raises ValueError for any other op.
"""
from collections import defaultdict

import torch
import torch.fx as fx
import torch.nn as nn

from symprog.solvers.tensorization import SymbolicFxModule

__all__ = ["LevelizedModule", "compile_levelized"]

_BINARY_TARGETS = {torch.add, torch.mul, torch.sub}
_UNARY_TARGETS = {torch.neg}
_OP_CODE = {torch.add: 0, torch.mul: 1, torch.sub: 2, torch.neg: 3}
_CODE_OP = [torch.add, torch.mul, torch.sub, torch.neg]


class LevelizedModule(nn.Module):
    """Evaluates a circuit with a register bank and one batched op per (depth, op type)
    group. Called as `mod(x)` with `x[..., D]` ordered as `input_symbols` (1-d or 2-d)."""

    def __init__(
        self,
        num_slots: int,
        output_slot: int,
        input_symbols: list[str],
        sel_out: list[int],
        sel_in: list[int],
        const_slots: list[int],
        const_vals: list[float],
        group_op_codes: list[int],
        group_data: list[tuple],
    ):
        super().__init__()
        self.num_slots = num_slots
        self.output_slot = int(output_slot)
        self.input_symbols = input_symbols
        self.n_groups = len(group_op_codes)

        self.register_buffer("sel_out", torch.tensor(sel_out, dtype=torch.long))
        self.register_buffer("sel_in", torch.tensor(sel_in, dtype=torch.long))
        self.has_consts = bool(const_slots)
        if self.has_consts:
            self.register_buffer("const_slots", torch.tensor(const_slots, dtype=torch.long))
            self.register_buffer("const_vals", torch.tensor(const_vals, dtype=torch.get_default_dtype()))

        for gid, (out_s, arg0_s, arg1_s) in enumerate(group_data):
            self.register_buffer(f"_g{gid}_out", torch.tensor(out_s, dtype=torch.long))
            self.register_buffer(f"_g{gid}_arg0", torch.tensor(arg0_s, dtype=torch.long))
            if arg1_s is not None:
                self.register_buffer(f"_g{gid}_arg1", torch.tensor(arg1_s, dtype=torch.long))
        self._group_ops = [_CODE_OP[c] for c in group_op_codes]
        self._group_is_bin = [d[2] is not None for d in group_data]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        regs = x.new_empty(x.shape[0], self.num_slots)
        if self.sel_out.numel() > 0:
            regs[:, self.sel_out] = x[:, self.sel_in]
        if self.has_consts:
            regs[:, self.const_slots] = self.const_vals.to(regs.dtype).unsqueeze(0).expand(x.shape[0], -1)
        for gid in range(self.n_groups):
            out = getattr(self, f"_g{gid}_out")
            arg0 = regs[:, getattr(self, f"_g{gid}_arg0")]
            if self._group_is_bin[gid]:
                regs[:, out] = self._group_ops[gid](arg0, regs[:, getattr(self, f"_g{gid}_arg1")])
            else:
                regs[:, out] = self._group_ops[gid](arg0)
        result = regs[:, self.output_slot]
        return result.squeeze(0) if squeeze else result

    @property
    def n_kernel_calls(self) -> int:
        return int(self.sel_out.numel() > 0) + int(self.has_consts) + self.n_groups


def compile_levelized(sfx: SymbolicFxModule) -> LevelizedModule:
    """Converts a module from `Solver.tensorize()` (single output, packed input, last
    dimension dropped) into a `LevelizedModule` computing the same function."""
    gm = sfx.gm
    slot: dict[fx.Node, int] = {}
    depth: dict[fx.Node, int] = {}
    sel_out, sel_in, const_slots, const_vals = [], [], [], []
    groups: dict[tuple, list] = defaultdict(list)

    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        slot[node] = len(slot)
        if node.op == "get_attr":
            depth[node] = 0
            val = getattr(gm, node.target)
            if val.numel() != 1:
                raise ValueError(f"Non-scalar constant {node.target} (shape {tuple(val.shape)})")
            const_slots.append(slot[node])
            const_vals.append(float(val))
            continue
        if node.op != "call_function":
            raise ValueError(f"Unsupported FX node {node.op} ({node})")
        if node.target is torch.select:
            depth[node] = 0
            sel_out.append(slot[node])
            sel_in.append(int(node.args[2]))
            continue
        if node.target not in _OP_CODE:
            raise ValueError(f"Unsupported FX op {node.target!r}; supported: {list(_OP_CODE)}")
        args = [a for a in node.args if isinstance(a, fx.Node)]
        if len(args) != len(node.args):
            raise ValueError(f"Non-node argument in {node} (args {node.args})")
        depth[node] = 1 + max(depth[a] for a in args)
        expected = 2 if node.target in _BINARY_TARGETS else 1
        if len(args) != expected:
            raise ValueError(f"Unexpected arity for {node.target!r}: {len(args)}")
        groups[(depth[node], _OP_CODE[node.target])].append(
            (slot[node], slot[args[0]], slot[args[1]] if expected == 2 else None)
        )

    group_op_codes, group_data = [], []
    for (d, code) in sorted(groups):
        items = groups[(d, code)]
        group_op_codes.append(code)
        group_data.append((
            [i[0] for i in items],
            [i[1] for i in items],
            [i[2] for i in items] if items[0][2] is not None else None,
        ))

    out_arg = next(n for n in gm.graph.nodes if n.op == "output").args[0]
    if not isinstance(out_arg, fx.Node):
        raise ValueError(f"Multi-output graphs are not supported (got {type(out_arg)})")
    if sfx.keep_last_dim:
        raise ValueError("Modules built with keep_last_dim=True are not supported")

    return LevelizedModule(
        num_slots=len(slot),
        output_slot=slot[out_arg],
        input_symbols=sfx.input_symbols,
        sel_out=sel_out,
        sel_in=sel_in,
        const_slots=const_slots,
        const_vals=const_vals,
        group_op_codes=group_op_codes,
        group_data=group_data,
    )
