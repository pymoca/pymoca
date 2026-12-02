"""Stream connector semantics: inStream() and actualStream() expansion (MLS 15.2, 15.3)."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import TYPE_CHECKING

from . import ModelicaSemanticError
from ._connection_sets import (
    ConnectionSet,
    SetKey,
    connector_groups,
    is_literal,
    part_sizes,
    set_key,
    slice_values,
    sum_terms,
    unique_sets,
)
from ._listener import logger
from .. import ast

if TYPE_CHECKING:
    from .instance import InstanceClass

# Regularization of max(flow, 0) in the mixing formula (MLS 15.2)
EPS = 1e-15

_OPERATORS = ("inStream", "actualStream")


def expand_stream_operators(
    flat_class: InstanceClass, stream_connections: dict[SetKey, ConnectionSet]
) -> None:
    """Expand inStream() and actualStream(), and add the outside stream equations (MLS 15.2).

    Operators on connectors that also appear in connects left in for- or if-equations stay
    unexpanded, since their connection sets are incomplete.
    """
    nested = set()
    for eq in flat_class.equations:
        _collect_nested_connectors(eq, nested)
    expander = _StreamExpander(flat_class.symbols, stream_connections, nested)
    for name in ("equations", "initial_equations", "statements", "initial_statements"):
        setattr(flat_class, name, expander.rewrite(getattr(flat_class, name)))
    for sym in flat_class.symbols.values():
        for attr in ast.Symbol.ATTRIBUTES:
            if hasattr(sym, attr):
                setattr(sym, attr, expander.rewrite(getattr(sym, attr)))
    flat_class.equations.extend(expander.outside_equations())
    for name in sorted(expander.unexpanded):
        logger.warning(f"Stream operator on {name} left unexpanded: connection set not supported")
    for name in sorted(expander.unknown_outside):
        logger.warning(f"Stream equation for {name} not generated: connection set not supported")


def _collect_nested_connectors(node, names: set[str]) -> None:
    if isinstance(node, ast.ConnectClause):
        names.update((node.left.name, node.right.name))
    elif isinstance(node, ast.ForEquation):
        for eq in node.equations:
            _collect_nested_connectors(eq, names)
    elif isinstance(node, (ast.IfEquation, ast.WhenEquation)):
        for block in node.blocks:
            for eq in block:
                _collect_nested_connectors(eq, names)


def _call(name: str, *operands) -> ast.Expression:
    return ast.Expression(operator=ast.ComponentRef(name=name), operands=list(operands))


def _with_last_index(ref: ast.ComponentRef, last: list) -> ast.ComponentRef:
    """Copy of a flat ref with the subscript of its last name part replaced."""
    new = copy.deepcopy(ref)
    new.indices = new.indices[:-1] + [copy.deepcopy(last)]
    return new


def _unsupported_subscript(subscript, size: int | None) -> bool:
    """Whether a non-literal subscript of a dimension cannot be expanded element-wise."""
    return size is None or (
        isinstance(subscript, ast.Slice) and slice_values(subscript, size) is None
    )


class _StreamExpander:
    def __init__(self, symbols: dict, sets: dict[SetKey, ConnectionSet], nested: set[str]):
        self._symbols = symbols
        self._sets = sets
        self._nested = nested
        self.unexpanded: set[str] = set()
        self.unknown_outside: set[str] = set()
        self._flows: dict[str, list[str]] = {}
        stream_parents, other_parents = set(), set()
        for name, sym in symbols.items():
            if "flow" in sym.prefixes:
                self._flows.setdefault(ast.rpartition_name(name)[0], []).append(name)
            elif "stream" in sym.prefixes and sym.type.name != "Real":
                raise ModelicaSemanticError(f"Stream variable {name} must be a subtype of Real")
            parts = ast.split_name(name)
            parents = stream_parents if "stream" in sym.prefixes else other_parents
            parents.update(".".join(parts[:k]) for k in range(1, len(parts)))
        # Components holding only stream variables: records of structured stream variables
        self._stream_records = stream_parents - other_parents
        connectors = {self._connector(n) for n, sym in symbols.items() if "stream" in sym.prefixes}
        for connector in sorted(connectors):
            found = len(self._flows.get(connector, []))
            if found != 1:
                raise ModelicaSemanticError(
                    f"Connector {connector} with a stream variable must have exactly one flow"
                    f" variable, found {found}"
                )
            (flow_name,) = self._flows[connector]
            # Only the last index group holds the variable's own dimensions
            if part_sizes(symbols, flow_name)[-1]:
                raise ModelicaSemanticError(
                    f"Flow variable {flow_name} of a connector with a stream variable"
                    " must be a scalar"
                )
            if symbols[flow_name].type.name != "Real":
                raise ModelicaSemanticError(
                    f"Flow variable {flow_name} of a connector with a stream variable"
                    " must be a subtype of Real"
                )
        whole = {key: self._whole_array_key(key) for key in sets}
        self._whole_keys = {key for key, is_whole in whole.items() if is_whole}
        # Names connected as inside connectors under a non-literal connector subscript
        self._array_connected = {key[0] for key in self._whole_keys if key[2]}
        # Names connected both under a non-literal and an element subscript: neither set is complete
        self._overlapping = {key[0] for key, is_whole in whole.items() if not is_whole} & {
            key[0] for key, is_whole in whole.items() if is_whole
        }

    def _whole_array_key(self, key: SetKey) -> bool:
        """Whether a set key has an arrayed connector name part not fully subscripted by literals."""
        return any(
            sizes and (len(subs) != len(sizes) or not all(isinstance(i, int) for i in subs))
            for subs, sizes in zip(key[1], part_sizes(self._symbols, key[0]))
        )

    def _connector(self, name: str) -> str:
        """Connector of a stream variable, also for an element of a structured one."""
        connector = ast.rpartition_name(name)[0]
        while connector not in self._flows and connector in self._stream_records:
            connector = ast.rpartition_name(connector)[0]
        return connector

    def _flow(self, stream_ref: ast.ComponentRef) -> ast.ComponentRef:
        """Ref to the flow variable in the connector of a stream variable (MLS 15.1)."""
        connector = self._connector(stream_ref.name)
        flow = copy.deepcopy(stream_ref)
        depth = len(ast.split_name(stream_ref.name)) - len(ast.split_name(connector))
        flow.indices = flow.indices[: max(len(flow.indices) - depth, 0)] + [[None]]
        (flow.name,) = self._flows[connector]
        return flow

    def _incomplete(self, name: str) -> bool:
        """Whether a stream variable's connector is in a connect not expanded yet."""
        parts = ast.split_name(name)
        return any(".".join(parts[:k]) in self._nested for k in range(1, len(parts)))

    def _unknown_set(self, connected: ConnectionSet) -> bool:
        """Whether a connection set may be missing members, or has no mixing formula.

        The weighted mix of 3 or more members needs each to be one scalar connector.
        """
        return any(self._incomplete(k[0]) or k[0] in self._overlapping for k in connected) or (
            len(connected) > 2 and not self._whole_keys.isdisjoint(connected)
        )

    def _unexpanded(self, op: str, ref: ast.ComponentRef) -> ast.Expression:
        self.unexpanded.add(ref.name)
        return _call(op, copy.deepcopy(ref))

    def in_stream(self, ref: ast.ComponentRef):
        """Expansion of inStream(ref), or the unexpanded call if the set is not known."""
        return self._expand("inStream", ref, self._in_stream_element)

    def actual_stream(self, ref: ast.ComponentRef):
        """Expansion of actualStream(ref) (MLS 15.3)."""
        return self._expand("actualStream", ref, self._actual_stream_element)

    def _expand(self, op: str, ref: ast.ComponentRef, element: Callable):
        """Expansion of a stream operator, element-wise over non-literal connector subscripts."""
        if self._incomplete(ref.name):
            return self._unexpanded(op, ref)
        if set_key(ref, True) in self._sets:
            return element(ref)
        sizes = part_sizes(self._symbols, ref.name)
        groups = connector_groups(ref, sizes)
        if groups is None or ref.name in self._array_connected:
            return self._unexpanded(op, ref)
        non_literal = [
            (i, sizes[k][j])
            for k, g in enumerate(groups[:-1])
            if sizes[k]
            for j, i in enumerate(g)
            if not is_literal(i)
        ]
        if not non_literal:
            return element(ref)
        if any(_unsupported_subscript(i, size) for i, size in non_literal):
            return self._unexpanded(op, ref)
        return self._elementwise(ref, groups, sizes, element)

    def _elementwise(self, ref: ast.ComponentRef, groups: list, sizes: list, element: Callable):
        """Array (whole dimension or range) or if-chain (expression subscript) of expansions."""
        for k, group in enumerate(groups[:-1]):
            for j, subscript in enumerate(group):
                if not sizes[k] or is_literal(subscript):
                    continue
                is_range = subscript is None or isinstance(subscript, ast.Slice)
                values = (
                    slice_values(subscript, sizes[k][j])
                    if isinstance(subscript, ast.Slice)
                    else range(1, sizes[k][j] + 1)
                )
                assert values is not None
                elements = []
                for value in values:
                    element_groups = copy.deepcopy(groups)
                    element_groups[k][j] = ast.Primary(value=value)
                    elements.append(self._elementwise(ref, element_groups, sizes, element))
                if is_range or not elements:
                    return ast.Array(values=elements)
                conditions = [
                    ast.Expression(
                        operator="==", operands=[copy.deepcopy(subscript), ast.Primary(value=v)]
                    )
                    for v in range(1, len(elements))
                ]
                if not conditions:
                    return elements[0]
                return ast.IfExpression(conditions=conditions, expressions=elements)
        element_ref = copy.deepcopy(ref)
        element_ref.indices = groups
        return element(element_ref)

    def _in_stream_element(self, ref: ast.ComponentRef):
        """inStream(ref) for a ref with literal connector subscripts."""
        key = set_key(ref, True)
        connected = self._sets.get(key)
        if connected is None:
            return copy.deepcopy(ref)
        if self._unknown_set(connected):
            return self._unexpanded("inStream", ref)
        return self._mix(connected, key, ref.indices[-1] if ref.indices else [None])

    def _actual_stream_element(self, ref: ast.ComponentRef):
        positive = ast.Expression(operator=">", operands=[self._flow(ref), ast.Primary(value=0)])
        return ast.IfExpression(
            conditions=[positive],
            expressions=[self._in_stream_element(ref), copy.deepcopy(ref)],
        )

    def _mix(self, connected: ConnectionSet, exclude: SetKey, subscript: list):
        """Mixing of all members of a connection set except one (MLS 15.2)."""
        inside = [
            _with_last_index(ref, subscript)
            for key, (ref, is_inside) in connected.items()
            if is_inside and key != exclude
        ]
        outside = [
            _with_last_index(ref, subscript)
            for key, (ref, is_inside) in connected.items()
            if not is_inside and key != exclude
        ]
        if not inside and not outside:
            return _with_last_index(connected[exclude][0], subscript)
        if len(inside) == 1 and not outside:
            return inside[0]
        if not inside and len(outside) == 1:
            return self.in_stream(outside[0])
        weights = [
            _call(
                "max",
                ast.Expression(operator="-", operands=[self._flow(h)]),
                ast.Primary(value=EPS),
            )
            for h in inside
        ] + [_call("max", self._flow(h), ast.Primary(value=EPS)) for h in outside]
        streams = inside + [self.in_stream(h) for h in outside]
        numerator = sum_terms(
            [ast.Expression(operator="*", operands=[w, h]) for w, h in zip(weights, streams)]
        )
        return ast.Expression(operator="/", operands=[numerator, sum_terms(copy.deepcopy(weights))])

    def outside_equations(self) -> list[ast.Equation]:
        """Equations for the stream variables of the outside connectors in each set."""
        equations = []
        for connected in unique_sets(self._sets):
            if len(connected) < 2:
                continue
            outside = {key: ref for key, (ref, is_inside) in connected.items() if not is_inside}
            refs = list(outside.values())
            if self._unknown_set(connected):
                self.unknown_outside.update(ref.name for ref in refs)
                continue
            if len(refs) == len(connected) and all(
                set_key(ref, True) not in self._sets for ref in refs
            ):
                # No connection from outside: the mirrored mixing equations are singular
                logger.warning(
                    "Stream variables of connectors "
                    + ", ".join(ref.name for ref in refs)
                    + " are only equated, since nothing is connected to them from outside"
                )
                equations.extend(
                    ast.Equation(left=copy.deepcopy(a), right=copy.deepcopy(b))
                    for a, b in zip(refs, refs[1:])
                )
                continue
            for key, ref in outside.items():
                right = self._mix(connected, key, ref.indices[-1])
                equations.append(ast.Equation(left=copy.deepcopy(ref), right=right))
        return equations

    def _expand_call(self, expr: ast.Expression):
        """Expansion of an inStream() or actualStream() call, or None for another expression."""
        op = expr.operator
        if not isinstance(op, ast.ComponentRef) or op.child or len(expr.operands) != 1:
            return None
        if op.name not in _OPERATORS:
            return None
        (ref,) = expr.operands
        if not isinstance(ref, ast.ComponentRef):
            raise ModelicaSemanticError(f"Argument of {op.name}() must be a component reference")
        sym = self._symbols.get(ref.name)
        if sym is None or "stream" not in sym.prefixes:
            raise ModelicaSemanticError(
                f"Argument {ref.name} of {op.name}() is not a stream variable"
            )
        if op.name == "inStream":
            return self.in_stream(ref)
        return self.actual_stream(ref)

    def rewrite(self, node):
        """Rewrite stream operator calls in place, returning the node or its replacement."""
        if isinstance(node, list):
            for i, item in enumerate(node):
                node[i] = self.rewrite(item)
        elif isinstance(node, ast.Expression):
            expanded = self._expand_call(node)
            if expanded is not None:
                return expanded
            self.rewrite(node.operands)
        elif isinstance(node, ast.IfExpression):
            self.rewrite(node.conditions)
            self.rewrite(node.expressions)
        elif isinstance(node, ast.Array):
            self.rewrite(node.values)
        elif isinstance(node, ast.ForArray):
            node.expression = self.rewrite(node.expression)
        elif isinstance(node, (ast.Equation, ast.AssignmentStatement)):
            node.right = self.rewrite(node.right)
            if isinstance(node, ast.Equation):
                node.left = self.rewrite(node.left)
        elif isinstance(
            node, (ast.IfEquation, ast.WhenEquation, ast.IfStatement, ast.WhenStatement)
        ):
            self.rewrite(node.conditions)
            self.rewrite(node.blocks)
        elif isinstance(node, ast.ForEquation):
            self.rewrite(node.equations)
        elif isinstance(node, (ast.ForStatement, ast.WhileStatement)):
            if isinstance(node, ast.WhileStatement):
                node.condition = self.rewrite(node.condition)
            self.rewrite(node.statements)
        elif isinstance(node, ast.Function):
            self.rewrite(node.arguments)
        return node
