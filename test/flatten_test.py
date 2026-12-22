#!/usr/bin/env python
"""
Tests for tree.flatten_instance() / tree.flatten().
"""

import copy
import os
import pickle

from conftest_parse import (
    MSL4_DIR,
    _flush,
    parse_and_flatten_model,
    parse_and_instantiate_model,
    parse_model_files,
)

from pymoca import ast
from pymoca import parser
from pymoca import tree
from pymoca.tree import _flattening

import pytest


def test_aircraft():
    parse_and_flatten_model("Aircraft.mo", "Aircraft")
    _flush()


def test_bouncing_ball():
    parse_and_flatten_model("BouncingBall.mo", "BouncingBall")
    _flush()


def test_estimator():
    parse_and_flatten_model("Estimator.mo", "Estimator")
    _flush()


def test_spring():
    parse_and_flatten_model("Spring.mo", "Spring")
    _flush()


def test_duplicate_state():
    parse_and_flatten_model("DuplicateState.mo", "DuplicateState")
    _flush()


def test_flatten_tree_contains_only_model_and_functions():
    ast_tree = parse_model_files("Spring.mo")
    flat_tree = tree.flatten(ast_tree, ast.ComponentRef(name="Spring"))
    assert list(flat_tree.classes) == ["Spring"]


def test_function_pull():
    ast_tree = parse_model_files("FunctionPull.mo")

    class_name = "Level1.Level2.Level3.Function5"
    comp_ref = ast.ComponentRef.from_string(class_name)

    flat_tree = tree.flatten(ast_tree, comp_ref)

    # Flat output holds only the model and its pulled functions, no builtin stubs
    assert all(c.startswith("Level1.") for c in flat_tree.classes)

    # Check if all referenced functions are pulled in
    assert "Level1.Level2.Level3.f" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.times2" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.square" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.not_called" not in flat_tree.classes

    # Check if the classes in the flattened tree have the right type
    assert flat_tree.classes["Level1.Level2.Level3.Function5"].type == "model"

    assert flat_tree.classes["Level1.Level2.Level3.f"].type == "function"
    assert flat_tree.classes["Level1.Level2.Level3.TestPackage.times2"].type == "function"
    assert flat_tree.classes["Level1.Level2.Level3.TestPackage.square"].type == "function"

    # Check whether input/output information of functions comes along properly
    func_t2 = flat_tree.classes["Level1.Level2.Level3.TestPackage.times2"]
    assert "input" in func_t2.symbols["x"].prefixes
    assert "output" in func_t2.symbols["y"].prefixes

    # Check if built-in function call statement comes along properly
    func_f = flat_tree.classes["Level1.Level2.Level3.f"]
    assert func_f.statements[0].right.operator == "*"
    # Check if user-specified function call statement comes along properly
    assert (
        func_f.statements[0].right.operands[0].operator == "Level1.Level2.Level3.TestPackage.times2"
    )


def test_flattening_inheritance_tree():
    """Test flattening multi-level class hierarchy with modifications but no equations"""
    flat_tree = parse_and_flatten_model("InstantiationTree.mo", "TreeModel.Tree")

    # Non-value attribute modifications stay on the symbol
    expect_attrs = (
        ("w", "nominal", 2.0),
        ("b.t", "nominal", 1.0),
        ("t", "nominal", 2.0),
    )
    for name, attr, value in expect_attrs:
        assert name in flat_tree.symbols
        symbol = flat_tree.symbols[name]
        assert getattr(symbol, attr) == value

    # Value modifications on plain variables (Integer l.c, l2.c) become equations;
    # the symbol .value is cleared to sentinel.
    for name in ("l.c", "l2.c"):
        assert name in flat_tree.symbols
        sym = flat_tree.symbols[name]
        assert isinstance(sym.value, ast.Primary) and sym.value.value is None

    # Equations contain l.c = 1 and l2.c = 2
    eq_map = {
        eq.left.name: eq.right
        for eq in flat_tree.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert isinstance(eq_map["l.c"], ast.Primary) and eq_map["l.c"].value == 1
    assert isinstance(eq_map["l2.c"], ast.Primary) and eq_map["l2.c"].value == 2


def test_flattening_spring_system():
    """Test flattening of a simple class hierarchy with equations"""
    flat_tree = parse_and_flatten_model("SpringSystemExample.mo", "Example.SpringSystem")
    for name in ("spring.x", "spring.f", "damper.v", "damper.f", "damper.c"):
        assert name in flat_tree.symbols, f"Name not flattened: {name}"

    # Verify equations were collected and refs resolved
    assert len(flat_tree.equations) > 0, "No equations collected"


def test_equation_ref_resolution_bouncing_ball():
    """Verify equation ComponentRefs are resolved to flat names"""
    flat_tree = parse_and_flatten_model("BouncingBall.mo", "BouncingBall")

    # BouncingBall has: der(height) = velocity; der(velocity) = -g;
    assert len(flat_tree.equations) >= 2

    # Collect all ComponentRef names from equations
    ref_names = set()
    _collect_component_ref_names(flat_tree.equations, ref_names)

    # All refs should be flat (no children) and match known symbols or builtins
    for name in ref_names:
        assert "." not in name or name in flat_tree.symbols, f"Unresolved hierarchical ref: {name}"
    # Known symbols should appear
    assert "height" in ref_names
    assert "velocity" in ref_names

    # All refs should have no children (fully flattened)
    _assert_no_child_refs(flat_tree.equations)


def test_equation_ref_resolution_spring_system():
    """Verify cross-component equation refs are resolved with prefixes"""
    flat_tree = parse_and_flatten_model("SpringSystemExample.mo", "Example.SpringSystem")

    ref_names = set()
    _collect_component_ref_names(flat_tree.equations, ref_names)

    # SpringSystem equations reference nested symbols: spring.x, damper.v, etc.
    assert "spring.x" in ref_names
    assert "damper.v" in ref_names
    assert "spring.f" in ref_names
    assert "damper.f" in ref_names
    # Spring's own equation f = -k*x should be resolved to spring.f, spring.k, spring.x
    assert "spring.k" in ref_names

    # All resolved refs should exist in flat_class.symbols
    for name in ref_names:
        if name not in ("time",):  # builtins are OK to not be in symbols
            assert name in flat_tree.symbols, f"Ref {name!r} not in flat symbols"

    # All refs should have no children (fully flattened)
    _assert_no_child_refs(flat_tree.equations)


def test_equation_ref_resolution_nested_component():
    """Verify equations from nested components get correct prefix"""
    flat_tree = parse_and_flatten_model("SpringSystemExample.mo", "Example.SpringSystem")

    # Spring's equation is f = -k*x. After flattening under prefix "spring",
    # this should become spring.f = -spring.k * spring.x
    # Find the equation that has spring.k (the spring constant equation)
    spring_eq_found = False
    for eq in flat_tree.equations:
        ref_names = set()
        _collect_component_ref_names([eq], ref_names)
        if "spring.k" in ref_names:
            spring_eq_found = True
            assert "spring.f" in ref_names or "spring.x" in ref_names
    assert spring_eq_found, "Spring's internal equation not found"


def _collect_component_ref_names(nodes, names):
    """Recursively collect all ComponentRef names from a list of AST nodes"""
    for node in nodes:
        if isinstance(node, ast.ComponentRef):
            names.add(node.name)
        if isinstance(node, ast.Node):
            for attr in node.__dict__:
                val = getattr(node, attr)
                if isinstance(val, ast.Node):
                    _collect_component_ref_names([val], names)
                elif isinstance(val, list):
                    _collect_component_ref_names(val, names)
                elif isinstance(val, dict):
                    _collect_component_ref_names(list(val.values()), names)


def _assert_no_child_refs(nodes):
    """Assert all ComponentRefs in the tree have no children (fully flattened)"""
    for node in nodes:
        if isinstance(node, ast.ComponentRef):
            assert (
                len(node.child) == 0
            ), f"ComponentRef {node.name!r} still has children: {node.child}"
        if isinstance(node, ast.Node):
            for attr in node.__dict__:
                val = getattr(node, attr)
                if isinstance(val, ast.Node):
                    _assert_no_child_refs([val])
                elif isinstance(val, list):
                    _assert_no_child_refs(val)
                elif isinstance(val, dict):
                    _assert_no_child_refs(list(val.values()))


def test_flattening_modification_rhs_evaluation():
    """Test for correct scope and evaluation of right-hand-side values"""
    flat_tree = parse_and_flatten_model("ModificationScopeFlatten.mo", "B")
    # Check that the symbol value set by modifications have the right value and scope
    expect = (  # symbol_name, value_type, value, value_parent_name
        ("R", "literal", 3.0, None),  # Literal has no value parent
        ("a.R", "literal", 4.0, "B"),
        ("b.R", "symbol", "R", "B"),  # Reparented to flat class
        ("c.R", "symbol", "R", "B"),
        ("d.R", "symbol", "d.R", "B"),  # Self-ref in LoadError: d.R=d.R; reparented to flat class
        ("d.c", "literal", 84.0, "B"),
        ("e.R", "symbol", "R", "B"),
        ("f.R", "symbol", "R", "B"),
        ("g.R", "symbol", "R", "B"),
        ("h.R", "literal", 42.0, "B"),
        ("i.R", "symbol", "R", "B"),
        ("j.R", "literal", 2.0, "B"),
    )
    for symbol_name, value_type, value, value_parent_name in expect:
        symbol_value = flat_tree.symbols[symbol_name].value
        if value_type == "literal":
            assert symbol_value == value, "Wrong value for symbol: " + symbol_name
        elif value_type == "symbol":
            # Check that we have the correct reference for symbolic values
            assert isinstance(symbol_value, ast.Symbol)
            assert symbol_value.name == value, "Wrong value for symbol: " + symbol_name
            # Check that we have the correct scope for symbolic values
            assert symbol_value.parent_instance.name == value_parent_name, (
                "Wrong value scope for symbol: " + symbol_name
            )
        else:
            raise AssertionError(f"Unexpected value type in test: {value_type}")


def test_flattening_modification_rhs_multiple_instances():
    """References to inherited symbols stay per-instance with multiple instances."""

    flat = parse_and_flatten_model("ModificationScopeFlatten.mo", "M")
    literals = {"a.R": 4.0, "d.c": 84.0, "h.R": 42.0, "j.R": 2.0}
    for instance in ("p", "q"):
        for member in ("b.R", "c.R", "e.R", "f.R", "g.R", "i.R"):
            value = flat.symbols[f"{instance}.{member}"].value
            assert isinstance(value, ast.Symbol), f"{instance}.{member} not symbolic: {value!r}"
            assert value.name == f"{instance}.R", f"Wrong value ref for {instance}.{member}"
        self_ref = flat.symbols[f"{instance}.d.R"].value
        assert isinstance(self_ref, ast.Symbol) and self_ref.name == f"{instance}.d.R"
        for member, expected in literals.items():
            assert flat.symbols[f"{instance}.{member}"].value == expected
    assert flat.symbols["p.R"].value == 5.0
    assert flat.symbols["q.R"].value == 7.0


def test_flattening_modification_rhs_omc_simulation():
    """Verify folded parameter values match OMC 1.22.0 simulation results."""
    flat = parse_and_flatten_model("ModificationScopeFlatten.mo", "B", evaluate_parameters=True)
    expected = {
        "R": 3.0,
        "a.R": 4.0,
        "b.R": 3.0,
        "c.R": 3.0,
        "d.c": 84.0,
        "e.R": 3.0,
        "f.R": 3.0,
        "g.R": 3.0,
        "h.R": 42.0,
        "i.R": 3.0,
        "j.R": 2.0,
    }
    for name, want in expected.items():
        v = flat.symbols[name].value
        assert isinstance(v, ast.Primary), f"{name} not folded: {v!r}"
        assert v.value == want, f"{name}: {v.value} != {want}"
    # d.R remains a symbolic self-reference even with evaluate_parameters=True
    d_R = flat.symbols["d.R"].value
    assert isinstance(d_R, ast.Symbol) and d_R.name == "d.R"


def test_evaluate_parameters_folds_expressions():
    """evaluate_parameters=True folds Expression values, not just direct references,
    regardless of forward/backward declaration order."""
    txt = """
    model M
      parameter Real q = 3*p;
      parameter Real p = 2;
    end M;
    """
    ast_tree = parser.parse(txt)
    flat = tree.flatten_class(ast_tree, "M", evaluate_parameters=True)
    q = flat.symbols["q"].value
    assert isinstance(q, ast.Primary) and q.value == 6


def test_flattening_typed_var_from_package_constant():
    """Flatten a component of a derived type initialized from a package constant"""
    txt = """
        package Package
            type Length = Real;
            constant Real KM_TO_M = 1000.0;
            model Test
                parameter Real distance_km = 5.0;
                Package.Length distance_m = Package.KM_TO_M * distance_km;
            end Test;
        end Package;
    """
    ast_tree = parser.parse(txt)
    flat = tree.flatten_class(ast_tree, "Package.Test")
    assert set(flat.symbols) == {"distance_km", "distance_m"}
    eq = flat.equations[0]
    assert isinstance(eq, ast.Equation)
    assert eq.left.name == "distance_m"
    assert eq.right.operator == "*"
    # Constants are inlined (MLS v3.5 section 5.6.2)
    assert isinstance(eq.right.operands[0], ast.Primary)
    assert eq.right.operands[0].value == 1000.0
    assert eq.right.operands[1].name == "distance_km"


def test_extends_order():
    flat_tree = parse_and_flatten_model("ExtendsOrder.mo", "P.M")

    assert flat_tree.symbols["at.m"].value == 0.0


def test_constant_references():
    instance = parse_and_instantiate_model("ConstantReferences.mo", "b")

    # Since b extends a and a has no symbols, new instantiation stops there
    # Instead we will check for the redeclare being applied correctly
    b_m_mod = instance.extends[0].classes["m"].modification_environment.arguments[0]
    assert b_m_mod.value.name == "m"
    assert b_m_mod.value.component.name == "m2"

    flat_tree = tree.flatten_instance(instance)

    # Constant package references are now folded to their literal values
    assert flat_tree.symbols["y"].value == 2
    assert flat_tree.symbols["z"].value.name == "P0.p"  # Array constant — not folded (subscript)
    # TODO: Uncomment after equation references and constant references are implemented
    # self.assertIn("M2.m.f", flat_tree.symbols)
    # self.assertEqual(flat_tree.symbols["M2.m.f"].value.name, "m.f")
    # self.assertEqual(flat_tree.symbols["M2.m.f"].value.parent.name, "M1")
    # self.assertEqual(flat_tree.symbols["M2.m.f"].value.value, 3.0)


def test_parameter_modification_scope():
    instance = parse_and_instantiate_model("ParameterScope.mo", "ScopeTest")

    p_sym = instance.symbols["p"].type.symbols["Real"]
    p_sym_mod = p_sym.modification_environment.arguments[0]
    assert p_sym_mod.value.component.name == "value"
    assert p_sym_mod.value.modifications[0].value == 1.0
    nc_p_sym = instance.symbols["nc"].type.symbols["p"].type.symbols["Real"]
    nc_p_mod = nc_p_sym.modification_environment.arguments[0]
    assert nc_p_mod.value.modifications[0].name == "p"

    flat_tree = tree.flatten_instance(instance)

    assert flat_tree.symbols["nc.p"].value.name == "p"


def test_extends_modification():
    instance = parse_and_instantiate_model("ExtendsModification.mo", "MainModel")

    e_HQ_H = instance.symbols["e"].type.extends[0].extends[0].symbols["HQ"].type.symbols["H"]
    H_mod = e_HQ_H.type.symbols["Real"].modification_environment.arguments[0].value
    assert H_mod.component.name == "min"
    min_mod = H_mod.modifications[0]
    assert min_mod.name == "H_b"

    flat_tree = tree.flatten_instance(instance)

    assert flat_tree.symbols["e.HQ.H"].min.name == "e.H_b"


def test_extends_modification_expression():
    """Cross-scope modification whose value is an Expression, not a bare ComponentRef.

    LinearExpr has `extends PartialStorage(HQ.H(min = 2 * H_b))`.  At flatten
    time the modification scope is PartialStorage (base class) but the flat-
    naming root is MainModelExpr.  The expression `2 * H_b` refers to H_b from
    LinearExpr; the flattened result on e.HQ.H.min should either be the
    evaluated scalar (2 * -2.0 = -4.0) or an ast.Expression whose inner
    ComponentRef names "e.H_b" relative to MainModelExpr.
    """
    flat_tree = parse_and_flatten_model("ExtendsModification.mo", "MainModelExpr")

    min_val = flat_tree.symbols["e.HQ.H"].min
    if isinstance(min_val, (int, float)):
        # Constant-folding path: -2.0 * 2 = -4.0
        assert min_val == pytest.approx(-4.0)
    else:
        # Symbolic path: the ComponentRef inside the Expression must be flat-named
        assert isinstance(min_val, ast.Expression)
        operand = min_val.operands[1]
        assert isinstance(operand, ast.ComponentRef)
        assert operand.name == "e.H_b"


def test_custom_units():
    instance = parse_and_instantiate_model("CustomUnits.mo", "A")

    dummy = instance.extends[0].symbols["dummy_parameter"].type.extends[0].symbols["Real"]
    dummy_value_mod = dummy.modification_environment.arguments[0]
    assert dummy_value_mod.value.component.name == "unit"
    assert dummy_value_mod.value.modifications[0].value == "m/s"
    dummy_value_mod = dummy.modification_environment.arguments[-1]
    assert dummy_value_mod.value.component.name == "value"
    assert dummy_value_mod.value.modifications[0].value == 10.0

    flat_tree = tree.flatten_instance(instance)

    assert flat_tree.symbols["dummy_parameter"].unit == "m/s"
    assert flat_tree.symbols["dummy_parameter"].value == 10.0


def test_modification_sub_attr_and_value():
    """Combined k(unit="V/A")=1 form sets both the sub-attribute and the value."""
    flat_tree = parse_and_flatten_model("ModificationSubAttrAndValue.mo", "M")
    assert flat_tree.symbols["k"].unit == "V/A"
    assert flat_tree.symbols["k"].value == 1.0

    flat_tree2 = parse_and_flatten_model("ModificationSubAttrAndValue.mo", "Outer")
    assert flat_tree2.symbols["m.k"].unit == "m/s"
    assert flat_tree2.symbols["m.k"].value == 2.0


def test_nested_modification_arg_scope_resolves_param():
    """Nested ClassModification args (k(unit=p_unit)=2) must resolve the inner
    param ref from the instance scope, not the raw parse-time AST class scope.
    """
    flat = parse_and_flatten_model("NestedModificationArgScope.mo", "NestedModificationArgScope")
    assert flat.symbols["m.k"].value == 2.0
    assert isinstance(
        flat.symbols["m.k"].unit, tree.InstanceSymbol
    ), "unit sub-attr must resolve to InstanceSymbol for p_unit, not stay as raw ComponentRef"


def test_flatten_to_tree_bouncing_ball():
    """flatten_to_tree returns ast.Tree with ast.Class/Symbol, not Instance types."""
    ast_tree = parse_model_files("BouncingBall.mo")
    comp_ref = ast.ComponentRef.from_string("BouncingBall")
    result = tree.flatten_to_tree(ast_tree, comp_ref)

    # Result is ast.Tree
    assert isinstance(result, ast.Tree)

    # Model class is ast.Class, not InstanceClass
    model = result.classes["BouncingBall"]
    assert isinstance(model, ast.Class)
    assert not isinstance(model, tree.InstanceClass)

    # All symbols are ast.Symbol, not InstanceSymbol
    for name, sym in model.symbols.items():
        assert isinstance(sym, ast.Symbol), f"{name} is {type(sym)}"
        assert not isinstance(sym, tree.InstanceSymbol), f"{name} is InstanceSymbol"
        # All .type fields are ComponentRef, not InstanceClass
        assert isinstance(sym.type, ast.ComponentRef), f"{name}.type is {type(sym.type)}"

    # Equations are non-empty
    assert len(model.equations) > 0

    # Expected symbols present
    assert "height" in model.symbols
    assert "velocity" in model.symbols


def test_flatten_to_tree_spring_system():
    """flatten_to_tree handles nested components and state annotation."""
    ast_tree = parse_model_files("SpringSystemExample.mo")
    comp_ref = ast.ComponentRef.from_string("Example.SpringSystem")
    result = tree.flatten_to_tree(ast_tree, comp_ref)

    model = result.classes["Example.SpringSystem"]
    assert isinstance(model, ast.Class)
    assert not isinstance(model, tree.InstanceClass)

    # Nested component symbols present
    for name in ("spring.x", "spring.f", "damper.v", "damper.f", "damper.c"):
        assert name in model.symbols, f"Missing nested symbol: {name}"
        sym = model.symbols[name]
        assert isinstance(sym, ast.Symbol)
        assert not isinstance(sym, tree.InstanceSymbol)

    # Equations collected
    assert len(model.equations) > 0


def test_flatten_to_tree_function_pull():
    ast_tree = parse_model_files("FunctionPull.mo")
    class_name = "Level1.Level2.Level3.Function5"
    comp_ref = ast.ComponentRef.from_string(class_name)

    flat_tree = tree.flatten_to_tree(ast_tree, comp_ref)

    # Functions pulled to top-level classes
    assert "Level1.Level2.Level3.f" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.times2" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.square" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.not_called" not in flat_tree.classes

    # Correct types
    assert flat_tree.classes[class_name].type == "model"
    assert flat_tree.classes["Level1.Level2.Level3.f"].type == "function"

    # Input/output prefixes preserved
    func_t2 = flat_tree.classes["Level1.Level2.Level3.TestPackage.times2"]
    assert "input" in func_t2.symbols["x"].prefixes
    assert "output" in func_t2.symbols["y"].prefixes

    # Function call operators are fully-scoped strings
    func_f = flat_tree.classes["Level1.Level2.Level3.f"]
    assert func_f.statements[0].right.operator == "*"
    assert (
        func_f.statements[0].right.operands[0].operator == "Level1.Level2.Level3.TestPackage.times2"
    )


def test_extend_from_self():
    txt = """
    model A
      extends A;
    end A;"""

    ast_tree = parser.parse(txt)

    with pytest.raises(tree.ModelicaSemanticError, match="Cannot extend class 'A' with itself"):
        instance = tree.instantiate(ast_tree, "A")  # noqa: F841

    class_name = "A"
    comp_ref = ast.ComponentRef.from_string(class_name)

    with pytest.raises(tree.ModelicaSemanticError, match="Cannot extend class 'A' with itself"):
        flat_tree = tree.flatten(ast_tree, comp_ref)  # noqa: F841


def test_connect_equations_hq():
    """Test connect equation generation with flow/non-flow connectors."""
    flat = parse_and_flatten_model("ConnectorHQ.mo", "System")

    # All connector sub-variables present
    for name in (
        "a.up.H",
        "a.up.Q",
        "a.down.H",
        "a.down.Q",
        "b.up.H",
        "b.up.Q",
        "b.down.H",
        "b.down.Q",
        "c.up.H",
        "c.up.Q",
        "c.down.H",
        "c.down.Q",
        "qa.down.H",
        "qa.down.Q",
        "p.H",
        "p.Q",
        "hb.up.H",
        "hb.up.Q",
        "zerotest.H",
        "zerotest.Q",
    ):
        assert name in flat.symbols, f"Missing symbol: {name}"

    # No ConnectClauses remain (all expanded)
    for eq in flat.equations:
        assert not isinstance(eq, ast.ConnectClause), f"Unexpanded ConnectClause: {eq!r}"

    # Non-flow equality equations: internal connects (up.H = down.H per Channel)
    eq_strs = _equation_strings(flat.equations)
    assert ("a.up.H", "=", "a.down.H") in eq_strs
    assert ("b.up.H", "=", "b.down.H") in eq_strs
    assert ("c.up.H", "=", "c.down.H") in eq_strs

    # Cross-connect equality equations
    assert ("qa.down.H", "=", "a.up.H") in eq_strs
    assert ("p.H", "=", "c.up.H") in eq_strs
    assert ("a.down.H", "=", "b.up.H") in eq_strs
    assert ("b.down.H", "=", "hb.up.H") in eq_strs

    # Flow sum-to-zero: 3-way junction at b.up (a.down + c.down + b.up)
    has_3way_flow = any(
        _is_flow_sum_equation(eq, {"a.down.Q", "c.down.Q", "b.up.Q"}) for eq in flat.equations
    )
    assert has_3way_flow, "Expected 3-way flow sum-to-zero for a.down.Q + c.down.Q + b.up.Q"

    # Flow sum-to-zero: qa.down connected to a.up
    has_qa_flow = any(_is_flow_sum_equation(eq, {"qa.down.Q", "a.up.Q"}) for eq in flat.equations)
    assert has_qa_flow, "Expected flow sum-to-zero for qa.down.Q + a.up.Q"

    # Disconnected flow variable (zerotest.Q) defaults to 0
    has_zerotest_q = any(_is_zero_equation(eq, "zerotest.Q") for eq in flat.equations)
    assert has_zerotest_q, "Disconnected flow variable zerotest.Q not set to 0"


def test_connect_equations_simple_circuit():
    """Test connect equation generation with nested connectors via extends."""
    flat = parse_and_flatten_model("SimpleCircuit.mo", "SimpleCircuit")

    # Connector sub-variables present (Pin has v and flow i)
    for comp in ("R1", "C", "R2", "L", "AC"):
        for port in ("p", "n"):
            assert f"{comp}.{port}.v" in flat.symbols
            assert f"{comp}.{port}.i" in flat.symbols
    assert "G.p.v" in flat.symbols
    assert "G.p.i" in flat.symbols

    # No ConnectClauses remain
    for eq in flat.equations:
        assert not isinstance(eq, ast.ConnectClause), f"Unexpanded ConnectClause: {eq!r}"

    # Equality equations for non-flow (v) connections
    eq_strs = _equation_strings(flat.equations)
    assert ("AC.p.v", "=", "R1.p.v") in eq_strs
    assert ("R1.n.v", "=", "C.p.v") in eq_strs


def test_connect_equations_channel():
    """Test connect in a simple two-connector model."""
    flat = parse_and_flatten_model("ConnectorHQ.mo", "Channel")

    # Symbols
    assert "up.H" in flat.symbols
    assert "up.Q" in flat.symbols
    assert "down.H" in flat.symbols
    assert "down.Q" in flat.symbols

    # Equality for non-flow
    eq_strs = _equation_strings(flat.equations)
    assert ("up.H", "=", "down.H") in eq_strs

    # Flow sum-to-zero
    has_flow_eq = any(_is_flow_sum_equation(eq, {"up.Q", "down.Q"}) for eq in flat.equations)
    assert has_flow_eq, "Expected flow sum-to-zero for up.Q + down.Q"


def test_connect_equations_param_index():
    """Test that connect with a parameter (non-literal) array index does not crash.

    Modelica allows connect(a[n], b) where n is a parameter.  The connector-equation
    generator must handle ComponentRef indices, not just Primary (literal) ones.
    """
    flat = parse_and_flatten_model("ArrayConnectParam.mo", "ArrayConnectParam")
    # Connector sub-variables exist
    assert "a.v" in flat.symbols
    assert "a.i" in flat.symbols
    assert "b.v" in flat.symbols
    assert "b.i" in flat.symbols
    # No unexpanded ConnectClauses remain
    for eq in flat.equations:
        assert not isinstance(eq, ast.ConnectClause), f"Unexpanded ConnectClause: {eq!r}"


def test_connect_equations_indexed_hierarchical():
    """Test that connect refs keep indices from every segment, not just the last.

    For connect(a[1].p, b[2].p) the generated potential and flow equations must
    retain the component indices 1 and 2 (MLS 9.1).
    """
    flat = parse_and_flatten_model("IndexedConnect.mo", "IndexedConnect")

    # No unexpanded ConnectClauses remain
    for eq in flat.equations:
        assert not isinstance(eq, ast.ConnectClause), f"Unexpanded ConnectClause: {eq!r}"

    def literal_indices(ref):
        return [
            i.value
            for index_array in ref.indices
            for i in index_array
            if isinstance(i, ast.Primary)
        ]

    # Potential (equality) equation keeps each side's component index
    potential = [
        eq
        for eq in flat.equations
        if isinstance(eq, ast.Equation)
        and _ref_name(eq.left) == "a.p.v"
        and _ref_name(eq.right) == "b.p.v"
    ]
    assert len(potential) == 1, "Expected exactly one a.p.v = b.p.v equation"
    assert literal_indices(potential[0].left) == [1]
    assert literal_indices(potential[0].right) == [2]

    # Flow sum-to-zero equation operands keep their indices too
    flow = [eq for eq in flat.equations if _is_flow_sum_equation(eq, {"a.p.i", "b.p.i"})]
    assert len(flow) == 1, "Expected exactly one flow sum equation for a.p.i and b.p.i"
    refs = []
    _collect_component_refs([flow[0].left], refs)
    by_name = {ref.name: ref for ref in refs}
    assert literal_indices(by_name["a.p.i"]) == [1]
    assert literal_indices(by_name["b.p.i"]) == [2]


def test_connect_inherited_component_flow_sign():
    """Connect refs through inherited components are inside connectors (MLS 9.2).

    A component inherited via extends must classify the same as a locally declared
    one, so its connector's flow term enters the sum with a positive sign while the
    outside connector's term is negated.
    """
    txt = """
    connector C  Real e; flow Real f;  end C;
    model Inner1  C c;  equation  c.e = 1;  end Inner1;
    model Base0  Inner1 s;  end Base0;
    model Base  extends Base0;  C p;  equation  connect(s.c, p);  end Base;
    """
    flat = _flatten_inline(txt, "Base")
    flow = [eq for eq in flat.equations if _is_flow_sum_equation(eq, {"s.c.f", "p.f"})]
    assert len(flow) == 1, "Expected exactly one flow sum equation for s.c.f and p.f"
    positive, negated = _flow_sum_signs(flow[0].left)
    assert positive == {"s.c.f"}
    assert negated == {"p.f"}


def test_connect_subconnector_of_outside_connector_flow_sign():
    """Connector elements of outside connectors are outside connectors (MLS 9.1.2).

    A dotted ref whose head is a connector of the class itself (e.g. op.pin where op
    is a hierarchical connector) must classify as outside, so its flow term is negated
    like the bare connector's would be.
    """
    txt = """
    connector Pin  Real v; flow Real i;  end Pin;
    connector Plug  Pin pin;  end Plug;
    model Device  Plug plug;  equation  plug.pin.v = 0;  end Device;
    model M  Plug op;  Device d;  equation  connect(op.pin, d.plug.pin);  end M;
    """
    flat = _flatten_inline(txt, "M")
    flow = [eq for eq in flat.equations if _is_flow_sum_equation(eq, {"op.pin.i", "d.plug.pin.i"})]
    assert len(flow) == 1, "Expected exactly one flow sum equation for op.pin.i and d.plug.pin.i"
    positive, negated = _flow_sum_signs(flow[0].left)
    assert positive == {"d.plug.pin.i"}
    assert negated == {"op.pin.i"}


def _flow_sum_signs(expr):
    """Split a flow sum expression's operand names into (positive, negated) sets."""
    positive = set()
    negated = set()
    for operand in expr.operands:
        if isinstance(operand, ast.ComponentRef):
            positive.add(operand.name)
        elif isinstance(operand, ast.Expression) and operand.operator == "-":
            negated.update(ref.name for ref in operand.operands)
    return positive, negated


def test_value_ref_names_not_cross_linked():
    """Attribute refs of same-type instances resolve to their own instance's symbols.

    The deferred inherited-ref rewrite matches on parsed-AST full names, which are
    shared by every instance of a type. Already-resolved references must be left
    alone or each instance's ref collapses onto the last-registered instance's symbol.
    """
    txt = """
    model Sub
      parameter Real k = 3.0;
      Real x(start = k);
    end Sub;
    model Top
      Sub a;  Sub b(k = 10.0);
    end Top;
    """
    flat = _flatten_inline(txt, "Top")
    assert flat.symbols["a.x"].start.name == "a.k"
    assert flat.symbols["b.x"].start.name == "b.k"


def test_type_cache_clone_per_instance_refs():
    """Cached type instantiation gives each instance its own member scope chain.

    The symbol type cache clones a fully instantiated type for the 2nd+ instance
    of the same type. A too-shallow clone shares members and modification scopes,
    so from the 3rd instance on, binding refs resolve to the 2nd instance's symbols.
    """
    txt = """
    model Sub
      Real m;
      parameter Real k = 3.0;
      Real n = k;
    end Sub;
    model Top
      Sub a;  Sub b;  Sub c;  Sub d;
    equation
      a.m = 1;  b.m = 2;  c.m = 3;  d.m = 4;
    end Top;
    """
    flat = _flatten_inline(txt, "Top")
    eq_strs = _equation_strings(flat.equations)
    for inst in ("a", "b", "c", "d"):
        assert (f"{inst}.n", "=", f"{inst}.k") in eq_strs


def _equation_strings(equations):
    """Extract (left_name, '=', right_name) tuples from simple equality equations."""
    result = set()
    for eq in equations:
        if isinstance(eq, ast.Equation):
            left = _ref_name(eq.left)
            right = _ref_name(eq.right)
            if left and right:
                result.add((left, "=", right))
    return result


def _ref_name(node):
    """Get the name from a ComponentRef or similar."""
    if isinstance(node, ast.ComponentRef):
        return node.name
    return None


def _is_zero_equation(eq, var_name):
    """Check if equation is var_name = 0."""
    if not isinstance(eq, ast.Equation):
        return False
    if not (isinstance(eq.right, ast.Primary) and eq.right.value == 0):
        return False
    return isinstance(eq.left, ast.ComponentRef) and eq.left.name == var_name


def _is_flow_sum_equation(eq, var_names):
    """Check if equation is a sum-to-zero of the given variable names."""
    if not isinstance(eq, ast.Equation):
        return False
    if not (isinstance(eq.right, ast.Primary) and eq.right.value == 0):
        return False
    refs = set()
    _collect_component_ref_names([eq.left], refs)
    return refs == var_names


def _collect_component_refs(nodes, refs):
    """Recursively collect all ComponentRef nodes from a list of AST nodes"""
    for node in nodes:
        if isinstance(node, ast.ComponentRef):
            refs.append(node)
        if isinstance(node, ast.Node):
            for attr in node.__dict__:
                val = getattr(node, attr)
                if isinstance(val, ast.Node):
                    _collect_component_refs([val], refs)
                elif isinstance(val, list):
                    _collect_component_refs(val, refs)
                elif isinstance(val, dict):
                    _collect_component_refs(list(val.values()), refs)


def _flatten_inline(txt, model_name):
    """Parse inline Modelica, instantiate, and flatten. Returns the flat InstanceClass."""
    ast_tree = parser.parse(txt)
    pickled_before = pickle.dumps(ast_tree)
    instance = tree.instantiate(ast_tree, model_name)
    flat = tree.flatten_instance(instance)
    pickled_after = pickle.dumps(ast_tree)
    assert pickled_before == pickled_after, "AST was modified during instantiation/flattening"
    return flat


def _dim(flat, name, axis=-1):
    """First size in a flat symbol's dimension list: its int if folded, else the expression."""
    dim = flat.symbols[name].dimensions[axis][0]
    return dim.value if isinstance(dim, ast.Primary) else dim


def test_expression_evaluator_via_modifications_binary():
    """_resolve_modifications evaluates a binary literal expression and sets symbol value."""
    flat = _flatten_inline(
        """
    model M
        constant Real x = 3.0 * 4.0;
    end M;""",
        "M",
    )
    assert flat.symbols["x"].value == 12.0


def test_expression_evaluator_via_modifications_unary():
    """_resolve_modifications evaluates a unary literal expression and sets symbol value."""
    flat = _flatten_inline(
        """
    model M
        constant Real x = -5.0;
    end M;""",
        "M",
    )
    assert flat.symbols["x"].value == -5.0


def test_expression_evaluator_via_modifications_componentref():
    """Constant expressions referencing other constants are now fully folded.

    'n' is a constant whose value is resolved via its type's modification_environment
    even at modification time, so n * 2.0 folds to 6.0.
    """
    flat = _flatten_inline(
        """
    model M
        constant Real n = 3.0;
        constant Real x = n * 2.0;
    end M;""",
        "M",
    )
    assert flat.symbols["x"].value == 6.0


def test_expression_evaluator_via_modifications_error_kept():
    """_resolve_modifications swallows evaluation errors and keeps the expression as-is.

    Division by zero raises ZeroDivisionError → ModelicaSemanticError inside
    _resolve_expression, which _resolve_modifications catches and ignores.
    The symbol value should remain as ast.Expression.
    """
    flat = _flatten_inline(
        """
    model M
        constant Real x = 1.0 / 0.0;
    end M;""",
        "M",
    )
    assert isinstance(flat.symbols["x"].value, ast.Expression)


def test_expression_evaluator_via_dimensions_literal():
    """_resolve_dimensions evaluates a pure-literal expression dimension."""
    flat = _flatten_inline(
        """
    model M
        Real x[2 + 1];
    end M;""",
        "M",
    )
    dims = flat.symbols["x"].dimensions
    assert len(dims) == 1
    assert isinstance(dims[0][0], ast.Primary)
    assert dims[0][0].value == 3


def test_expression_evaluator_via_dimensions_componentref():
    """_resolve_dimensions resolves a ComponentRef operand then evaluates.

    Unlike _resolve_modifications, _resolve_dimensions processes dimensions after
    symbols are instantiated, so parameter values are available.
    """
    flat = _flatten_inline(
        """
    model M
        parameter Integer n = 3;
        Real x[n + 1];
    end M;""",
        "M",
    )
    dims = flat.symbols["x"].dimensions
    assert len(dims) == 1
    assert isinstance(dims[0][0], ast.Primary)
    assert dims[0][0].value == 4


@pytest.mark.parametrize(
    "component", ["D d;", "Base d(redeclare model X = B2);"], ids=["extends", "modifier"]
)
def test_dimension_member_of_later_component_of_redeclared_class(component):
    """A member of a later component whose class is redeclared resolves in the replacement."""
    flat = _flatten_inline(
        f"""
    package P
        model B parameter Integer n = 1; constant Integer c = 3; Real y[n]; end B;
        model B2 extends B(n = 4); end B2;
        model Base
            replaceable model X = B;
            parameter Integer k = x.n; Real z[x.n + 1]; Real w[x.c];
            X x;
        end Base;
        model D extends Base(redeclare model X = B2); end D;
        model M {component} end M;
    end P;""",
        "P.M",
    )
    assert flat.symbols["d.x.n"].value == 4
    assert flat.symbols["d.k"].value.name == "d.x.n"
    assert [_dim(flat, f"d.{name}") for name in ("z", "w", "x.y")] == [5, 3, 4]


@pytest.mark.parametrize(
    "plain, modification, expected",
    [
        ("Real x[n]; parameter Integer n = 2;", "", 2),
        ("Real x[n]; parameter Integer n = 2;", "(n = 3)", 3),
        ("Real x[n]; parameter Integer n = 1 + 1;", "", 2),
        ("extends Base; Real x[n];", "(n = 3)", 3),
        ("extends Later;", "(n = 3)", 3),
        ("Real x[n]; parameter Count n = 2;", "(n = 3)", 3),
        ("Real x[n]; constant Integer n = 2;", "(n = 3)", 3),
        ("Real x[n]; constant Integer n = 1 + 1;", "", 2),
        ("extends BaseConstant; Real x[n];", "(n = 3)", 3),
        ("parameter Integer n = 1; Real x[n];", "(n = k)", 3),
        ("parameter Integer m = 2; parameter Integer n = m; Real x[n];", "(m = 3)", 3),
        ("parameter Integer m = 2; parameter Integer n = m + 1; Real x[n];", "", 3),
        ("parameter Integer m = 2; parameter Integer n = m; Real x[n + 1];", "", 3),
        ("parameter Integer n = 1; Real x[n + 1];", "(n = k)", 4),
        ("Real x[n]; parameter Integer n = 1;", "(n = k)", 3),
        ("parameter Integer n = 1; C x[n];", "(n = k)", 3),
        ("Real x[n]; parameter Integer n = m; parameter Integer m = 2;", "(m = 3)", 3),
        ("Real x[n]; parameter Integer n = 2 * m; parameter Integer m = 2;", "(m = 3)", 6),
        (
            "Real x[n]; parameter Integer n = 2 * m; parameter Integer m = j + 1;"
            " parameter Integer j = 1;",
            "(j = k)",
            8,
        ),
        ("parameter Integer n = 2 * m; Real x[n]; parameter Integer m = 2;", "(m = 3)", 6),
        ("parameter Real y[:] = {1, 2}; parameter Integer n = size(y, 1); Real x[n];", "", 2),
        (
            "parameter Real y[:] = {1, 2}; parameter Integer n = size(y, 1); Real x[n];",
            "(y = {1, 2, 3})",
            3,
        ),
        ("parameter Real y[4] = ones(4); parameter Integer n = size(y, 1); Real x[n];", "", 4),
        ("parameter Real y[:, :] = {{1, 2, 3}}; Real x[size(y, 2)];", "", 3),
        ("parameter Real y[:] = {1, 2}; Real x[size(y, 1) + 1];", "", 3),
        ("parameter Real y[:] = {1, 2}; parameter Integer n = size(y, 1); C x[n];", "", 2),
    ],
)
def test_dimension_through_parameter(plain, modification, expected):
    """A dimension reaching an integer through parameters or constants folds to it."""
    flat = _flatten_inline(
        f"""
    type Count = Integer;
    connector C Real e; flow Real f; end C;
    model Base parameter Integer n = 2; end Base;
    model BaseConstant constant Integer n = 2; end BaseConstant;
    model Later Real x[n]; parameter Integer n = 2; end Later;
    model Plain {plain} end Plain;
    model M parameter Integer k = 3; Plain p{modification}; end M;""",
        "M",
    )
    assert _dim(flat, next(name for name in flat.symbols if name.startswith("p.x")), 1) == expected


def test_dimension_member_of_component_inherited_twice():
    """A dimension naming a member of an inherited component takes the outer modification."""
    flat = _flatten_inline(
        """
    model R parameter Integer n = 1; end R;
    model Base0 R r(n = 3); R q; end Base0;
    model Base1 extends Base0; Real x[r.n]; Real y[q.n]; end Base1;
    model Sub extends Base1; end Sub;
    model M Base1 a(r(n = 5), q(n = 6)); Sub b(r(n = 7), q(n = 8)); Sub c; end M;""",
        "M",
    )
    assert [_dim(flat, name) for name in ("a.x", "a.y", "b.x", "b.y")] == [5, 6, 7, 8]
    assert [_dim(flat, name) for name in ("c.x", "c.y")] == [3, 1]


def test_dimension_parameter_inherited_two_levels():
    """A dimension through a parameter inherited two extends deep takes its modified value."""
    flat = _flatten_inline(
        """
    record R parameter Integer n = 2; end R;
    model Base0 parameter Integer j = 1; parameter R r(n = 3); end Base0;
    model Base1 extends Base0; parameter Integer k = j; parameter Integer l = r.n; end Base1;
    model Base1m extends Base0(j = 7); parameter Integer k = j; end Base1m;
    model Sub extends Base1; Real x[k]; Real y[l]; end Sub;
    model SubM extends Base1m; Real x[k]; end SubM;
    model SubOuter extends Base1(j = 5); Real x[k]; end SubOuter;
    model Sub1 extends Base0; parameter Integer l = r.n; Real y[l]; end Sub1;
    model M
        Sub a(j = 3, r(n = 5));
        Sub b(r(n = 7));
        Sub c;
        SubM d;
        SubM e(j = 2);
        SubOuter f;
        SubOuter g(j = 10);
        Sub1 h(r(n = 5));
    end M;""",
        "M",
    )
    expected = {
        "a.x": 3,
        "a.y": 5,
        "b.x": 1,
        "b.y": 7,
        "c.x": 1,
        "c.y": 3,
        "d.x": 7,
        "e.x": 2,
        "f.x": 5,
        "g.x": 10,
        "h.y": 5,
    }
    assert {name: _dim(flat, name) for name in expected} == expected


def test_dimension_constant_of_modified_outer_package():
    """A dimension through a modified package outside the model never folds to the default."""
    flat = _flatten_inline(
        """
    package Lib
        package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        package Two extends PM(nS = 2); end Two;
        package Three = PM(nS = 3);
        model M Real z[Two.nX]; Real w[Three.nX]; end M;
    end Lib;""",
        "Lib.M",
    )
    for name, size in (("z", 2), ("w", 3)):
        assert isinstance(dim := _dim(flat, name), ast.Node) or dim == size


def test_package_constant_attribute_modification():
    """A modified max or start attribute is never taken as the value of a package constant."""
    flat = _flatten_inline(
        """
    package P
        type Temperature = Real(start = 7);
        type Count = Integer(min = 0);
        package PM
            constant Integer u(max = 9);
            constant Temperature T(start = 288);
            constant Count q(max = 8) = 3;
        end PM;
        package A extends PM(q(max = 5)); end A;
        model Top Real w[A.u]; Real x[A.q]; parameter Real p = A.T; end Top;
    end P;""",
        "P.Top",
    )
    assert _dim(flat, "x") == 3
    assert not isinstance(_dim(flat, "w"), int)
    p_value = flat.symbols["p"].value
    assert getattr(p_value, "value", p_value) != 288


def test_package_constant_name_after_dimension():
    """A package constant keeps its flat name after a dimension uses the package."""
    flat = _flatten_inline(
        """
    package Lib
        partial package PartialMedium
            constant Integer nX = 1;
            constant Real T_ref = 300;
            constant Real T_default = T_ref;
        end PartialMedium;
        package R134a extends PartialMedium; end R134a;
        partial model PartialTest
            replaceable package Medium = PartialMedium;
            parameter Real X_start[Medium.nX];
            parameter Real T_start = Medium.T_default;
        end PartialTest;
        model Ex extends PartialTest(redeclare package Medium = R134a); end Ex;
    end Lib;""",
        "Lib.Ex",
    )
    assert flat.symbols["T_start"].value == 300
    assert not any(".PartialMedium." in name for name in flat.symbols)


@pytest.mark.parametrize("model", ["Derived", "Later"])
def test_dimension_expression_keeps_operand_symbols(model):
    """An expression dimension leaves its operands' prefixes, values and dimensions."""
    flat = _flatten_inline(
        """
    type Count = Integer;
    model P parameter Real y[4] = {1, 2, 3, 4}; end P;
    model Base parameter Count n = 2; parameter Count m = 3; P p[3]; end Base;
    model Derived
        extends Base;
        Real x[(n + 1) * m]; Real w[2 * (n + 1)]; Real z[size(p.y, 1) + 1];
    end Derived;
    model Later
        Real x[(n + 1) * m]; Real w[2 * (n + 1)]; Real z[size(p.y, 1) + 1];
        parameter Count n = 2; parameter Count m = 3; P p[3];
    end Later;""",
        model,
    )
    assert isinstance(x := _dim(flat, "x", 0), ast.Node) or x == 9
    assert [[getattr(d, "value", d) for d in dl] for dl in flat.symbols["w"].dimensions] == [[6]]
    assert [[getattr(d, "value", d) for d in dl] for dl in flat.symbols["p.y"].dimensions] == [
        [3],
        [4],
    ]
    assert isinstance(z := _dim(flat, "z", 0), ast.Node) or z == 4
    assert {name: flat.symbols[name].prefixes for name in ("n", "m")} == {
        "n": ["parameter"],
        "m": ["parameter"],
    }
    assert flat.symbols["n"].value == 2
    assert getattr(m := flat.symbols["m"].value, "value", m) == 3


@pytest.mark.parametrize(
    "plain, expected",
    [
        ("constant Integer m = 2; constant Integer n = m;", 3),
        ("constant Integer n = m; constant Integer m = 2;", 3),
        ("constant Integer m = 2; constant Integer n = 2 * m;", 6),
        ("constant Integer n = 2 * m; constant Integer m = 2;", 6),
    ],
)
def test_constant_bound_to_modified_constant(plain, expected):
    """A constant bound to a modified constant takes the modified value."""
    flat = _flatten_inline(
        f"""
    model Plain {plain} Real x[n]; Real y = n; end Plain;
    model M Plain p(m = 3); end M;""",
        "M",
    )
    value = flat.symbols["p.n"].value
    assert getattr(value, "value", value) == expected
    assert flat.symbols["p.x"].dimensions[1][0].value == expected
    (equation,) = [e for e in flat.equations if e.left.name == "p.y"]
    assert equation.right.value == expected


def test_package_constant_modified_in_extends():
    """A parameter bound to a constant of a redeclared package takes the modified value."""
    flat = _flatten_inline(
        """
    package P
        package PM constant Real T0 = 290; end PM;
        package Two extends PM(T0 = 300); end Two;
        package Three extends PM(T0 = 310); end Three;
        model PortVolume
            replaceable package Medium = PM;
            parameter Real T = Medium.T0;
        end PortVolume;
        model M
            PortVolume a(redeclare package Medium = Two);
            PortVolume b(redeclare package Medium = Three);
            PortVolume c;
        end M;
    end P;""",
        "P.M",
    )
    assert [flat.symbols[n + ".T"].value for n in "abc"] == [300, 310, 290]


@pytest.mark.parametrize("type_use", ["", "parameter Medium.MyReal p_start = 1;"])
def test_package_constant_size_of_modified_array(type_use):
    """A package constant bound to size() of a modified package array folds to its value."""
    flat = _flatten_inline(
        f"""
    package N
        package PM
            type MyReal = Real;
            constant String names[:] = {{"default"}};
            constant Integer nS = size(names, 1);
            constant Integer nX = nS;
            constant Integer nT = 1;
            constant Integer nY = nT;
        end PM;
        package Two extends PM(names = {{"Water", "Air"}}, nT = 2); end Two;
        package Three extends PM(names = {{"a", "b", "c"}}); end Three;
        model Comp
            replaceable package Medium = PM;
            {type_use}
            Real X[Medium.nX];
            parameter Real Y[Medium.nY];
            parameter Real a = Medium.nX;
        end Comp;
        model M
            Comp c1;
            Comp c2(redeclare package Medium = Two);
            Comp c3(redeclare package Medium = Three);
        end M;
    end N;""",
        "N.M",
    )
    components = ("c1", "c2", "c3")
    assert [_dim(flat, c + ".X") for c in components] == [1, 2, 3]
    assert [_dim(flat, c + ".Y") for c in components] == [1, 2, 1]
    assert [flat.symbols[c + ".Medium.nX"].value.value for c in components] == [1, 2, 3]
    assert [flat.symbols[c + ".Medium.nY"].value.value for c in components] == [1, 2, 1]
    assert [flat.symbols[c + ".a"].value for c in components] == [1, 2, 3]


def test_package_constant_if_binding_not_captured():
    """A package constant if-binding never reads same-named symbols of the enclosing model."""
    flat = _flatten_inline(
        """
    package J
        partial package PM
            constant Boolean fixedX = false;
            constant Integer nS = 3;
            constant Integer nX = nS - 1;
            constant Integer nXi = if fixedX then 0 else nS - 1;
        end PM;
        model Comp
            replaceable package Medium = PM;
            parameter Integer k = Medium.nXi;
            Real Xi[Medium.nXi];
            Real X[Medium.nX];
        end Comp;
        model T parameter Integer nS = 99; parameter Boolean fixedX = true; Comp c; end T;
    end J;""",
        "J.T",
    )
    for name in ("c.k", "c.Medium.nXi", "c.Xi"):
        symbol = flat.symbols[name]
        values = [symbol.value, getattr(symbol.value, "value", None), *symbol.dimensions[-1]]
        assert not any(isinstance(v, ast.IfExpression) for v in values), name
    assert flat.symbols["c.k"].value.name == "c.Medium.nXi"
    assert flat.symbols["c.X"].dimensions[-1][0].value == 2
    assert flat.symbols["c.Medium.nX"].value.value == 2
    assert (flat.symbols["nS"].value, flat.symbols["fixedX"].value) == (99, True)


def test_unfoldable_binding_not_stored():
    """An unfoldable binding resolved before flattening never leaves non-flat names."""
    flat = _flatten_inline(
        """
    package N
        package PM
            constant String extra[:] = fill("", 0);
            constant Integer nC = size(extra, 1);
            constant Integer nS = 1;
            constant Integer nX = nS;
        end PM;
        package Two extends PM(nS = 2); end Two;
        model Comp
            replaceable package Medium = PM;
            Real C[Medium.nC];
            Real X[Medium.nX];
            Real y[n];
            parameter Integer n = k;
            parameter Integer k = if b then 1 else 2;
            parameter Boolean b;
        end Comp;
        model M Comp c1; Comp c2(redeclare package Medium = Two); end M;
    end N;""",
        "N.M",
    )
    for c in ("c1", "c2"):
        assert flat.symbols[c + ".Medium.nC"].value.value is None
        assert isinstance(flat.symbols[c + ".k"].value, ast.IfExpression)
    assert [_dim(flat, c + ".X") for c in ("c1", "c2")] == [1, 2]


def test_package_constant_outer_modification():
    """A package constant takes its outermost modification, never an overridden default."""
    flat = _flatten_inline(
        """
    package P
        constant Integer k = 5;
        package Q constant Integer n = 1; end Q;
        package Q2 extends Q(n = 3); end Q2;
        package Q3 extends Q2(n = 4); end Q3;
        package Q4 extends Q(n = k); end Q4;
        model Top Real a[Q.n]; Real b[Q2.n]; Real c[Q3.n]; Real d[Q4.n]; end Top;
    end P;""",
        "P.Top",
    )
    assert [_dim(flat, name) for name in "abc"] == [1, 3, 4]
    assert _dim(flat, "d") != 1


def test_package_constant_literal_expression_modification():
    """A package constant modified to an expression of literals takes its folded value."""
    flat = _flatten_inline(
        """
    package P
        package PM constant Integer c = 1; constant Integer d = 1; end PM;
        package Q extends PM(c = -2, d = 2 * 3); end Q;
        package R extends PM(d = c + 1); end R;
        model Top
            Real x[Q.d]; Real w[R.d]; parameter Integer p = Q.c; Real y;
        equation
            y = Q.c;
        end Top;
    end P;""",
        "P.Top",
    )
    assert _dim(flat, "x") == 6
    assert _dim(flat, "w") != 1
    assert flat.symbols["p"].value == -2
    assert flat.equations[0].right.value == -2


def test_redeclared_package_constant_literal_expression_modification():
    """A constant of a redeclared package takes the folded value of a literal expression."""
    flat = _flatten_inline(
        """
    package P
        package PM constant Integer c = 1; constant Integer d = 1; end PM;
        package Q extends PM(c = -2, d = 2 * 3); end Q;
        model V
            replaceable package Medium = PM;
            Real x[Medium.d]; parameter Integer p = Medium.c; Real y;
        equation
            y = Medium.c;
        end V;
        model Top V v(redeclare package Medium = Q); end Top;
    end P;""",
        "P.Top",
    )
    assert _dim(flat, "v.x") == 6
    assert flat.symbols["v.p"].value == -2
    assert flat.equations[0].right.value == -2


def test_redeclared_package_constant_modified_to_constant_expression():
    """A constant modified to an expression naming another constant takes its folded value."""
    flat = _flatten_inline(
        """
    package P
        package PM
            constant Integer nS = 1; constant Integer nC = 3; constant Real T0 = 290;
        end PM;
        package Q extends PM(nS = nC + 1, T0 = 100 * nC); end Q;
        model V
            replaceable package Medium = PM;
            Real d[Medium.nS]; parameter Real T = Medium.T0; Real y;
        equation
            y = Medium.T0;
        end V;
        model Top V v(redeclare package Medium = Q); end Top;
    end P;""",
        "P.Top",
    )
    assert _dim(flat, "v.d") == 4
    assert flat.symbols["v.T"].value == 300
    assert flat.equations[0].right.value == 300


@pytest.mark.parametrize(
    "packages",
    [
        """
        package PM
            package Inner constant Integer nS = 1; end Inner;
            replaceable package Sub = Inner;
            constant Integer nX = Sub.nS;
        end PM;
        package Inner2 extends PM.Inner(nS = 2); end Inner2;
        package Two extends PM(redeclare package Sub = Inner2); end Two;""",
        """
        package Inner constant Integer nS = 1; end Inner;
        package Inner2 extends Inner(nS = 2); end Inner2;
        package Two constant Integer nX = Inner2.nS; end Two;""",
        """
        constant Integer k = 3;
        package Inner constant Integer nS = 1; end Inner;
        package Inner2 extends Inner(nS = k); end Inner2;
        package Two constant Integer nX = Inner2.nS; end Two;""",
    ],
)
def test_package_constant_bound_to_modified_constant(packages):
    """A package constant bound to a modified constant of another package never takes its default."""
    flat = _flatten_inline(
        f"""
    package P
        {packages}
        model M replaceable package Medium = Two; Real y[Medium.nX]; end M;
        model Top M m; end Top;
    end P;""",
        "P.Top",
    )
    assert _dim(flat, "m.y") != 1


@pytest.mark.parametrize("nested", ["record", "model", "package"])
def test_package_constant_beside_nested_class_modification(nested):
    """A package that also modifies a nested class flattens, never using constant defaults."""
    variability = "constant" if nested == "package" else "parameter"
    flat = _flatten_inline(
        f"""
    package P
        package PM
            {nested} Nested {variability} Integer m = 1; end Nested;
            constant Integer nS = 1;
            constant Integer nX = nS;
            constant Integer nY = 1;
            constant Real T0 = 290;
            constant Real T1 = T0;
        end PM;
        package A extends PM(Nested(m = 2), nS = 3, nY = nS, T0 = 300); end A;
        model Comp
            replaceable package Medium = PM;
            Real x[Medium.nX];
            Real z[Medium.nY];
            Real w[Medium.nS];
            parameter Real T = Medium.T1;
            Real y;
        equation
            y = Medium.T1;
        end Comp;
        model M Comp c(redeclare package Medium = A); end M;
    end P;""",
        "P.M",
    )
    dim = _dim(flat, "c.x")
    assert dim == 3 or isinstance(dim, ast.ComponentRef)
    assert [_dim(flat, name) for name in ("c.z", "c.w")] == [3, 3]
    for value in (flat.symbols["c.T"].value, flat.equations[0].right):
        assert getattr(value, "name", value) in ("c.Medium.T1", 300)


@pytest.mark.parametrize("value", ["size(arr, 1)", "if b then 2 else 3"])
def test_package_constant_bound_to_unfolded_constant(value):
    """A package constant bound to a constant modified to an unfolded value stays symbolic."""
    flat = _flatten_inline(
        f"""
    package P
        constant Real arr[:] = fill(1.0, 3);
        constant Boolean b = size(arr, 1) > 3;
        package PM
            constant Integer nS = 1;
            constant Integer nX = nS;
            constant Integer nY = nS + 1;
        end PM;
        package Two extends PM(nS = {value}); end Two;
        model M replaceable package Medium = PM; Real x[Medium.nX]; Real y[Medium.nY]; end M;
        model Top M m(redeclare package Medium = Two); end Top;
    end P;""",
        "P.Top",
    )
    assert _dim(flat, "m.x") not in (1, 2)
    assert _dim(flat, "m.y") not in (2, 3)
    assert flat.symbols["m.Medium.nX"].value != 1
    assert flat.symbols["m.Medium.nY"].value != 2


@pytest.mark.parametrize(
    "earlier", ["", "parameter Integer k = Medium.Sub.nS;", "Real x[Medium.Sub.nS];"]
)
def test_package_constant_bound_to_registered_nested_constant(earlier):
    """An earlier use of a nested package constant does not change a constant bound to it."""
    flat = _flatten_inline(
        f"""
    package P
        package PM
            package Inner constant Integer nS = 1; end Inner;
            replaceable package Sub = Inner;
            constant Integer nX = Sub.nS;
        end PM;
        package Inner2 extends PM.Inner(nS = 2); end Inner2;
        package Two extends PM(redeclare package Sub = Inner2); end Two;
        model M replaceable package Medium = Two; {earlier} Real y[Medium.nX]; end M;
        model Top M m; end Top;
    end P;""",
        "P.Top",
    )
    assert _dim(flat, "m.y") == 2


@pytest.mark.parametrize(
    "medium, modification",
    [
        ("replaceable package Medium = PartialMedium;", "(redeclare package Medium = R134a)"),
        ("package Medium = R134a;", ""),
    ],
)
def test_package_constant_through_extends(medium, modification):
    """A constant inherited by a package keeps its flat name and its modified value."""
    flat = _flatten_inline(
        f"""
    package Lib
        partial package PartialMedium
            constant Integer nS = 1;
            constant Integer nX = nS;
            constant Real T_ref = 300;
            constant Real T_default = T_ref;
        end PartialMedium;
        package R134a extends PartialMedium(nS = 2); end R134a;
        partial model PartialTest
            {medium}
            parameter Real T_start = Medium.T_default;
            parameter Real X_start[Medium.nX];
        end PartialTest;
        model Ex extends PartialTest{modification}; end Ex;
    end Lib;""",
        "Lib.Ex",
    )
    assert "Medium.nX" in flat.symbols
    assert not any(".PartialMedium." in name for name in flat.symbols)
    assert flat.symbols["T_start"].value == 300
    assert flat.symbols["X_start"].dimensions[-1][0].value == 2


_INHERITED_MEDIUM = """
    package T
        partial package PM
            constant Integer nS = 1;
            constant Integer nX = nS;
            constant Real T1 = 290;
            type MyReal = Real(min = 0);
        end PM;
        package Two extends PM(nS = 2, T1 = 300); end Two;
        package Three = PM(nS = 3, T1 = 310);
        model Base0 replaceable package Medium = PM; end Base0;
        model Base1
            extends Base0;
            Real x[Medium.nX];
            parameter Integer k = Medium.nX + 1;
            Real y[k];
            parameter Real T = Medium.T1;
        end Base1;
        model Sub extends Base1; end Sub;
        model V1
            replaceable package Medium = PM;
            parameter Medium.MyReal p_start = 1;
            Real x[Medium.nX];
        end V1;
        model E1 extends V1; end E1;
        model SubE extends Base1(redeclare package Medium = Three); end SubE;
        model Top
            Sub s1(redeclare package Medium = Two);
            Sub s2(redeclare package Medium = Three);
            Sub s3(Medium(nS = 5));
            Sub s4;
        end Top;
        model TopV
            E1 e1(redeclare package Medium = Two);
            E1 e2(redeclare package Medium = Three);
        end TopV;
    end T;"""


@pytest.mark.parametrize(
    "model, expected",
    [
        ("Top", {"s1": (2, 3, 300), "s2": (3, 4, 310), "s3": (5, 6, 290), "s4": (1, 2, 290)}),
        ("SubE", {"": (3, 4, 310)}),
        ("TopV", {"e1": (2, None, None), "e2": (3, None, None)}),
    ],
)
def test_package_constant_through_extends_chain(model, expected):
    """A dimension through a package redeclared past two extends takes the replacement."""
    flat = _flatten_inline(_INHERITED_MEDIUM, f"T.{model}")
    for component, (nx, ny, t) in expected.items():
        prefix = f"{component}." if component else ""
        assert flat.symbols[f"{prefix}x"].dimensions[-1][0].value == nx
        assert flat.symbols[f"{prefix}Medium.nX"].value.value == nx
        if ny is not None:
            assert flat.symbols[f"{prefix}y"].dimensions[-1][0].value == ny
            assert flat.symbols[f"{prefix}T"].value == t
    assert not any(".PM." in name for name in flat.symbols)


def test_modification_from_outer_package_constant():
    """A modification naming a constant of a package outside the model keeps that package."""
    flat = _flatten_inline(
        """
    package L
        partial package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        package Two extends PM(nS = 2); end Two;
        package Three = PM(nS = 3);
        model Inner parameter Integer n = 1; Real x[n]; end Inner;
        model M Inner i(n = Two.nX); Inner j(n = Three.nX); end M;
        model Top M m; end Top;
    end L;""",
        "L.Top",
    )
    for component, package, value in (("m.i", "Two", 2), ("m.j", "Three", 3)):
        binding = flat.symbols[f"{component}.n"].value
        if isinstance(binding, ast.Primary):
            binding = binding.value
        if isinstance(binding, int):
            assert binding == value
        else:
            assert binding.name == f"L.{package}.nX"


@pytest.mark.parametrize(
    "component, expected",
    [
        ("Comp c(redeclare package Medium = Two);", {"c.X": 2}),
        ("Wrap w;", {"w.c.X": 1, "w.c.Y": 1}),
        ("Wrap w(redeclare package Medium = Two);", {"w.c.X": 2}),
        ("Wrap w(redeclare package Medium = Three);", {"w.c.X": 3, "w.c.Y": 3}),
        ("Wrap w(redeclare package Medium = PM(nX = 4));", {"w.c.X": 4}),
        ("Wrap2 w2(redeclare package Medium = Two);", {"w2.w.c.X": 2}),
        ("WrapV w(redeclare package Medium = Two(nS = 3));", {"w.v": 3, "w.c.X": 3}),
        ("CompExt c(redeclare package Medium = Two);", {"c.X": 2}),
        ("WrapModV w(redeclare package Medium = Two);", {"w.v": 5, "w.c.X": 5}),
        ("WrapV w(redeclare package Medium = Two, Medium(nS = 4));", {"w.v": 4, "w.c.X": 4}),
        ("WrapModV w;", {"w.v": 5, "w.c.X": 5}),
    ],
    ids=[
        "direct",
        "default",
        "nested",
        "nested_three",
        "modifier",
        "two_levels",
        "applied_first",
        "inherited_self",
        "declaration_modifier",
        "element_modifier",
        "declaration_modifier_default",
    ],
)
def test_package_constant_through_nested_redeclare(component, expected):
    """A package passed down as `redeclare package Medium = Medium` is the outer replacement."""
    flat = _flatten_inline(
        f"""
    package N
        partial package PM
            constant String names[:] = {{"a"}};
            final constant Integer nN = size(names, 1);
            constant Integer nS = 1;
            constant Integer nX = nS;
        end PM;
        package Two extends PM(nS = 2); end Two;
        package Three extends PM(nX = 3, names = {{"a", "b", "c"}}); end Three;
        model Comp replaceable package Medium = PM; Real X[Medium.nX]; Real Y[Medium.nN]; end Comp;
        model CompExt extends Comp(redeclare package Medium = Medium); end CompExt;
        model Wrap
            replaceable package Medium = PM;
            Comp c(redeclare package Medium = Medium);
        end Wrap;
        model Wrap2
            replaceable package Medium = PM;
            Wrap w(redeclare package Medium = Medium);
        end Wrap2;
        model WrapV
            replaceable package Medium = PM;
            Real v[Medium.nX];
            Comp c(redeclare package Medium = Medium);
        end WrapV;
        model WrapModV
            replaceable package Medium = PM(nS = 5);
            Real v[Medium.nX];
            Comp c(redeclare package Medium = Medium);
        end WrapModV;
        model M {component} end M;
    end N;""",
        "N.M",
    )
    for name, size in expected.items():
        assert flat.symbols[name].dimensions[-1][0].value == size
    for name in ("c.Medium.nX", "w.c.Medium.nX", "w2.w.c.Medium.nX"):
        if name in flat.symbols:
            assert flat.symbols[name].value.value == expected[name[: -len("Medium.nX")] + "X"]


@pytest.mark.parametrize("h", [2, 3])
def test_package_constant_through_nested_package_redeclare(h):
    """A package passed down as `redeclare package Medium = Medium` keeps its redeclares."""
    flat = _flatten_inline(
        f"""
    package T
        package M1 constant Integer n = 1; end M1;
        package M2 constant Integer n = 2; end M2;
        package M3 constant Integer n = 3; end M3;
        package BaseMed replaceable package Sub = M1; constant Integer nX = Sub.n; end BaseMed;
        model CompS replaceable package Medium = BaseMed; Real X[Medium.nX]; end CompS;
        model WrapS
            replaceable package Medium = BaseMed;
            Real v[Medium.nX];
            CompS c(redeclare package Medium = Medium);
        end WrapS;
        model M
            WrapS s(redeclare package Medium = BaseMed, Medium(redeclare package Sub = M{h}));
        end M;
    end T;""",
        "T.M",
    )
    assert [flat.symbols[n].dimensions[-1][0].value for n in ("s.v", "s.c.X")] == [h, h]


@pytest.mark.parametrize(
    "model, size",
    [
        ("M Base b; end M;", 1),
        ("M Base b(redeclare package Medium = Two); end M;", 2),
        ("M Base b(Medium(nS = 3)); end M;", 3),
        ("M Ext b; end M;", 2),
        ("M Mod b; end M;", 4),
    ],
    ids=["default", "redeclare", "modifier", "extends", "declaration_modifier"],
)
def test_package_constant_through_local_class(model, size):
    """A local class passing down Medium takes the Medium of the enclosing instance."""
    flat = _flatten_inline(
        f"""
    package S
        package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        package Two extends PM(nS = 2); end Two;
        model Vol replaceable package Medium = PM; Real X[Medium.nX]; end Vol;
        model Wrap
            replaceable package Medium = PM;
            Vol v(redeclare package Medium = Medium);
        end Wrap;
        model Base
            replaceable package Medium = PM;
            model Tank = Vol(redeclare package Medium = Medium);
            model Nested = Wrap(redeclare package Medium = Medium);
            model Long extends Vol(redeclare package Medium = Medium); end Long;
            Tank t;
            Tank t2;
            Nested n;
            Long l;
            Vol direct(redeclare package Medium = Medium);
        end Base;
        model Ext extends Base(redeclare package Medium = Two); end Ext;
        model Mod
            replaceable package Medium = PM(nS = 4);
            model Tank = Vol(redeclare package Medium = Medium);
            model Nested = Wrap(redeclare package Medium = Medium);
            model Long extends Vol(redeclare package Medium = Medium); end Long;
            Tank t;
            Tank t2;
            Nested n;
            Long l;
            Vol direct(redeclare package Medium = Medium);
        end Mod;
        model {model}
    end S;""",
        "S.M",
    )
    assert [_dim(flat, f"b.{c}.X") for c in ("t", "t2", "n.v", "direct")] == [size] * 4
    # A long class definition finds only its own inherited Medium, which has the default
    assert not isinstance(_dim(flat, "b.l.X"), int)


def test_package_constant_through_component_of_same_class():
    """A package passed to a component of the same class comes from the outer instance."""
    flat = _flatten_inline(
        """
    package S
        package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        package Two extends PM(nS = 2); end Two;
        model Vol replaceable package Medium = PM; Real X[Medium.nX]; end Vol;
        model Slot
            replaceable package Medium = PM;
            replaceable model H = Vol;
            H h(redeclare package Medium = Medium);
        end Slot;
        model M Slot s(redeclare package Medium = Two, redeclare model H = Slot); end M;
    end S;""",
        "S.M",
    )
    assert _dim(flat, "s.h.h.X") == 2


@pytest.mark.parametrize("component, size", [("Pump p", 1), ("Local p", 3)])
def test_package_constant_through_shared_declaration(component, size):
    """A package passed between classes that inherit the same declaration is still resolved."""
    flat = _flatten_inline(
        f"""
    package S
        package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        partial model Port replaceable package Medium = PM; end Port;
        model Vol extends Port; Real X[Medium.nX]; end Vol;
        model Pump extends Port; Vol v(redeclare package Medium = Medium); end Pump;
        model M
            package Medium = PM(nS = 3);
            model Local = Pump(redeclare package Medium = Medium);
            {component};
        end M;
    end S;""",
        "S.M",
    )
    assert _dim(flat, "p.v.X") == size


def test_outer_modified_constant_of_inherited_constrained_component():
    """Outer modifiers win over an inherited component's constraining-clause modifiers."""
    flat = _flatten_inline(
        """
    package P
        model Consts constant Integer n = 1; constant Integer j = 1; end Consts;
        model Arr parameter Integer n = 1; Real v[n]; end Arr;
        model Holder
            replaceable Consts a constrainedby Consts(n = 3);
            Arr l(n = a.n);
            parameter Integer h = a.j;
            Real z[h];
        end Holder;
        model Derived extends Holder; end Derived;
        model M Derived i(a(n = 7, j = 8)); Derived k(a(n = 5, j = 6)); end M;
    end P;""",
        "P.M",
    )
    dims = {name: _dim(flat, name) for name in ("i.l.v", "i.z", "k.l.v", "k.z")}
    assert dims == {"i.l.v": 7, "i.z": 8, "k.l.v": 5, "k.z": 6}
    values = {name: flat.symbols[name].value for name in ("i.l.n", "i.h", "k.l.n", "k.h")}
    assert values == {"i.l.n": 7, "i.h": 8, "k.l.n": 5, "k.h": 6}


@pytest.mark.parametrize(
    "model, name, sizes",
    [("Pass", "c.h", [2, 3]), ("PassTwice", "p.c.h", [2, 3]), ("Direct", "c.h", [1, 2])],
)
def test_dimension_in_passed_down_replacement(model, name, sizes):
    """A dimension uses the clause modifiers of the final replacement (MLS 7.3.2)."""
    flat = _flatten_inline(
        """
    package S
        partial model P
            parameter Integer n = 1; parameter Integer k = n + 1; Real y[n]; Real z[k];
        end P;
        model A extends P; end A;
        model B extends P; end B;
        partial model Outer replaceable model H = A constrainedby P(final n = 2); end Outer;
        model Cycle replaceable model H = A constrainedby P; H h; end Cycle;
        model Plain
            replaceable model H = P constrainedby P; Cycle c(redeclare model H = H);
        end Plain;
        model Pass extends Outer; Cycle c(redeclare model H = H); end Pass;
        model PassTwice extends Outer; Plain p(redeclare model H = H); end PassTwice;
        model Direct Cycle c(redeclare model H = B); end Direct;
    end S;""",
        f"S.{model}",
    )
    assert [_dim(flat, f"{name}.{array}") for array in ("y", "z")] == sizes


@pytest.mark.parametrize(
    "model, expected",
    [
        ("S.M", {"d.v": 4, "d.w": 5, "e.v": 6, "e.w": 7}),
        ("S.N", {"a.v": 6, "a.w": 3, "b.v": 7, "b.w": 8}),
    ],
)
def test_dimension_using_parameter_of_constrained_type(model, expected):
    """A clause that modifies only an attribute of a simple type leaves dimensions concrete."""
    flat = _flatten_inline(
        """
    package S
        type Cnt = Integer(min = 0);
        model Sized
            Real v[n];
            parameter Integer m = n + 1;
            Real w[m];
            replaceable parameter Integer n = 4;
        end Sized;
        model M
            replaceable type U = Cnt constrainedby Integer(min = 2);
            Sized d(redeclare parameter U n);
            Sized e(redeclare parameter U n = 6);
        end M;
        model Direct
            replaceable type U = Cnt constrainedby Integer(min = 2);
            parameter U n = 6;
            Real v[n];
            Real w[k];
            parameter U k = 3;
        end Direct;
        model N
            Direct a;
            Direct b(n = 7, k = 8);
        end N;
    end S;""",
        model,
    )
    assert {name: _dim(flat, name) for name in expected} == expected


_CONSTRAINED_CHAIN = "replaceable Chain a constrainedby Chain(y = {1, 2, 3}, n = 3);"
_MODIFIED_CHAIN = "Chain a(y = {1, 2, 3}, n = 3);"
_CONSTRAINED_TABLE = "replaceable Table a constrainedby Table(redeclare parameter Real t[5, 4]);"


@pytest.mark.parametrize(
    "component, name, expected",
    [
        ("Pipe p(redeclare package Medium = Two, redeclare model HT = LHT);", "p.ht.X", 2),
        ("Pipe q(redeclare package Medium = Two);", "q.ht.X", 2),
        ("RTP r(redeclare package Medium = Two, redeclare Fast com);", "r.com.X", 2),
        ("Plain u(redeclare package Medium = Two);", "u.com.X", 2),
        ("Own o;", "o.X", 2),
        ("Real x[w.c.k]; W w;", "x", 7),
        ("Real x[v.c.k]; V v;", "x", 4),
        (
            "extends PHT(redeclare replaceable package Medium = PM constrainedby PM(nS = 2));",
            "X",
            2,
        ),
        ("PHT h(redeclare replaceable package Medium = PM constrainedby PM(nS = 2));", "h.X", 2),
        ("Holder g(redeclare replaceable Arr a constrainedby Arr(n = 3));", "g.a.v", 3),
        ("Holder g(redeclare replaceable Arr a(n = 3) constrainedby Arr);", "g.a.v", 3),
        ("Derived d(redeclare package Medium = One);", "d.X", 2),
        ("DerivedC d(redeclare SubArr a);", "d.a.v", 3),
        ("Real x[u.c.k]; U u(redeclare Cmp c);", "x", 7),
        ("Wrap w(redeclare package Medium = One);", "w.c.X", 2),
        (
            "Pass w(redeclare replaceable package Medium = One constrainedby PM(nS = 2));",
            "w.c.X",
            2,
        ),
        (
            "extends Pass(redeclare replaceable package Medium = One constrainedby PM(nS = 2));",
            "c.X",
            2,
        ),
        ("Pass w(redeclare package Medium = Two);", "w.c.X", 2),
        (
            "extends MidP(redeclare replaceable package Medium = PM constrainedby PM(nS = 2));",
            "X",
            2,
        ),
        (
            "extends MidP(redeclare replaceable package Medium = PM constrainedby PM(nS = 2));",
            "Y",
            2,
        ),
        ("extends MidH(redeclare replaceable Arr a constrainedby Arr(n = 3));", "Y", 3),
        ("replaceable Chain a constrainedby Chain(n = 3);", "a.u", 4),
        ("replaceable Chain a constrainedby Chain(n = 3);", "a.w", 5),
        ("ChainHolder h;", "h.a.u", 4),
        ("Chain c(n = 5);", "c.u", 6),
        ("Chain c(n = 5);", "c.w", 7),
        (_CONSTRAINED_CHAIN + " Real z[a.k];", "z", 4),
        (_CONSTRAINED_CHAIN + " Real z[a.n];", "z", 3),
        (_CONSTRAINED_CHAIN + " parameter Integer m = a.n; Real z[m];", "z", 3),
        (_CONSTRAINED_CHAIN + " Real z[a.k + 1];", "z", 5),
        (_CONSTRAINED_CHAIN + " Real z[size(a.y, 1)];", "z", 3),
        (_MODIFIED_CHAIN + " Real z[a.k];", "z", 4),
        (_MODIFIED_CHAIN + " Real z[a.n];", "z", 3),
        (_MODIFIED_CHAIN + " parameter Integer m = a.n; Real z[m];", "z", 3),
        (_MODIFIED_CHAIN + " Real z[a.k + 1];", "z", 5),
        (_MODIFIED_CHAIN + " Real z[size(a.y, 1)];", "z", 3),
        ("In i;", "i.a.v", 7),
        ("In i;", "i.b.v", 4),
        ("Later o(q = 5);", "o.a.v", 5),
        ("Later o(q = 5);", "o.b.v", 5),
        ("Later o(q = 5);", "o.u", 5),
        (
            "replaceable Consts a constrainedby Consts(n = 3); parameter Integer m = a.k;"
            " Real z[m];",
            "z",
            4,
        ),
        ("Consts a(n = 5); parameter Integer m = a.k; Real z[m];", "z", 6),
        ("PipeK p; Real y[p.ht.k];", "y", 5),
        ("PipeK p; parameter Integer m = p.ht.k; Real z[m];", "z", 5),
        ("PK c(k = 5); Real y[c.k];", "y", 5),
        ("extends MidK(redeclare replaceable Consts a constrainedby Consts(n = 3));", "u", 4),
        ("extends MidK(a(n = 5));", "u", 6),
        (_CONSTRAINED_TABLE, "a.y", 5),
        (_CONSTRAINED_TABLE, "a.z", 4),
        ("Table a;", "a.y", 2),
        ("Table a;", "a.z", 3),
    ],
    ids=[
        "class_redeclared",
        "class",
        "component_redeclared",
        "no_modifiers",
        "package",
        "outside_reference",
        "outside_reference_no_modifiers",
        "extends_redeclare_package",
        "redeclare_package",
        "redeclare_component",
        "redeclare_component_no_modifiers",
        "subsequent_redeclare_package",
        "subsequent_redeclare_component",
        "redeclare_declared_component",
        "passed_through_redeclare_package",
        "passed_through_outer_redeclare_package",
        "passed_through_extends_redeclare_package",
        "passed_through_outer_redeclare_package_no_modifiers",
        "two_level_extends_redeclare_package",
        "two_level_extends_redeclare_package_parameter",
        "two_level_extends_redeclare_component",
        "parameter_chain",
        "parameter_chain_expression",
        "parameter_chain_nested",
        "parameter_chain_modified",
        "parameter_chain_expression_modified",
        "flattened_reference",
        "flattened_reference_literal",
        "flattened_reference_parameter",
        "flattened_reference_expression",
        "flattened_reference_size",
        "flattened_reference_modified",
        "flattened_reference_literal_modified",
        "flattened_reference_parameter_modified",
        "flattened_reference_expression_modified",
        "flattened_reference_size_modified",
        "flattened_modifier_reference",
        "flattened_modifier_reference_modified",
        "later_modifier_reference",
        "later_modifier_reference_no_modifiers",
        "later_reference_outside",
        "flattened_constant_reference",
        "flattened_constant_reference_modified",
        "flattened_reference_class_type",
        "flattened_reference_class_type_parameter",
        "flattened_reference_class_type_modified",
        "extends_redeclare_component_binding",
        "extends_modified_component_binding",
        "later_array_size",
        "later_array_size_second_axis",
        "later_array_size_no_modifiers",
        "later_array_size_second_axis_no_modifiers",
    ],
)
def test_dimension_under_constraining_modifiers(component, name, expected):
    """A dimension uses constraining-clause modifiers, below those of the declaration."""
    flat = _flatten_inline(
        f"""
    package N
        partial package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        package Two extends PM(nS = 2); end Two;
        model PHT replaceable package Medium = PM; Real X[Medium.nX]; end PHT;
        model LHT extends PHT; end LHT;
        model Fast extends PHT; end Fast;
        model Pipe
            replaceable package Medium = PM;
            replaceable model HT = PHT constrainedby PHT(redeclare final package Medium = Medium);
            HT ht;
        end Pipe;
        model RTP
            replaceable package Medium = PM;
            replaceable PHT com constrainedby PHT(redeclare final package Medium = Medium);
        end RTP;
        model Plain
            replaceable package Medium = PM;
            replaceable PHT com(redeclare package Medium = Medium) constrainedby PHT;
        end Plain;
        model Own
            replaceable package Medium = PM constrainedby PM(nS = 2);
            Real X[Medium.nX];
        end Own;
        model Cmp parameter Integer k = 1; end Cmp;
        model W replaceable Cmp c constrainedby Cmp(k = 7); end W;
        model V Cmp c(k = 4); end V;
        model Arr parameter Integer n = 1; Real v[n]; end Arr;
        model Holder replaceable Arr a; end Holder;
        package One extends PM; end One;
        model Derived
            extends PHT(redeclare replaceable package Medium = PM constrainedby PM(nS = 2));
        end Derived;
        model SubArr extends Arr; end SubArr;
        model DerivedC
            extends Holder(redeclare replaceable Arr a constrainedby Arr(n = 3));
        end DerivedC;
        model SubCmp extends Cmp; end SubCmp;
        model U replaceable SubCmp c constrainedby Cmp(k = 7); end U;
        model Wrap
            replaceable package Medium = PM constrainedby PM(nS = 2);
            PHT c(redeclare package Medium = Medium);
        end Wrap;
        model Pass
            replaceable package Medium = PM; PHT c(redeclare package Medium = Medium);
        end Pass;
        model MidP extends PHT; parameter Integer k = Medium.nX; Real Y[k]; end MidP;
        model MidH extends Holder; Real Y[a.n]; end MidH;
        model Chain
            parameter Integer n = 1; parameter Integer k = n + 1; Real u[k]; Real w[k + 1];
            parameter Real y[:] = {{1}};
        end Chain;
        model ChainHolder replaceable Chain a constrainedby Chain(n = 3); end ChainHolder;
        model In
            replaceable Cmp c constrainedby Cmp(k = 7); Cmp d(k = 4); Arr a(n = c.k); Arr b(n = d.k);
        end In;
        model Later
            replaceable Arr a(n = p) constrainedby Arr(n = 3); Arr b(n = p); Real u[p];
            parameter Integer p = q; parameter Integer q = 2;
        end Later;
        model Consts constant Integer n = 1; constant Integer k = n + 1; end Consts;
        model MidK replaceable Consts a; parameter Integer m = a.k; Real u[m]; end MidK;
        model PK parameter Integer k = 1; end PK;
        model PipeK replaceable model HT = PK constrainedby PK(k = 5); HT ht; end PipeK;
        model Table
            Real y[size(t, 1)]; Real z[size(t, 2)]; replaceable parameter Real t[2, 3];
        end Table;
        model M {component} end M;
    end N;""",
        "N.M",
    )
    assert _dim(flat, name) == expected


@pytest.mark.parametrize(
    "model, name, expected, index",
    [
        ("M", "h.a.v", "h.a.n", None),
        ("M", "x", "h.a.n", None),
        ("Unset", "a.v", "n", None),
        ("Subscript", "a.v", "n", 2),
    ],
)
def test_symbolic_dimension_name(model, name, expected, index):
    """A dimension kept symbolic names the flat parameter, unless it is unset or subscripted."""
    flat = _flatten_inline(
        """
    package N
        model Arr parameter Integer n = 1; Real v[n]; end Arr;
        model Bare parameter Integer k; parameter Integer n; Real v[n]; end Bare;
        function f input Integer u; output Integer y; algorithm y := u; end f;
        model Holder Arr a(n = f(2)); end Holder;
        model M parameter Integer n = 7; Real x[h.a.n]; Holder h; end M;
        model Unset replaceable Bare a constrainedby Bare(k = 3); end Unset;
        model Sized parameter Integer n[2] = {1, 2}; Real v[n[2]]; end Sized;
        model Subscript Sized a; end Subscript;
    end N;""",
        f"N.{model}",
    )
    dim = _dim(flat, name)
    assert str(dim) == expected
    assert getattr(dim.indices[0][0], "value", None) == index


@pytest.mark.parametrize("holder", ["HolderAfter", "MidH"])
@pytest.mark.parametrize(
    "redeclare, expected",
    [("redeclare Base c(n = 4)", 4), ("redeclare Two c", 2), ("redeclare Three c", 3)],
)
def test_dimension_member_of_redeclared_component(holder, redeclare, expected):
    """A dimension using a later or inherited redeclared component's member folds to it."""
    flat = _flatten_inline(
        f"""
    package P
        model Base parameter Integer n = 1; end Base;
        model Two extends Base(n = 2); end Two;
        model Three extends Base(n = 3); end Three;
        model Arr parameter Integer n = 1; Real v[n]; end Arr;
        model HolderAfter
            parameter Integer k = c.n; Real x[c.n]; Real y[k]; Arr i(n = c.n);
            replaceable Base c;
        end HolderAfter;
        model BaseH replaceable Base c; end BaseH;
        model MidH
            extends BaseH; parameter Integer k = c.n; Real x[c.n]; Real y[k]; Arr i(n = c.n);
        end MidH;
        model HolderBefore replaceable Base c; Real x[c.n]; end HolderBefore;
        model M {holder} h({redeclare}); HolderBefore b(redeclare Two c); HolderAfter a(c(n = 6)); end M;
    end P;""",
        "P.M",
    )
    assert flat.symbols["h.c.n"].value == expected
    assert [_dim(flat, f"h.{n}") for n in ("x", "y", "i.v")] == [expected] * 3
    assert (_dim(flat, "b.x"), _dim(flat, "a.x")) == (2, 6)


def test_dimension_parameter_binding_cycle():
    """A cyclic parameter binding leaves a dimension symbolic instead of recursing."""
    flat = _flatten_inline(
        """
    model Plain Real x[n]; parameter Integer n = m; parameter Integer m = n; end Plain;
    model Inner parameter Integer n = 1; end Inner;
    model Mod
        Inner i(n = a);
        parameter Integer a = b;
        parameter Integer b = a;
        Real x[a];
    end Mod;
    model M Plain p; Mod q; end M;""",
        "M",
    )
    assert isinstance(flat.symbols["q.x"].dimensions[1][0], ast.ComponentRef)
    assert isinstance(flat.symbols["p.x"].dimensions[1][0], ast.ComponentRef)


def test_dimension_parameter_chain_resolved_once(monkeypatch):
    """Each parameter of a chain flattened later has its binding resolved once."""
    resolve = _flattening._resolve_unflattened_binding
    calls = []

    def count(symbol, *args, **kwargs):
        calls.append(symbol.name)
        return resolve(symbol, *args, **kwargs)

    monkeypatch.setattr(_flattening, "_resolve_unflattened_binding", count)
    chain = " ".join(f"parameter Integer n{i} = n{i + 1} + 1;" for i in range(9))
    flat = _flatten_inline(f"model M Real x[n0]; {chain} parameter Integer n9 = 1; end M;", "M")
    assert flat.symbols["x"].dimensions[0][0].value == 10
    assert max(calls.count(name) for name in set(calls)) == 1


@pytest.mark.parametrize(
    "decls, expected",
    [
        ("Real x[size(p.y, 1)];", 3),
        ("Real x[size(p.y, 2)];", 2),
        ("Real x[size(p.w, 2)];", 2),
        ("parameter Integer n = size(p.y, 1); Real x[n];", 3),
        ("Real x[p[1].n];", 2),
    ],
)
def test_dimension_size_of_component_array(decls, expected):
    """size() of a member of an array of components counts the component dimensions."""
    flat = _flatten_inline(
        f"""
    model P
        parameter Real y[2] = {{1, 2}};
        parameter Real w[:] = {{1, 2}};
        parameter Integer n = size(y, 1);
        Real z[size(w, 1)];
    end P;
    model M P p[3]; {decls} end M;""",
        "M",
    )
    assert _dim(flat, "p.z", 1) == 2
    assert _dim(flat, "x", 0) == expected


@pytest.mark.parametrize(
    "redeclare, dims, size",
    [
        ("Real t[3, 2] = {{0, 1}, {1, 2}, {2, 3}}", [3, 2], 3),
        ("Real t[:, :] = {{0, 1}, {1, 2}, {2, 3}}", None, 3),
        ("Len t[3, 2] = {{0, 1}, {1, 2}, {2, 3}}", [3, 2], 3),
        ("Real t[m, 2] = {{0, 1}, {1, 2}, {2, 3}}", [3, 2], 3),
        ("Real t[2, m] = {{0, 1, 2}, {1, 2, 3}}", [2, 3], 2),
        ("Len t[m, 2] = {{0, 1}, {1, 2}, {2, 3}}", [3, 2], 3),
        ("E t[m, 2] = {{E.a, E.b}, {E.b, E.a}, {E.a, E.a}}", [3, 2], 3),
        ("Real t = {{4, 5}}", [1, 2], 1),
    ],
)
@pytest.mark.parametrize(
    "use, prefix",
    [
        ("extends Table({});", ""),
        ("Table tab({});", "tab."),
        ("extends Mid({});", ""),
    ],
)
def test_dimension_size_of_redeclared_array(use, prefix, redeclare, dims, size):
    """size() of a redeclared parameter array uses the dimensions of the redeclaration."""
    element = redeclare.split()[0]
    declared = "E t[1, 2] = {{E.a, E.b}}" if element == "E" else "Real t[1, 2] = {{0, 0}}"
    flat = _flatten_inline(
        f"""
    type Len = Real(unit = "m");
    type E = enumeration(a, b);
    model Table
        replaceable parameter {declared};
        parameter Integer n = size(t, 1);
        Real y[size(t, 1)];
        Real z[n];
    end Table;
    model Mid extends Table; end Mid;
    model M
        parameter Integer m = 3;
        {use.format("redeclare parameter " + redeclare)}
    end M;""",
        "M",
    )
    if dims is not None:
        assert [dim.value for dim in flat.symbols[prefix + "t"].dimensions[-1]] == dims
    for name in ("y", "z"):
        assert _dim(flat, prefix + name) == size


@pytest.mark.parametrize(
    "model, sizes",
    [
        ("extends Table(redeclare parameter Real t[3, 2] = {{0, 1}, {1, 2}, {2, 3}});", {"": 3}),
        ("extends Table(redeclare parameter Real t[:, 2] = {{0, 1}, {1, 2}, {2, 3}});", {"": 3}),
        ("extends Mid(redeclare parameter Real t[3, 2] = {{0, 1}, {1, 2}, {2, 3}});", {"": 3}),
        ("extends Table(redeclare parameter Real t[m, 2]); parameter Integer m = 3;", {"": 3}),
        ("Table tab(redeclare parameter Real t[m + 1, 2]); parameter Integer m = 3;", {"tab.": 4}),
        ("Sized x; Sized x2(redeclare parameter Real t[4, 2]);", {"x.": 3, "x2.": 4}),
        # The size named k is that of Named, not of the model
        ("Named a(k = 4); Named b; parameter Integer k = 9;", {"a.": 4, "b.": 3}),
    ],
)
def test_dimension_size_of_array_redeclared_after_use(model, sizes):
    """size() in a declaration before the redeclared array uses the new dimensions."""
    flat = _flatten_inline(
        f"""
    model Table
        parameter Integer n = size(t, 1);
        Real y[size(t, 1)];
        Real z[n];
        Real w[n + 1];
        replaceable parameter Real t[1, 2] = {{{{0, 0}}}};
    end Table;
    model Base replaceable parameter Real t[1, 2] = {{{{0, 0}}}}; end Base;
    model Mid
        extends Base;
        parameter Integer n = size(t, 1);
        Real y[size(t, 1)];
        Real z[n];
        Real w[n + 1];
    end Mid;
    model Sized extends Table(redeclare replaceable parameter Real t[3, 2]); end Sized;
    model Named
        parameter Integer k = 3;
        extends Table(redeclare parameter Real t[k, 2]);
    end Named;
    model M {model} end M;""",
        "M",
    )
    for prefix, size in sizes.items():
        assert [_dim(flat, prefix + name) for name in "yzw"] == [size, size, size + 1]


@pytest.mark.parametrize("size_first", [True, False])
@pytest.mark.parametrize("type_name", ["Real", "Len"])
@pytest.mark.parametrize(
    "redeclare, sizes",
    [
        # The record binding is not applied, so r.n is unknown
        ("t[r.n, 2]", {"y": None, "z": None, "c": 2}),
        ("t[n, 2]", {"y": None, "z": None, "c": 2}),
        ("t[m, 2]", {"y": 3, "z": 4, "c": 2}),
        (
            "t[:, 2] = {{0, 1}, {1, 2}, {2, 3}} constrainedby Real(min = 0)",
            {"y": 3, "z": 4},
        ),
    ],
)
def test_dimension_size_of_redeclared_array_with_unknown_size(
    redeclare, sizes, type_name, size_first
):
    """size() of a redeclared array does not fold from the binding that is replaced."""
    table = f"replaceable parameter {type_name} t[1, 1] = {{{{0}}}};"
    uses = """
        parameter Integer k = size(t, 1);
        Real y[size(t, 1)];
        Real z[k + 1];
        Real c[size(t, 2)];"""
    flat = _flatten_inline(
        f"""
    type Len = Real(unit = "m");
    record R parameter Integer n = 3; end R;
    model Table {uses + table if size_first else table + uses} end Table;
    model M
        parameter R r = R(n = 5);
        parameter Integer n;
        parameter Integer m = 3;
        extends Table(redeclare replaceable parameter {type_name} {redeclare});
    end M;""",
        "M",
    )
    for name, size in sizes.items():
        dim = flat.symbols[name].dimensions[0][0]
        assert (dim.value if isinstance(dim, ast.Primary) else None) == size


@pytest.mark.parametrize(
    "model, sizes",
    [
        ("extends B; Real y[size(t, 1)]; Real z[k + 1];", {"y": 3, "z": 4}),
        (
            "Real y[size(t, 1)]; Real z[k + 1]; parameter Real t[m + 1] = {1, 2, 3};",
            {"y": 3, "z": 4},
        ),
        ("parameter Integer u; parameter Real t[u] = {1, 2, 3}; Real y[size(t, 1)];", {"y": 3}),
    ],
)
def test_dimension_size_of_array_with_unresolved_size(model, sizes):
    """size() uses the binding when the declared size is not known at that point."""
    flat = _flatten_inline(
        f"""
    model B parameter Integer n = 3; parameter Real t[n] = {{1, 2, 3}}; end B;
    model M
        parameter Integer m = 2;
        parameter Integer k = size(t, 1);
        {model}
    end M;""",
        "M",
    )
    assert {name: _dim(flat, name) for name in sizes} == sizes


@pytest.mark.parametrize("element", ["Real", "E"])
@pytest.mark.parametrize("instantiate", [tree.instantiate, tree.flatten_class])
def test_walk_redeclared_array(instantiate, element):
    """Walking a class with redeclared dimensions does not follow their scope."""
    ast_tree = parser.parse(
        f"""
    type E = enumeration(a, b);
    model Tab replaceable parameter {element} t[1, 2]; end Tab;
    model M parameter Integer k = 2; Tab c(redeclare parameter {element} t[k, 2]); end M;"""
    )
    tree.TreeWalker().walk(tree.TreeListener(), instantiate(ast_tree, "M"))


@pytest.mark.parametrize("outer, size", [("t = {{4, 5}, {6, 7}, {8, 9}}", 3), ("t[1, 2]", 1)])
def test_dimension_size_of_twice_redeclared_array(outer, size):
    """The outermost redeclaration that states dimensions decides them."""
    flat = _flatten_inline(
        f"""
    model Table replaceable parameter Real t[2, 2]; Real y[size(t, 1)]; end Table;
    model Mid extends Table(redeclare replaceable parameter Real t[3, 2]); end Mid;
    model M extends Mid(redeclare parameter Real {outer}); end M;""",
        "M",
    )
    assert [dim.value for dim in flat.symbols["t"].dimensions[0]] == [size, 2]
    assert _dim(flat, "y") == size


@pytest.mark.parametrize("size, outer", [("3", 3), ("k", 5), ("k + 1", 6)])
def test_dimension_in_redeclared_component_array(size, outer):
    """Dimensions inside a redeclared array of components fold for any size of the array."""
    flat = _flatten_inline(
        f"""
    model P parameter Integer n = 1; Real v[n]; parameter Real w[4]; Real u[size(w, 1)]; end P;
    model Base replaceable P p[2]; end Base;
    model M parameter Integer k = 5; Base b(redeclare P p[{size}](each n = 7)); end M;""",
        "M",
    )
    assert _dim(flat, "b.p.v", 1) == outer
    assert (_dim(flat, "b.p.v"), _dim(flat, "b.p.u")) == (7, 4)


@pytest.mark.parametrize(
    "model, expected",
    [
        ("Base b(redeclare P p[k + 1]); parameter Integer k = 5;", {"b": 6}),
        ("extends Base(redeclare P p[k]); parameter Integer k = 5;", {"": 5}),
        # Both the replaced and the new size are named n, in different scopes
        (
            "parameter Integer n = 6; Base b(redeclare P p[n]);"
            " Base c(n = 3, redeclare P p[n + 1]);",
            {"b": 6, "c": 7},
        ),
        ("Mid a(k = 7); Mid c;", {"a.b": 7, "c.b": 5}),
        ("Mid a(b(redeclare P p[j])); parameter Integer j = 8;", {"a.b": 8}),
    ],
)
def test_dimension_scope_of_redeclared_component_array(model, expected):
    """Names in the dimensions of a redeclaration are looked up where it is written."""
    flat = _flatten_inline(
        f"""
    model P parameter Real w[4]; end P;
    model Base
        parameter Integer n = 2;
        replaceable P p[n];
        Real y[size(p.w, 1)];
        Real z[size(p.w, 2)];
    end Base;
    model Mid parameter Integer k = 5; Base b(redeclare replaceable P p[k]); end Mid;
    model M {model} end M;""",
        "M",
    )
    for path, size in expected.items():
        prefix = path + "." if path else ""
        assert [d[0].value for d in flat.symbols[prefix + "p.w"].dimensions[-2:]] == [size, 4]
        assert (_dim(flat, prefix + "y"), _dim(flat, prefix + "z")) == (size, 4)


@pytest.mark.parametrize("size, extra", [("k", 0), ("k + 1", 1)])
def test_dimension_of_redeclaration_in_local_short_class(size, extra):
    """A name in a short class redeclaration belongs to the enclosing component (MLS 4.5.1)."""
    flat = _flatten_inline(
        f"""
    model Tab replaceable parameter Real t[1, 2]; Real y[size(t, 1)]; end Tab;
    model Cell parameter Real c[4]; end Cell;
    model Grp replaceable Cell p[1]; end Grp;
    model Outer
        parameter Integer k = 3;
        model T = Tab(redeclare parameter Real t[{size}, 2]);
        model G = Grp(redeclare Cell p[{size}]);
        T a;
        G g;
    end Outer;
    model M parameter Integer k = 20; Outer b(k = 5); Outer c(k = 7); end M;""",
        "M",
    )
    for name, k in (("b", 5), ("c", 7)):
        assert [dim.value for dim in flat.symbols[name + ".a.t"].dimensions[-1]] == [k + extra, 2]
        assert _dim(flat, name + ".a.y") == k + extra
        assert [d[0].value for d in flat.symbols[name + ".g.p.c"].dimensions[-2:]] == [k + extra, 4]


@pytest.mark.parametrize(
    "model, name, expected",
    [
        ("Tab c(redeclare parameter Real t[Lib.k]);", "c.t", 3),
        ("Tab c(redeclare parameter Real t[Lib.PM.nX]);", "c.t", 2),
        # The model's own nq is not the nq of the package that has the redeclaration
        ("parameter Integer nq = 3; Lib.PM.Q c;", "c.t", 2),
    ],
)
def test_dimension_of_redeclaration_using_package_constant(model, name, expected):
    """A package constant in the dimensions of a redeclaration folds to its value."""
    flat = _flatten_inline(
        f"""
    model Tab replaceable parameter Real t[7]; end Tab;
    package Lib
        constant Integer k = 3;
        package PM
            constant Integer nX = 2;
            constant Integer nq = 2;
            model Q = Tab(redeclare parameter Real t[nq]);
        end PM;
    end Lib;
    model M {model} end M;""",
        "M",
    )
    assert _dim(flat, name) == expected


@pytest.mark.parametrize("size, expected", [("k", 5), ("k + 1", 6)])
def test_dimension_of_redeclaration_using_modified_constant(size, expected):
    """A redeclared size never folds from the default of a modified constant."""
    flat = _flatten_inline(
        f"""
    model Tab replaceable parameter Real t[1, 2]; end Tab;
    model Outer
        constant Integer k = 3;
        model L extends Tab(redeclare parameter Real t[{size}, 2]); end L;
        L a;
    end Outer;
    model M Outer c(k = 5); end M;""",
        "M",
    )
    dim = _dim(flat, "c.a.t")
    assert isinstance(dim, ast.Node) or dim == expected


def test_dimension_of_redeclaration_using_bound_record():
    """A redeclared size does not fold from the record default that a binding replaces."""
    flat = _flatten_inline(
        """
    record R parameter Integer n = 3; end R;
    model P parameter Real w[4]; end P;
    model Base replaceable P p[2]; Real y[size(p.w, 1)]; end Base;
    model M parameter R r = R(n = 5); Base b(redeclare P p[r.n + 1]); end M;""",
        "M",
    )
    assert _dim(flat, "b.y") not in (2, 4)


def test_dimension_size_of_symbolic_component_axis():
    """size() on a symbolic component axis stays symbolic, not the colon member's length."""
    flat = _flatten_inline(
        """
    model P parameter Real y[:] = {1, 2}; end P;
    model M
        parameter Integer n; P p[n]; Real x[size(p.y, 1)]; Real z[size(p.y, 2)];
        parameter P q[:]; Real u[size(q.y, 1)]; Real w[size(q.y, 2)];
    end M;""",
        "M",
    )
    assert not isinstance(_dim(flat, "x", 0), int)
    assert _dim(flat, "z", 0) == 2
    assert not isinstance(_dim(flat, "u", 0), int)
    assert _dim(flat, "w", 0) == 2


@pytest.mark.parametrize(
    "classes",
    [
        "model M Real x[size(p.y, 1)]; P p[3]; end M;",
        "model B P p[3]; end B; model M extends B; Real x[size(p.y, 1)]; end M;",
    ],
)
def test_dimension_size_of_unflattened_component_array(classes):
    """size() of a member of a later-flattened array of components never folds to the member axis."""
    flat = _flatten_inline(f"model P parameter Real y[4] = ones(4); end P; {classes}", "M")
    assert isinstance(dim := _dim(flat, "x", 0), ast.Node) or dim == 3


def test_dimension_size_of_variable_array_redeclared_after_use():
    """size() of a later variable array never folds to the dimension that a redeclare replaces."""
    flat = _flatten_inline(
        """
    model Base Real x[size(v, 1)]; Real y[2 * size(v, 1)]; replaceable Real v[1]; end Base;
    model M extends Base(redeclare Real v[3]); end M;""",
        "M",
    )
    assert isinstance(dim := _dim(flat, "x", 0), ast.Node) or dim == 3
    assert isinstance(dim := _dim(flat, "y", 0), ast.Node) or dim == 6


@pytest.mark.parametrize(
    "decls, evaluate_parameters, checked",
    [
        ("Comp c[2]; Comp d;", False, ["d.x1", "d.x2"]),
        ("Comp c[2];", True, ["c.n1", "c.n2"]),
    ],
)
def test_size_of_package_constant_in_component_array(decls, evaluate_parameters, checked):
    """size() of a package constant never takes the enclosing component array dimension."""
    ast_tree = parser.parse(
        f"""
    package Lib
    package PM
        constant String names[:] = {{"a", "b", "c", "d", "e"}};
        constant Real y[5] = {{1, 2, 3, 4, 5}};
    end PM;
    model Comp
        replaceable package Medium = PM;
        parameter Integer n1 = size(Medium.names, 1);
        parameter Integer n2 = size(Medium.y, 1);
        Real x1[size(Medium.names, 1)];
        Real x2[size(Medium.y, 1)];
    end Comp;
    model M {decls} end M;
    end Lib;"""
    )
    flat = tree.flatten_class(ast_tree, "Lib.M", evaluate_parameters=evaluate_parameters)
    for name in checked:
        sym = flat.symbols[name]
        value = sym.value if name.split(".")[-1].startswith("n") else sym.dimensions[-1][0]
        assert not (isinstance(value, ast.Primary) and value.value not in (None, 5)), name


def test_dimension_size_axis_of_2d_arrays():
    """size() picks the requested axis of a matrix and of a 2-D array of components."""
    flat = _flatten_inline(
        """
    model P
        parameter Real y[2, 5] = ones(2, 5);
        Real a[na];
        Real b[nb];
        parameter Integer na = size(y, 1), nb = size(y, 2);
    end P;
    model M
        P p[3, 4];
        Real a[size(p.y, 1)]; Real b[size(p.y, 2)]; Real c[size(p.y, 3)]; Real d[size(p.y, 4)];
    end M;""",
        "M",
    )
    for name, size in {"a": 3, "b": 4, "c": 2, "d": 5}.items():
        assert flat.symbols[name].dimensions[0][0].value == size
    assert flat.symbols["p.a"].dimensions[-1][0].value == 2
    assert flat.symbols["p.b"].dimensions[-1][0].value == 5


def test_dimension_size_of_member_inside_components():
    """size() of a member of a component counts the same inside enclosing components."""
    flat = _flatten_inline(
        """
    model P parameter Real y[4] = ones(4); parameter Real w[:] = {1, 2}; end P;
    model S
        P p[3]; P q;
        parameter Integer n = size(p.y, 1);
        Real x[n]; Real z[size(p.y, 2)]; Real xw[size(q.w, 1)];
        Real later[n2]; Real chain[m]; Real colon[size(a, 1)];
        parameter Integer n2 = size(p.y, 2);
        parameter Integer m = k + 2;
        parameter Integer k = size(p.y, 1);
        parameter Integer a[:] = {size(p.y, 1), size(p.y, 2), 1, 1, 1};
    end S;
    model Q S s[2]; Real a[size(s.p.y, 1)]; Real b[size(s.p.y, 2)]; Real c[size(s.p.y, 3)]; end Q;
    model M S sa; S sb[2]; Q q; end M;""",
        "M",
    )
    sizes = {"x": 3, "z": 4, "xw": 2, "later": 4, "chain": 5, "colon": 5}
    for name, size in sizes.items():
        assert _dim(flat, f"sa.{name}") == _dim(flat, f"sb.{name}") == size, name
        assert _dim(flat, f"q.s.{name}") == size, name
    assert [_dim(flat, f"q.{name}") for name in "abc"] == [2, 3, 4]


def test_dimension_expression_of_member_size_parameter():
    """A dimension folds through parameters bound to size() of a record member."""
    flat = _flatten_inline(
        """
    record Cur parameter Real V[:] = {0}; parameter Real W[2, 3]; end Cur;
    model Pump
        parameter Cur per;
        parameter Integer nOri = size(per.V, 1);
        parameter Integer nW = 2 * size(per.W, 2);
        Real x[nOri]; Real y[nOri + 1]; Real z[nW];
    end Pump;
    model M Pump a(per(V = {1, 2, 3})); Pump b[2](per(V = {1, 2})); end M;""",
        "M",
    )
    assert [_dim(flat, f"a.{name}") for name in "xyz"] == [3, 4, 6]
    assert [_dim(flat, f"b.{name}") for name in "xyz"] == [2, 3, 6]


@pytest.mark.parametrize(
    "declaration, axis, expected",
    [
        ("y[:, :] = [1, 1]", 1, None),
        ("y[:, :] = [1, 2, 3]", 2, None),
        ("y[:, :] = [1, 2, 3; 4, 5, 6]", 1, 2),
        ("y[:, :] = [1, 2, 3; 4, 5, 6]", 2, 3),
        ("y[:, :] = {{1, 2, 3}}", 1, 1),
        ("y[:, :] = {{1, 2, 3}, {4, 5, 6}}", 1, 2),
        ("y[:, :] = {{1, 2, 3}, {4, 5, 6}}", 2, 3),
        ("y[:, :] = [{1, 2, 3}, {4, 5, 6}]", 1, None),
        ("y[:, :] = [{1, 2, 3}, {4, 5, 6}]", 2, None),
        ("y[:, :] = [{1, 2, 3}]", 1, None),
        ("y[:, :] = [1; 2]", 1, 2),
        ("y[:, :] = [-1, s; 3, 2 * s]", 2, 2),
        ("y[:] = {1, 2}", 0, None),
        ("y[:] = {1, 2}", 2, None),
    ],
)
def test_dimension_size_of_matrix_binding(declaration, axis, expected):
    """size() of a colon dimension folds only for an axis in range whose binding nesting matches."""
    flat = _flatten_inline(
        f"model M parameter Real s = 1; parameter Real {declaration};"
        f" Real x[size(y, {axis})]; end M;",
        "M",
    )
    dim = _dim(flat, "x", 0)
    assert isinstance(dim, ast.Node) if expected is None else dim == expected


@pytest.mark.parametrize(
    "decls, expected",
    [
        ("parameter Integer a[:] = {size(a, 1), 2};", None),
        ("parameter Integer a[:] = {size(b, 1)}; parameter Integer b[:] = {size(a, 1)};", None),
        (
            "parameter Integer a[:] = {size(b, 1), size(b, 1), 1};"
            " parameter Integer b[:] = {size(c, 1), 2}; parameter Integer c[:] = {1, 2, 3, 4};",
            3,
        ),
    ],
)
def test_dimension_size_of_cyclic_binding(decls, expected):
    """size() of a colon array whose binding refers back to it stays symbolic."""
    flat = _flatten_inline(f"model M {decls} Real x[size(a, 1)]; end M;", "M")
    dim = _dim(flat, "x", 0)
    assert isinstance(dim, ast.Node) if expected is None else dim == expected


@pytest.mark.parametrize("evaluate_parameters", [False, True])
@pytest.mark.parametrize(
    "decls",
    [
        "parameter Real a[2, 3] = {{1, 2, 3}, {4, 5, 6}}; parameter Integer s[2] = size(a);"
        " Real x[s[1]]; Real y[size(a, 2)];",
        "Real x[s[1]]; Real y[size(a, 2)]; parameter Integer s[2] = size(a);"
        " parameter Real a[2, 3] = {{1, 2, 3}, {4, 5, 6}};",
    ],
)
def test_dimension_through_one_argument_size(decls, evaluate_parameters):
    """A dimension folding through a one-argument size(a) binding translates."""
    ast_tree = parser.parse(f"model M {decls} end M;")
    flat = tree.flatten_class(ast_tree, "M", evaluate_parameters=evaluate_parameters)
    assert _dim(flat, "y", 0) == 3
    assert isinstance(x := _dim(flat, "x", 0), ast.Node) or x == 2


@pytest.mark.parametrize(
    "decls, expected",
    [
        ("parameter Integer n = size(y, 1); Real x[n]; Real y[3];", 3),
        ("parameter Real y[2, 5] = ones(2, 5); Real x[size(y[1], 1)];", 5),
        ("parameter Real y[2, 5] = ones(2, 5); parameter Integer n = size(y[1], 1); Real x[n];", 5),
        ("parameter Real y[:, :] = fill(1.0, 2, 3); Real x[size(y, 2)];", 3),
        ("parameter Real c[3] = ones(3); parameter Real y[:, :] = [c; c]; Real x[size(y, 1)];", 6),
        ("parameter Real c[3] = ones(3); parameter Real y[:, :] = [c; c]; Real x[size(y, 2)];", 1),
        ("parameter Real y[:, :] = [ones(2, 2); ones(2, 2)]; Real x[size(y, 1)];", 4),
        ("parameter Real y[:, :] = [ones(2, 2); ones(2, 2)]; Real x[size(y, 2)];", 2),
        ("parameter Real c[:] = {2, 3}; parameter Real y[:, :] = [1; c]; Real x[size(y, 1)];", 3),
        (
            "parameter Real c[:] = {2, 3}; parameter Real y[:, :] = [4, c; 1, 2, 3];"
            " Real x[size(y, 2)];",
            3,
        ),
    ],
)
def test_dimension_size_of_subscript_or_call_binding(decls, expected):
    """size() of a subscripted array or of a colon array bound to a call is right or symbolic."""
    flat = _flatten_inline(f"model M {decls} end M;", "M")
    assert isinstance(dim := _dim(flat, "x", 0), ast.Node) or dim == expected


@pytest.mark.parametrize(
    "component, sizes",
    [
        ("Early a(per(final cur = per.cur));", {"d": None, "e": None, "f": 2, "h": None}),
        ("Early a(per(final cur = per.cur));", {"i": None, "j": None, "k": None, "l": 2}),
        ("Early a(per = per);", {"d": None, "e": None, "f": 2, "h": None}),
        ("Early a(per = per);", {"i": None, "j": None, "k": None, "l": 2}),
        ("Early a(per(cur(n = 5)));", {"i": 5, "j": 6, "k": 5, "l": 2}),
        (
            "Early a(per(cur(u = {0, 1}, n = 5, v = {0, 1, 2, 3})));",
            {"d": 2, "e": 5, "f": 2, "h": 4},
        ),
        ("Late a(cur = per.cur);", {"d": None, "e": None, "g": None}),
        ("Late a(cur(u = {0, 1}, n = 5));", {"e": 5, "g": 6}),
        ("Within a = w;", {"d": None}),
        ("Within a(u = {0, 1});", {"d": 2}),
        ("OpUse a(op = op);", {"d": None}),
        ("OpUse a(op(u = {0, 1}));", {"d": 2}),
    ],
)
def test_dimension_using_member_of_bound_record(component, sizes):
    """A dimension using a default that a record binding replaces stays symbolic (None)."""
    flat = _flatten_inline(
        f"""
    package P
        type Flow = Real(unit = "m3/s");
        record Curve
            parameter Real u[:] = {{0}}; parameter Integer n = 1;
            parameter Real y[n]; parameter Real z[2];
            parameter Flow v[:] = {{0}}; parameter Integer next = n + 1; parameter Flow w[2];
        end Curve;
        record Generic parameter Curve cur; end Generic;
        record Within Real d[size(u, 1)]; parameter Real u[:] = {{0}}; end Within;
        operator record Op parameter Real u[:] = {{0}}; end Op;
        model Early
            parameter Generic per;
            Real d[size(per.cur.u, 1)]; Real e[size(per.cur.y, 1)]; Real f[size(per.cur.z, 1)];
            Real h[size(per.cur.v, 1)];
            parameter Integer m = per.cur.n; Real i[m]; Real j[per.cur.next]; Real k[per.cur.n];
            Real l[size(per.cur.w, 1)];
        end Early;
        model Late
            Real d[size(cur.u, 1)]; Real e[cur.n]; Real g[cur.n + 1]; parameter Curve cur;
        end Late;
        model OpUse parameter Op op; Real d[size(op.u, 1)]; end OpUse;
        model M
            parameter Generic per(cur(u = {{0, 0.5, 1}}, n = 3, v = {{1, 2, 3}}));
            parameter Within w(u = {{1, 2, 3}}); parameter Op op(u = {{1, 2, 3}});
            {component}
        end M;
    end P;""",
        "P.M",
    )
    for name, size in sizes.items():
        dim = _dim(flat, f"a.{name}")
        assert isinstance(dim, ast.Node) if size is None else dim == size, name


def test_generate_value_equations_variable():
    """Value modification on a plain variable becomes an equation (MLS 5.6.2 step 1.4)."""
    flat = _flatten_inline(
        """
    model M
        Real x = 3.0;
    end M;""",
        "M",
    )
    # Symbol value cleared to sentinel
    assert isinstance(flat.symbols["x"].value, ast.Primary)
    assert flat.symbols["x"].value.value is None
    # Equation x = 3.0 emitted
    eq_map = {
        eq.left.name: eq.right
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "x" in eq_map, "Expected value equation for x"
    assert isinstance(eq_map["x"], ast.Primary) and eq_map["x"].value == 3.0


def test_dimension_expression_adds_no_package_constant():
    """An expression dimension with a package constant operand adds no flat symbol for it."""
    flat = _flatten_inline(
        """
    partial package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
    package Two extends PM(nS = 2); end Two;
    model Vol
        replaceable package Medium = PM;
        parameter Integer n = 3; Real P[n];
        Real t[size(P, 1) + Medium.nS]; Real u[Medium.nX];
    end Vol;
    model M Vol v(redeclare package Medium = Two); end M;""",
        "M",
    )
    assert sorted(flat.symbols) == ["v.Medium.nX", "v.P", "v.n", "v.t", "v.u"]


def test_generate_value_equations_parameter_retained():
    """Parameter value stays on the symbol — no equation emitted (MLS 5.6.2 step 1.4)."""
    flat = _flatten_inline(
        """
    model M
        parameter Real p = 1.0;
    end M;""",
        "M",
    )
    assert flat.symbols["p"].value == 1.0
    eq_names = {
        eq.left.name
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "p" not in eq_names, "Parameter should not get a value equation"


def test_generate_value_equations_constant_retained():
    """Constant value stays on the symbol — no equation emitted."""
    flat = _flatten_inline(
        """
    model M
        constant Real c = 2.0;
    end M;""",
        "M",
    )
    assert flat.symbols["c"].value == 2.0
    eq_names = {
        eq.left.name
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "c" not in eq_names, "Constant should not get a value equation"


def test_generate_value_equations_nested_component():
    """Value equation for a nested component uses the flat symbol name as LHS."""
    flat = _flatten_inline(
        """
    model Inner
        Real y = 2.0;
    end Inner;
    model Outer
        Inner sub;
    end Outer;""",
        "Outer",
    )
    eq_map = {
        eq.left.name: eq.right
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "sub.y" in eq_map, "Expected value equation for sub.y"
    assert isinstance(eq_map["sub.y"], ast.Primary) and eq_map["sub.y"].value == 2.0


def test_generate_value_equations_ref_rhs_flattened():
    """Value equation RHS ComponentRef is resolved to flat name."""
    flat = _flatten_inline(
        """
    model Inner
        Real a = 1.0;
        Real b = a;
    end Inner;
    model Outer
        Inner sub;
    end Outer;""",
        "Outer",
    )
    eq_map = {
        eq.left.name: eq.right
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "sub.b" in eq_map, "Expected value equation for sub.b"
    rhs = eq_map["sub.b"]
    # RHS must be a ComponentRef with the flat name (sub.a), not the source-scope name (a)
    assert isinstance(rhs, ast.ComponentRef), f"Expected ComponentRef, got {rhs!r}"
    assert rhs.name == "sub.a", f"Expected flat ref 'sub.a', got {rhs.name!r}"


def test_generate_value_equations_not_skipped_when_explicit_equation_exists():
    """An inherited modification value equation coexists with an explicit equation for it.

    `extends SubTree(t = 2)` overrides SubTree's declaration equation (MLS "Declaration
    Equations"), giving `t = 2`. Modelica equations are simultaneous (MLS 8.1/4.4): an
    equation-section equation does not override a declaration/modification equation, it
    is just another equation of the flat system. So both `t = 2` and Tree's own explicit
    equation must be emitted, even though the resulting system is over-determined.
    """
    flat = _flatten_inline(
        """
    model SubTree
        Integer t = 1;
    end SubTree;
    model Tree
        extends SubTree(t = 2);
    equation
        t = 3;
    end Tree;""",
        "Tree",
    )
    t_eqs = [
        eq
        for eq in flat.equations
        if isinstance(eq, ast.Equation)
        and (
            (isinstance(eq.left, ast.ComponentRef) and eq.left.name == "t")
            or (isinstance(eq.right, ast.ComponentRef) and eq.right.name == "t")
        )
    ]
    assert len(t_eqs) == 2, f"Expected both equations for t, got {t_eqs!r}"


def test_builtin_redeclare_replaceable_propagated():
    """replaceable on a builtin-type symbol survives the redeclare → flatten path."""
    flat = _flatten_inline(
        """
    model Base
        replaceable Real x = 0.0, y = 1.0;
    end Base;
    model Derived
        extends Base(replaceable Integer x = 3, redeclare Integer y = 4);
    end Derived;""",
        "Derived",
    )
    assert flat.symbols["x"].type.name == "Integer"
    assert flat.symbols["x"].replaceable is True
    assert flat.symbols["y"].type.name == "Integer"
    assert flat.symbols["y"].replaceable is False


def test_builtin_redeclare_replaceable_nested_component():
    """replaceable propagates for a builtin-type component inside a nested instance."""
    flat = _flatten_inline(
        """
    model Base
        replaceable Real x = 0.0;
    end Base;
    model Derived
        extends Base(replaceable Integer x = 3);
    end Derived;
    model Outer
        Derived d;
    end Outer;""",
        "Outer",
    )
    assert flat.symbols["d.x"].type.name == "Integer"
    assert flat.symbols["d.x"].replaceable is True


def test_builtin_alias_final_inner_outer_propagated():
    """prefixes declared on a type-alias component reach the flattened builtin symbol."""
    flat = _flatten_inline(
        """
    model M
        type MyReal = Real;
        MyReal a;
        final MyReal x;
        inner MyReal y;
        outer MyReal z;
    end M;""",
        "M",
    )
    assert flat.symbols["a"].type.name == "Real"
    assert flat.symbols["a"].final is False
    assert flat.symbols["a"].inner is False
    assert flat.symbols["a"].outer is False
    assert flat.symbols["x"].final is True
    assert flat.symbols["y"].inner is True
    assert flat.symbols["z"].outer is True


def test_parameter_record_elements_inherit_variability():
    """Elements of a parameter record become parameters; the most restrictive
    variability wins, so a constant element stays constant (MLS 4.4.4.1)."""
    flat = _flatten_inline(
        """
    record R
        Real x = 1;
        constant Real c = 2;
        discrete Real d;
    end R;
    model M
        parameter R r;
    end M;""",
        "M",
    )
    assert flat.symbols["r.x"].prefixes == ["parameter"]
    assert flat.symbols["r.x"].value == 1
    assert flat.symbols["r.c"].prefixes == ["constant"]
    assert flat.symbols["r.d"].prefixes == ["parameter"]
    # The binding stays a parameter binding, not an ordinary equation
    assert flat.equations == []


def test_constant_in_modification_scope():
    """Constant used as modification value in its declaring class resolves across extends.

    PartialFriction declares 'constant Integer Backward = -1' and uses it in
    'mode(final min = Backward)'.  BearingFriction extends PartialFriction.
    Flattening GearType1 (which has a BearingFriction component) must resolve
    Backward from the PartialFriction extends scope.
    """
    flat = parse_and_flatten_model("ConstantInModificationScope.mo", "GearType1")
    assert "bearingFriction.Backward" in flat.symbols
    assert flat.symbols["bearingFriction.Backward"].value == -1
    # mode.min must resolve to the Backward symbol (not stay as a raw ComponentRef)
    assert flat.symbols["bearingFriction.mode"].min is not None


def test_composite_lookup_via_extends():
    """Composite reference (component.attr) resolves attr through extends-of-extends.

    clutch.tau: 'tau' is not directly in Clutch — it lives in PartialCompliant,
    which is extended by PartialCompliantWithRelativeStates, which Clutch extends.
    The lookup must traverse the full extends chain to find tau.
    """
    flat = parse_and_flatten_model("CompositeLookupViaExtends.mo", "CompositeLookupViaExtends")
    assert "clutch.tau" in flat.symbols
    assert "tau_copy" in flat.symbols


def test_inherited_connector_stub_via_extends():
    """Connectors inherited via extends get connector stubs so connect() resolves (MLS 9.1.3)."""
    ast_tree = parse_model_files("InheritedConnectorConnect.mo")
    flat = tree.flatten(ast_tree, ast.ComponentRef.from_string("P.System"))
    symbols = flat.classes["P.System"].symbols
    assert "m.flange_a.s" in symbols
    assert "m.flange_b.s" in symbols


def test_expandable_connector_stub():
    """Expandable connectors get connector stubs so whole-bus connect() resolves (MLS 9.1.3).

    Without a stub for the expandable-connector-typed symbol, expand_connectors
    raised KeyError looking up the bus name in node.symbols.
    """
    ast_tree = parse_model_files("ExpandableConnectorBus.mo")
    flat = tree.flatten(ast_tree, ast.ComponentRef.from_string("P.System"))
    ref_names = set()
    _collect_component_ref_names(flat.classes["P.System"].equations, ref_names)
    assert "s.bus.speed" in ref_names
    assert "bus.speed" in ref_names


def test_multiple_extends_array_dim():
    """Array dimension from a second unnamed extends resolves in the correct scope.

    When a class has multiple extends clauses, each is an unnamed instance (name='').
    The dimension parameter of the second extends must not be confused with the
    first extends instance due to the shared empty key in parent_instance.classes.
    """
    flat = parse_and_flatten_model("MultipleExtendsArrayDim.mo", "P.Both")

    assert "arr" in flat.symbols
    (dim,) = flat.symbols["arr"].dimensions[0]
    assert isinstance(dim, ast.Primary) and dim.value == 2


def test_redeclare_inherits_modification():
    """Redeclared replaceable whose subtype extends the original must accept
    the original modifier (e.g. 'final m=m').

    Bug: when _instantiate_class's early-return path synced instantiation_state
    onto a stub InstanceClass (no symbols, no extends), that stub was later used
    as 'from_class' for a new instantiation with modifications.  Because the stub
    had empty symbols, _check_modification_targets raised 'Trying to modify symbol
    m' even though m is a valid direct symbol of PartialPort.
    """
    flat = parse_and_flatten_model("RedeclareInheritsModification.mo", "P.Example")

    assert "mac.port.m" in flat.symbols
    assert "mac.port.v" in flat.symbols
    assert "mac.port.flag" in flat.symbols


@pytest.mark.parametrize(
    "component, k, j",
    [
        ("Wrap w(redeclare model Pipe = Fast);", 3, 50),
        ("Wrap2 w;", 3, 10),
        ("Wrap2 w(redeclare model Pipe = Slow);", 3, 20),
        ("Wrap w(redeclare model Pipe = Fast(k = 20));", 20, 50),
        ("Wrap w(redeclare model Pipe = Fast, Pipe(j = 6));", 3, 6),
        ("WrapU2 w(redeclare model Pipe = Fast);", 2, 50),
        ("WrapL w(redeclare model Pipe = Fast);", 10, 50),
        ("WrapI w(redeclare model Pipe = Fast(k = 6));", 2, 50),
    ],
    ids=[
        "redeclared",
        "default",
        "two_levels",
        "outer_modifier",
        "element_modifier",
        "own_first",
        "long_class",
        "inner_modifier",
    ],
)
def test_nested_redeclare_keeps_declaration_modifiers(component, k, j):
    """A class passed down as `redeclare model Pipe = Pipe` keeps its declaration's modifiers."""
    flat = _flatten_inline(
        f"""
    package R
        model Base parameter Real k = 1; parameter Real j = 10; end Base;
        model Fast extends Base(k = 10, j = 50); end Fast;
        model Slow extends Base(k = 0.5, j = 20); end Slow;
        model Use replaceable model Pipe = Base; Pipe p; end Use;
        model Use2 replaceable model Pipe = Base(k = 2); Pipe p; end Use2;
        model Wrap
            replaceable model Pipe = Base(k = 3);
            Use u(redeclare model Pipe = Pipe);
        end Wrap;
        model WrapU2
            replaceable model Pipe = Base(k = 3);
            Use2 u(redeclare model Pipe = Pipe);
        end WrapU2;
        model WrapL
            replaceable model Pipe
                extends Base(k = 3);
            end Pipe;
            Use u(redeclare model Pipe = Pipe);
        end WrapL;
        model WrapI
            replaceable model Pipe = Base;
            Use u(redeclare model Pipe = Pipe(k = 2));
        end WrapI;
        model Wrap2
            replaceable model Pipe = Base;
            Wrap w(redeclare model Pipe = Pipe);
        end Wrap2;
        model M {component} end M;
    end R;""",
        "R.M",
    )
    prefix = "w.w.u.p." if component.startswith("Wrap2") else "w.u.p."
    assert flat.symbols[prefix + "k"].value == k
    assert flat.symbols[prefix + "j"].value == j


def test_nested_redeclare_modifier_order():
    """Outer modifiers override inner ones in a class passed down by redeclare (MLS 7.3.2)."""
    flat = _flatten_inline(
        """
    package O
        model Base
            parameter Integer j = 10;
            parameter Integer i = 100;
            Real v[i];
        end Base;
        model Fast extends Base; end Fast;
        model Use replaceable model Pipe = Base; Pipe p; end Use;
        model Wrap
            replaceable model Pipe = Base(j = 30, i = 300);
            Use u(redeclare model Pipe = Pipe);
        end Wrap;
        model WrapE extends Wrap(Pipe(j = 31, i = 301)); end WrapE;
        model Wrap2
            replaceable model Pipe = Base;
            Wrap w(redeclare model Pipe = Pipe(i = 5));
        end Wrap2;
        model Order
            WrapE a(redeclare model Pipe = Fast(i = 302));
            Wrap2 b(redeclare model Pipe = Fast(i = 8));
        end Order;
    end O;""",
        "O.Order",
    )
    for prefix, j, i in (("a.u.p.", 31, 302), ("b.w.u.p.", 30, 5)):
        assert flat.symbols[prefix + "j"].value == j
        assert flat.symbols[prefix + "i"].value == i
        (dim,) = flat.symbols[prefix + "v"].dimensions[-1]
        assert isinstance(dim, ast.Primary) and dim.value == i


@pytest.mark.parametrize("ht, h", [("HT2", 2), ("HT3", 3)])
def test_nested_redeclare_keeps_declaration_redeclares(ht, h):
    """A class passed down as `redeclare model Pipe = Pipe` keeps its declaration's redeclares."""
    flat = _flatten_inline(
        f"""
    package T
        model HT1 parameter Real h = 1; end HT1;
        model HT2 parameter Real h = 2; end HT2;
        model HT3 parameter Real h = 3; end HT3;
        model BasePipe replaceable model HT = HT1; HT ht; end BasePipe;
        model Comp replaceable model Pipe = BasePipe; Pipe p; end Comp;
        model Wrap
            replaceable model Pipe = BasePipe;
            Pipe p0;
            Comp c(redeclare model Pipe = Pipe);
        end Wrap;
        model M
            Wrap w(redeclare model Pipe = BasePipe, Pipe(redeclare model HT = {ht}));
        end M;
    end T;""",
        "T.M",
    )
    assert [flat.symbols[n].value for n in ("w.p0.ht.h", "w.c.p.ht.h")] == [h, h]


def test_package_redeclared_to_itself_in_extends():
    """`extends W(redeclare package Medium = Medium)` terminates and keeps the outer redeclare."""
    flat = _flatten_inline(
        """
    package P
        package PM constant Integer nS = 1; end PM;
        package Two constant Integer nS = 2; end Two;
        package Three constant Integer nS = 3; end Three;
        model Comp replaceable package Medium = PM; Real x[Medium.nS]; end Comp;
        model W
            replaceable package Medium = Two;
            Comp c(redeclare package Medium = Medium);
        end W;
        model F extends W(redeclare package Medium = Medium); end F;
        model M F a; F b(redeclare package Medium = Three); end M;
    end P;""",
        "P.M",
    )
    assert [flat.symbols[n].dimensions[-1][0].value for n in ("a.c.x", "b.c.x")] == [2, 3]


def test_nested_redeclare_function_call_independent_of_earlier_flatten():
    """A redeclared package's function call in a binding does not depend on earlier flattens."""
    ast_tree = parser.parse(
        """
    package F
        partial package PM
            replaceable partial function cp input Real x; output Real y; end cp;
        end PM;
        package Air extends PM;
            redeclare function extends cp algorithm y := 1; end cp;
        end Air;
        package Wat extends PM;
            redeclare function extends cp algorithm y := 2; end cp;
        end Wat;
        model Vol
            replaceable package Medium = PM;
            parameter Real c = Medium.cp(1.0);
        end Vol;
        model Pipe
            replaceable package Medium = PM;
            Vol v(redeclare package Medium = Medium);
            parameter Real c = Medium.cp(1.0);
        end Pipe;
        model TopW Pipe p(redeclare package Medium = Wat); end TopW;
        model TopA
            Pipe p(redeclare package Medium = Air);
            Pipe q(redeclare package Medium = Wat);
        end TopA;
    end F;"""
    )
    tree.flatten_instance(tree.instantiate(ast_tree, "F.TopW"))
    flat = tree.flatten_instance(tree.instantiate(ast_tree, "F.TopA"))
    names = ("p.v.c", "p.c", "q.v.c", "q.c")
    operators = [flat.symbols[n].value.operator for n in names]
    assert operators == ["F.Air.cp", "F.Air.cp", "F.Wat.cp", "F.Wat.cp"]


@pytest.mark.parametrize("outer", ["package", "model"])
def test_nested_class_constant_never_takes_default(outer):
    """A constant of a class nested in a modified class never folds to its default."""
    flat = _flatten_inline(
        f"""
    package L
        partial {outer} PM
            constant Integer nS = 1;
            package Inner constant Integer a = nS + 1; end Inner;
            record Rec constant Integer a = nS + 1; end Rec;
            model Sub constant Integer a = nS + 1; end Sub;
            constant Integer m = Inner.a;
            constant Integer r = Rec.a;
        end PM;
        {outer} Two extends PM(nS = 2); end Two;
        {outer} Three extends PM(nS = 3); end Three;
        model Comp
            replaceable {outer} Medium = PM;
            Real A[Medium.Inner.a];
            Real E[Medium.Rec.a];
            Real F[Medium.Sub.a];
            parameter Integer p = Medium.Inner.a;
            Real C[p];
            parameter Integer k = Medium.m;
            Real D[k];
            parameter Integer q = Medium.r;
            Real G[q];
            Real B[Medium.nS];
        end Comp;
        model M
            Comp c2(redeclare {outer} Medium = Two);
            Comp c3(redeclare {outer} Medium = Three);
        end M;
    end L;""",
        "L.M",
    )
    for c, n in (("c2", 2), ("c3", 3)):
        values = [_dim(flat, f"{c}.{x}") for x in "ACDEFG"]
        values += [getattr(v, "value", v) for v in (flat.symbols[f"{c}.{x}"].value for x in "pkq")]
        assert all(v == n + 1 or not isinstance(v, int) for v in values), (c, values)
        assert _dim(flat, f"{c}.B") == n


@pytest.mark.parametrize("kind", ["package", "record", "model"])
def test_local_class_constant_never_takes_default(kind):
    """A constant of a class local to a modified component never folds to its default."""
    flat = _flatten_inline(
        f"""
    model M
        model C
            constant Integer n = 1;
            {kind} Loc constant Integer a = n + 1; constant Integer b = 7; end Loc;
            Real x[Loc.a];
            Real y[Loc.b];
        end C;
        C c(n = 2);
    end M;""",
        "M",
    )
    dim = _dim(flat, "c.x")
    assert dim == 3 or not isinstance(dim, int)
    assert _dim(flat, "c.y") == 7


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("kind", ["package", "record"])
def test_local_class_inherited_constant_never_takes_default(kind, wrapped):
    """A constant that a local class inherits from a local class never folds to its default."""
    base = f"{kind} BaseLoc constant Integer a = n + 1; end BaseLoc;"
    if wrapped:
        base = f"package Q {base} end Q;"
    flat = _flatten_inline(
        f"""
    package S
        model Base
            constant Integer n = 1;
            {base}
            {kind} Loc extends {"Q." if wrapped else ""}BaseLoc; end Loc;
            Real x[Loc.a];
            parameter Integer k = Loc.a;
        end Base;
        model Sub extends Base(n = 5); end Sub;
        model H replaceable Base b; end H;
        partial package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        package Two extends PM(nS = 2); end Two;
        model V replaceable package Medium = PM; Real x[Medium.nX]; end V;
        model P parameter Integer n = 1; package Medium = PM(nS = n); Real x[Medium.nX]; end P;
        model M
            Base b(n = 3);
            Base c(n = 4);
            Sub s;
            H h(redeclare Base b(n = 6));
            V v(redeclare package Medium = Two);
            P p(n = 3);
        end M;
    end S;""",
        "S.M",
    )
    for name, n in {"b": 3, "c": 4, "s": 5, "h.b": 6}.items():
        for value in (_dim(flat, f"{name}.x"), flat.symbols[f"{name}.k"].value):
            value = getattr(value, "value", value)
            assert value == n + 1 or not isinstance(value, int), (name, value)
    assert _dim(flat, "v.x") == 2
    assert _dim(flat, "p.x") == 3


@pytest.mark.parametrize("kind", ["package", "record"])
@pytest.mark.parametrize(
    "decls, own, ref, modifier",
    [
        ("", "constant Integer n = 1;", "n", "BL(n = {n})"),
        ("package Cfg constant Integer n = 1; end Cfg;", "", "Cfg.n", "Cfg(n = {n})"),
        ("replaceable package Med = PM;", "", "Med.nS", "redeclare package Med = P{n}"),
    ],
    ids=["own", "local_package", "redeclared_package"],
)
def test_local_class_inherited_constant_through_class(decls, own, ref, modifier, kind):
    """An inherited local class constant naming a modified class never folds to its default."""
    flat = _flatten_inline(
        f"""
    package S
        partial package PM constant Integer nS = 1; end PM;
        package P3 extends PM(nS = 3); end P3;
        package P4 extends PM(nS = 4); end P4;
        model Base
            {decls}
            {kind} BL {own} constant Integer a = {ref} + 1; end BL;
            {kind} Loc extends BL; end Loc;
            Real x[Loc.a];
            parameter Integer k = Loc.a;
        end Base;
        model M Base b({modifier.format(n=3)}); Base c({modifier.format(n=4)}); end M;
    end S;""",
        "S.M",
    )
    for name, n in {"b": 3, "c": 4}.items():
        for value in (_dim(flat, f"{name}.x"), flat.symbols[f"{name}.k"].value):
            value = getattr(value, "value", value)
            assert value == n + 1 or not isinstance(value, int), (name, value)


@pytest.mark.parametrize("evaluate_parameters", [False, True])
@pytest.mark.parametrize("kind", ["model", "block"])
@pytest.mark.parametrize("variability", ["constant", "parameter"])
@pytest.mark.parametrize("value, offset", [("n", 0), ("n + 1", 1)])
@pytest.mark.parametrize(
    "decls, folds",
    [
        ("{n} package L = PM(nS = {value});", True),
        ("{n} package L extends PM(nS = {value}); end L;", False),
        ("package L = PM(nS = {value}); {n}", False),
        ("package L = PM(nS = {value}); extends B;", False),
    ],
    ids=["short", "extends", "later", "inherited"],
)
def test_local_package_modifier_never_takes_default(
    decls, folds, value, offset, variability, kind, evaluate_parameters
):
    """A local package modifier naming a modified symbol never takes that symbol's default."""
    n = f"{variability} Integer n = 1;"
    ast_tree = parser.parse(
        f"""
    package S
        partial package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        partial {kind} B {n} end B;
        {kind} W
            {decls.format(n=n, value=value)}
            Real x[L.nX]; parameter Integer k = L.nX; Real z = L.nX;
        end W;
        model E extends W(n = 7); end E;
        model M W a(n = 3); W b(n = 5); E e; end M;
    end S;"""
    )
    instance = tree.instantiate(ast_tree, "S.M")
    flat = tree.flatten_instance(instance, evaluate_parameters=evaluate_parameters)
    z_values = {eq.left.name: eq.right for eq in flat.equations}
    for name, modified in {"a": 3, "b": 5, "e": 7}.items():
        values = [_dim(flat, f"{name}.x"), flat.symbols[f"{name}.k"].value, z_values[f"{name}.z"]]
        for found in (getattr(v, "value", v) for v in values):
            assert found == modified + offset or not (folds or isinstance(found, int)), name


@pytest.mark.parametrize(
    "local",
    ["package L = PM(nS = {0});", "package L extends PM(nS = {0}); end L;"],
    ids=["short", "extends"],
)
@pytest.mark.parametrize(
    "kind, decls, ref, modifier",
    [
        ("class", "constant Integer n = 1;", "n", "n = {n}"),
        ("model", "extends B;", "n", "n = {n}"),
        ("model", "Rc r;", "r.n", "r(n = {n})"),
        ("model", "package C constant Integer n = 1; end C;", "C.n", "C(n = {n})"),
        ("model", "replaceable package Med = PM;", "Med.nS", "redeclare package Med = P{n}"),
    ],
    ids=["class", "partial_class", "record_member", "local_package", "redeclared_package"],
)
def test_local_package_modifier_through_instance_element(kind, decls, ref, modifier, local):
    """A local package modifier naming part of the instance never takes a declared default."""
    flat = _flatten_inline(
        f"""
    package S
        partial package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        package P3 extends PM(nS = 3); end P3;
        package P4 extends PM(nS = 4); end P4;
        partial class B constant Integer n = 1; end B;
        record Rc constant Integer n = 1; end Rc;
        {kind} W
            {decls} {local.format(ref)}
            Real x[L.nX]; parameter Integer k = L.nX; Real z = L.nX;
        end W;
        model M W a({modifier.format(n=3)}); W b({modifier.format(n=4)}); end M;
    end S;""",
        "S.M",
    )
    z_values = {eq.left.name: eq.right for eq in flat.equations}
    for name, modified in {"a": 3, "b": 4}.items():
        values = [_dim(flat, f"{name}.x"), flat.symbols[f"{name}.k"].value, z_values[f"{name}.z"]]
        for found in (getattr(v, "value", v) for v in values):
            assert found == modified or not isinstance(found, int), name


def test_constant_of_other_class_in_binding():
    """Bindings to a constant of an unrelated model or package keep its value."""
    flat = _flatten_inline(
        """
    package S
        model O constant Integer c = 4; end O;
        package Q constant Integer c = 6; end Q;
        package PM constant Integer nS = 1; constant Integer nX = nS; end PM;
        model T
            Real y[p]; parameter Integer p = O.c; Real x[p];
            package L = PM(nS = Q.c); Real z[L.nX];
            Real u[a]; constant Integer a = O.c;
            package L2 = PM(nS = S.O.c); Real v[L2.nX];
            package L3 extends PM(nS = .S.O.c); end L3; Real w[L3.nX];
        end T;
    end S;""",
        "S.T",
    )
    assert flat.symbols["p"].value == 4
    assert [_dim(flat, name) for name in "yxzuvw"] == [4, 4, 6, 4, 4, 4]


def test_parameter_bound_to_enclosing_model_constant():
    """A parameter of a nested model takes the value of a constant of the enclosing model."""
    flat = _flatten_inline(
        """
    package S
        model Enc
            constant Integer c = 4;
            model Inner
                parameter Integer p = c; parameter Real g = 2 * c; Real x[p];
            end Inner;
        end Enc;
        model Use Enc.Inner i; Enc.Inner j(p = 2); end Use;
    end S;""",
        "S.Use",
    )
    assert [flat.symbols[name].value for name in ("i.p", "i.g", "j.p", "j.g")] == [4, 8, 2, 8]
    assert [_dim(flat, name) for name in ("i.x", "j.x")] == [4, 2]


def test_nested_class_literal_constant():
    """A literal constant of a class nested in a redeclared package keeps its modified value."""
    flat = _flatten_inline(
        """
    package N
        package Inner constant Integer nS = 1; end Inner;
        package Inner2 extends Inner(nS = 2); end Inner2;
        package Inner3 constant Integer nS = 3; end Inner3;
        package PM
            constant Integer q = 1;
            replaceable package Sub = Inner;
            record Rec constant Integer n = 6; constant Integer p = q; end Rec;
        end PM;
        package P2 extends PM(redeclare package Sub = Inner2); end P2;
        package P3 extends PM(redeclare package Sub = Inner3); end P3;
        package P5 extends PM(Sub(nS = 5), q = 5); end P5;
        package P6 constant Integer j = 5; extends PM(Sub(nS = j)); end P6;
        model B0 replaceable package Medium = PM; end B0;
        model B1 extends B0;
            Real x[Medium.Sub.nS]; Real y[Medium.Rec.n]; parameter Integer k = Medium.Sub.nS;
            Real z[Medium.Rec.p];
        end B1;
        model B2 extends B1; end B2;
        model M
            B1 a;
            B1 b(redeclare package Medium = P2);
            B1 c(redeclare package Medium = P3);
            B1 d(redeclare package Medium = P5);
            B2 e(redeclare package Medium = P2);
            B2 f(redeclare package Medium = P3);
            B2 g(redeclare package Medium = P5);
            B1 h(redeclare package Medium = P6);
            B2 i(redeclare package Medium = P6);
        end M;
    end N;""",
        "N.M",
    )
    expected = {"a": 1, "b": 2, "c": 3, "d": 5, "e": 2, "f": 3, "g": 5}
    assert {c: _dim(flat, f"{c}.x") for c in expected} == expected
    for name in ("k", "Medium.Sub.nS"):
        values = {c: flat.symbols[f"{c}.{name}"].value for c in expected}
        assert {c: getattr(v, "value", v) for c, v in values.items()} == expected
    assert [_dim(flat, f"{c}.y") for c in expected] == [6] * 7
    # A binding that is not a literal stays symbolic instead of taking the default 1
    assert [str(_dim(flat, f"{c}.z")) for c in "dg"] == ["Medium.Rec.p"] * 2
    assert [str(_dim(flat, f"{c}.x")) for c in "hi"] == ["Medium.Sub.nS"] * 2


def test_redeclared_package_scope_instantiated_once(monkeypatch):
    """Each redeclared package is instantiated once for the names looked up in it."""
    instantiate_class = tree._flattening._instantiate_class
    scopes = []

    def count(scope, *args, **kwargs):
        scopes.append(scope)
        return instantiate_class(scope, *args, **kwargs)

    monkeypatch.setattr(tree._flattening, "_instantiate_class", count)
    flat = _flatten_inline(
        """
    package P
        package Base
            constant Integer n = 2;
            constant Real a = 1;
            constant Real b = a + 1;
            constant Real c = b + a;
        end Base;
        package Air extends Base(a = 3); end Air;
        package Wat extends Base(n = 3, a = 5); end Wat;
        model Vol
            replaceable package Medium = Base;
            parameter Real p1 = Medium.b;
            parameter Real p2 = Medium.c;
            Real x[Medium.n];
        end Vol;
        model Pipe
            replaceable package Medium = Base;
            Vol v1(redeclare package Medium = Medium);
            Vol v2(redeclare package Medium = Medium);
        end Pipe;
        model M Pipe p(redeclare package Medium = Air); Vol w(redeclare package Medium = Wat); end M;
    end P;""",
        "P.M",
    )
    values = [(flat.symbols[f"{c}.p1"].value, flat.symbols[f"{c}.p2"].value) for c in ("p.v1", "w")]
    assert values == [(4, 7), (6, 11)]
    assert [_dim(flat, f"{c}.x") for c in ("p.v1", "p.v2", "w")] == [2, 2, 3]
    assert max(sum(s is scope for s in scopes) for scope in scopes) == 1


def test_clock_builtin_type():
    """Clock is a predefined opaque type (MLS 16.2) and must be resolvable as a base type.

    connector ClockInput = input Clock triggers 'extends Clock' during instantiation.
    Before the fix, this raised ModelicaSemanticError('Extends name Clock not found').
    """
    ast_tree = ast.Tree()
    assert "Clock" in ast_tree.classes
    assert ast_tree.classes["Clock"].type == "type"

    assert parse_and_flatten_model("ClockBuiltin.mo", "ClockBuiltin.UsesClock") is not None


def test_inherited_equation_refs_resolved():
    """Equations referencing inherited (via extends) symbols flatten before resolution (MLS 5.6.2)."""
    flat = parse_and_flatten_model("InheritedEquationConnector.mo", "P.B")
    ref_names = set()
    _collect_component_ref_names(flat.equations, ref_names)
    assert "flange_a.phi" in ref_names
    _assert_no_child_refs(flat.equations)


def test_encapsulated_import_enclosing_package():
    """Encapsulated function that imports its enclosing package to type its inputs resolves.

    Before the fix, _get_common_parent returned (pkg, "") when the import target was an
    ancestor of the scope; _find_composite_name("", pkg) returned None, so the import
    silently failed and the input type raised NameLookupError.
    """
    flat = parse_and_flatten_model("EncapsulatedImportEnclosingPackage.mo", "UseOrientation")
    assert "R.T[1,1]" in flat.symbols or any(k.startswith("R") for k in flat.symbols)


def test_class_extends_redeclare_record():
    """Flatten a redeclared `class extends` record without infinite recursion (MLS 7.3.2)."""
    flat = parse_and_flatten_model("ClassExtendsRedeclare.mo", "P.M")
    assert "s.d" in flat.symbols
    assert "s.T" in flat.symbols


def test_inherited_type_in_enclosing_scope():
    """Resolve a record field type inherited via extends into an enclosing package (MLS 5.3)."""
    flat = parse_and_flatten_model("InheritedTypeEnclosingScope.mo", "P.M")
    assert "s.d" in flat.symbols


def test_user_defined_enum_flatten():
    """User-defined enumeration types parse and flatten like builtin StateSelect.

    ``type E = enumeration(one, two, three)`` should produce an enum type whose
    typed variables (``E e``) are treated as simple types in flattening — i.e. the
    literal symbols are *not* flattened into the model as child variables.
    """
    src = """
    model M
      type E = enumeration(one, two, three);
      E e(start = E.one);
    end M;
    """
    ast_tree = parser.parse(src)
    # Enum class parses correctly
    enum_cls = ast_tree.classes["M"].classes["E"]
    assert enum_cls.enumeration is True
    assert list(enum_cls.symbols.keys()) == ["one", "two", "three"]
    assert isinstance(enum_cls.symbols["two"], ast.EnumerationLiteral)
    assert enum_cls.symbols["two"].ordinal == 2

    # Flattening succeeds and treats 'e' as a simple type (no spurious child symbols)
    flat = tree.flatten_class(ast_tree, "M")
    assert "e" in flat.symbols
    # Enum literals must not leak into the flat model as child symbols
    assert not any(name.startswith("e.") for name in flat.symbols)


@pytest.mark.parametrize("alias", ["F", "G"])
def test_enumeration_alias_component(alias):
    """A component whose type is an alias of an enumeration is one symbol (MLS 4.5.1)."""
    flat = _flatten_inline(
        f"""
    package P
        type E = enumeration(a, b);
        type F = E;
        type G = F;
        model M parameter {alias} f = E.b; end M;
    end P;""",
        "P.M",
    )
    assert set(flat.symbols) == {"f"}
    assert flat.symbols["f"].prefixes == ["parameter"]
    assert flat.symbols["f"].value.name == "P.E.b"


def test_builtin_enum_literals_are_enumeration_literals():
    """Builtin enum types (StateSelect) use EnumerationLiteral with ordinals."""
    ast_tree = ast.Tree()
    ss = ast_tree.classes["StateSelect"]
    assert ast.is_enumeration(ss)
    assert list(ss.symbols.keys()) == ["never", "avoid", "default", "prefer", "always"]
    for expected_ordinal, (name, sym) in enumerate(ss.symbols.items(), start=1):
        assert isinstance(sym, ast.EnumerationLiteral), f"{name!r} should be EnumerationLiteral"
        assert sym.ordinal == expected_ordinal


def test_replaceable_record_modification():
    """Modifications targeting symbols that only exist in the concrete redeclaration
    of a replaceable record must not raise a false 'symbol does not exist' error.

    Before the fix, _check_modification_targets ran against the abstract (empty) base
    class and rejected modifications that are valid for the concrete redeclared class.
    """
    flat = parse_and_flatten_model("ReplaceableModification.mo", "P.Example")
    assert "state.p" in flat.symbols
    assert "state.T" in flat.symbols


def test_time_in_modification():
    """'time' used as a modification value must not raise NameLookupError.

    'time' is a Modelica built-in variable (MLS §2.7) and must be left as-is
    during modification resolution rather than looked up in the instance tree.
    """
    flat = parse_and_flatten_model("TimeInModification.mo", "TimeInModification")
    assert "wz" in flat.symbols
    assert "x" in flat.symbols


def test_encapsulated_root_name_lookup():
    """Root-level names are not visible inside an encapsulated class (MLS 5.3.1);
    globally-rooted names (MLS 5.3.3) and imports (MLS 13.2.1) still resolve.

    Only predefined types, functions, and operators may be looked up past an
    encapsulated boundary, so P.Units.SI.Position must fail while
    .P.Units.SI.Position and an imported SI.Position succeed.
    """
    for model in ("P.GlobalName", "P.ImportedName"):
        instance = parse_and_instantiate_model("EncapsulatedFullyQualifiedType.mo", model)
        flat = tree.flatten_instance(instance)
        assert "x" in flat.symbols

    with pytest.raises(tree.ModelicaSemanticError):
        parse_and_instantiate_model("EncapsulatedFullyQualifiedType.mo", "P.LeakedRootName")


def test_div_builtin_in_dimension():
    """div() built-in used in a parameter dimension expression must evaluate correctly.

    Before the fix, div was absent from ExpressionEvaluator.binary_operator, so
    'n = div(shift, resolution)' stayed as an unevaluated Expression.  The downstream
    dimension 'buf[n+1]' then tried Python arithmetic on the Expression value and raised
    ModelicaSemanticError('Unable to evaluate expression: ...')
    """
    instance = parse_and_instantiate_model("DivInDimension.mo", "P.Example")
    flat = tree.flatten_instance(instance)
    # buf is a 2-element array: div(2,2)+1 = 2; flattened as b.buf[1] and b.buf[2]
    assert "b.buf[1]" in flat.symbols or "b.buf" in flat.symbols


@pytest.mark.library
@pytest.mark.msl
@pytest.mark.skipif(
    not os.path.isfile(os.path.join(MSL4_DIR, "Modelica", "package.mo")),
    reason="MSL-4.0.x submodule not present",
)
def test_idealgash2o_stale_stub_import():
    """Flatten Modelica.Media.Examples.IdealGasH2O through a stale root stub (MLS 5.3).

    Guards this commit's fix: Media.Common is fully instantiated while the root
    Modelica package is still a partial stub, so the enclosing
    ``import Modelica.Units.SI`` must resolve via the authoritative root instance
    (else ``Type SI.Area of symbol AMIN not found``).  Not minimally reproducible
    — it needs the real MSL Media hierarchy — so this is an ``msl``-marked test,
    deselected from the default fast run.  Run it with ``pytest -m msl``.
    """
    root = parser.modelicapath_to_tree([MSL4_DIR])
    flat = tree.flatten_class(root, "Modelica.Media.Examples.IdealGasH2O")
    assert "state.p" in flat.symbols
    assert "smoothState.T" in flat.symbols


@pytest.mark.xfail(reason="outer components are not yet merged with their inner match (MLS 5.4)")
def test_outer_component_resolves_to_inner():
    """An outer component is an alias for the matching inner declaration (MLS 5.4).

    Flattening must redirect references through the outer component to the
    inner one instead of keeping a separate flattened symbol for the outer.
    """
    flat = _flatten_inline(
        """
    model Comp
        outer Real T;
        Real u;
    equation
        u = T;
    end Comp;
    model M
        inner Real T = 25.0;
        Comp c;
    end M;""",
        "M",
    )
    assert "T" in flat.symbols
    assert "c.T" not in flat.symbols
    eq_map = {eq.left.name: eq.right for eq in flat.equations if hasattr(eq, "left")}
    assert eq_map["c.u"].name == "T"


def test_modification_referencing_outer_same_named_symbol():
    """A modification value naming an outer-scope symbol that shares the nested
    component's own local name resolves to the outer symbol, not itself."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Real theta;
    end Inner;
    model Outer
        parameter Real theta;
        Inner storage(theta = theta);
    end Outer;""",
        "Outer",
    )
    assert flat.symbols["storage.theta"].value.name == "theta"


def test_attribute_expr_prefers_own_member_over_outer_same_named_symbol():
    """A local name in a symbol's attribute expression binds to the component's
    own member, not to a same-named symbol of the enclosing model."""
    ast_tree = parser.parse(
        """
    model Inner
        Real a;
        Real b(start = 2 * a, fixed = false);
    end Inner;
    model Outer
        Real a;
        Inner c;
    end Outer;"""
    )
    flat_tree = tree.flatten(ast_tree, ast.ComponentRef.from_string("Outer"))
    start = flat_tree.classes["Outer"].symbols["c.b"].start
    assert start.operands[1].name == "c.a"


def test_sibling_modification_referencing_outer_same_named_symbol():
    """An outer-scope ref resolved into a sibling symbol's modification is not
    re-prefixed to the same-named sibling: `storage.b`'s value names the outer
    `theta`, and `storage.theta`'s value expression does too."""
    ast_tree = parser.parse(
        """
    model Inner
        parameter Real theta;
        parameter Real b;
    end Inner;
    model Outer
        parameter Real theta = 0.3;
        Inner storage(theta = 2 * theta, b = theta);
    end Outer;"""
    )
    flat_tree = tree.flatten(ast_tree, ast.ComponentRef.from_string("Outer"))
    symbols = flat_tree.classes["Outer"].symbols
    assert symbols["storage.b"].value.name == "theta"
    assert symbols["storage.theta"].value.operands[1].name == "theta"


def test_value_equation_keeps_resolved_outer_ref():
    """The value-equation pass (MLS 5.6.2 step 1.4) must not re-prefix an
    already-resolved outer-scope ref in a generated equation's right-hand
    side: `storage.b`'s modification names the outer `theta`, so the emitted
    equation is `storage.b = theta`, not `storage.b = storage.theta`."""
    ast_tree = parser.parse(
        """
    model Inner
        Real theta;
        Real b;
    end Inner;
    model Outer
        Real theta;
        Inner storage(b = theta);
    equation
        theta = 0.3;
        storage.theta = 1.0;
    end Outer;"""
    )
    flat_tree = tree.flatten(ast_tree, ast.ComponentRef.from_string("Outer"))
    eqs = {
        eq.left.name: getattr(eq.right, "name", getattr(eq.right, "value", None))
        for eq in flat_tree.classes["Outer"].equations
    }
    assert eqs == {"storage.b": "theta", "storage.theta": 1.0, "theta": 0.3}


def test_equation_ref_prefers_own_member_over_outer_same_named_symbol():
    """A bare name in a nested component's equation binds to that component's
    own member, not to a same-named symbol of the enclosing model (MLS 5.3.1)."""
    flat = _flatten_inline(
        """
    model Inner
        Real x;
    equation
        x = 1.0;
    end Inner;
    model Outer
        Real x;
        Inner c;
    equation
        x = 2.0;
    end Outer;""",
        "Outer",
    )
    eq_map = {eq.left.name: eq.right.value for eq in flat.equations}
    assert eq_map == {"c.x": 1.0, "x": 2.0}


def test_for_loop_index_not_shadowed_by_same_named_member():
    """A for-loop index wins over a same-named component member inside its own
    body (MLS 5.3.1 step 1, 11.2.2), while a reference to the member outside
    the loop still resolves to the member."""
    flat = _flatten_inline(
        """
    model Inner
        Real x[3];
        Real i;
    equation
        i = 1.0;
        for i in 1:3 loop
            x[i] = i;
        end for;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    member_eq, for_eq = flat.equations
    assert member_eq.left.name == "c.i"
    inner_eq = for_eq.equations[0]
    assert inner_eq.left.indices[0][0].name == "i"
    assert inner_eq.right.name == "i"


def test_for_loop_index_not_shadowed_by_same_named_member_in_algorithm():
    """Statement-path counterpart of the equation collision test above: an
    algorithm's for-loop index must win over a same-named component member."""
    flat = _flatten_inline(
        """
    model Inner
        Real i;
        Real y[3];
    algorithm
        i := 1.0;
        for i in 1:3 loop
            y[i] := i;
        end for;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    member_stmt, for_stmt = flat.statements
    assert member_stmt.left[0].name == "c.i"
    inner_stmt = for_stmt.statements[0]
    assert inner_stmt.left[0].indices[0][0].name == "i"
    assert inner_stmt.right.name == "i"


def test_for_loop_index_named_like_type_keeps_composite_lookup():
    """A for-loop index shadows only names written in the loop body (MLS 5.3.1
    step 1), not the internal type-name lookups that resolving a composite
    reference performs: with the index named like `c`'s record type, `Pkg.c.v`
    must still resolve (and inline, as a constant) inside the loop body."""
    flat = _flatten_inline(
        """
    package Pkg
      record R
        constant Real v = 1.5;
      end R;
      constant R c;
    end Pkg;
    model M
      Real z[3];
    equation
      for R in 1:3 loop
        z[R] = Pkg.c.v;
      end for;
    end M;""",
        "M",
    )
    inner_eq = flat.equations[0].equations[0]
    assert inner_eq.left.indices[0][0].name == "R"
    assert inner_eq.right.value == 1.5


def test_if_equation_condition_resolved_to_flat_name():
    """An if-equation's own conditions are ref-resolved like its branches."""
    flat = _flatten_inline(
        """
    model Inner
        Real x;
        Real y;
    equation
        x = 2.0;
        if x > 0 then
            y = 1.0;
        else
            y = 0.0;
        end if;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    if_eq = next(eq for eq in flat.equations if isinstance(eq, ast.IfEquation))
    cond = if_eq.conditions[0]
    assert cond.operands[0].name == "c.x"


def test_for_equation_range_bound_resolved_to_flat_name():
    """A for-equation's own range bounds are ref-resolved like its body."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Integer n = 3;
        Real y[3];
    equation
        for i in 1:n loop
            y[i] = i;
        end for;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    for_eq = next(eq for eq in flat.equations if isinstance(eq, ast.ForEquation))
    assert for_eq.indices[0].expression.stop.name == "c.n"


def test_nested_connect_refs_get_instance_prefix():
    """A connect clause inside an if-equation body has its connector refs prefixed
    with the enclosing component's instance path, like a top-level connect."""
    flat = _flatten_inline(
        """
    connector C = Real;
    model Inner
        parameter Boolean use = true;
        C a;
        C b;
    equation
        if use then
            connect(a, b);
        end if;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    if_eq = next(eq for eq in flat.equations if isinstance(eq, ast.IfEquation))
    (connect,) = if_eq.blocks[0]
    assert (connect.left.name, connect.right.name) == ("c.a", "c.b")


def test_function_call_arguments_resolved_to_flat_names():
    """Arguments of an equation-level function call inside a nested component
    resolve to the component's own members, like any other equation operand."""
    flat = _flatten_inline(
        """
    model Inner
        Real x;
        Real y;
    equation
        x = 1.0;
        assert(x > 0, "positive");
        when x > 2 then
            reinit(y, x);
        end when;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    assert_call, when_eq = [eq for eq in flat.equations if not isinstance(eq, ast.Equation)]
    assert assert_call.arguments[0].operands[0].name == "c.x"
    (reinit_call,) = when_eq.blocks[0]
    assert [arg.name for arg in reinit_call.arguments] == ["c.y", "c.x"]


def test_later_for_index_range_sees_earlier_index():
    """In `for i in ..., j in 1:i`, the later range binds to the earlier loop
    index, not to a same-named member of the component (MLS 11.2.2)."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Integer i = 5;
        Real z[3, 3];
    equation
        for i in 1:3, j in 1:i loop
            z[i, j] = 1.0;
        end for;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    for_eq = next(eq for eq in flat.equations if isinstance(eq, ast.ForEquation))
    assert for_eq.indices[1].expression.stop.name == "i"


@pytest.mark.xfail(reason="conditional component declarations are not yet evaluated (MLS 4.4.5)")
def test_conditional_component_removed():
    """A component whose condition is false is removed from the flat model (MLS 4.4.5)."""
    flat = _flatten_inline(
        """
    model M
        parameter Boolean use_x = false;
        Real x if use_x;
        Real y;
    equation
        y = 1.0;
    end M;""",
        "M",
    )
    assert "x" not in flat.symbols
    assert "y" in flat.symbols


@pytest.mark.xfail(
    raises=NotImplementedError,
    reason="stream connectors and inStream() are not yet supported (MLS 15)",
)
def test_stream_connector_instream():
    """Stream connector variables flatten and inStream() is expanded (MLS 15.2)."""
    flat = _flatten_inline(
        """
    connector FluidPort
        Real p;
        flow Real m_flow;
        stream Real h_outflow;
    end FluidPort;
    model M
        FluidPort a, b;
        Real h_mix;
    equation
        connect(a, b);
        h_mix = inStream(a.h_outflow);
    end M;""",
        "M",
    )
    assert "a.h_outflow" in flat.symbols
    assert "b.h_outflow" in flat.symbols


@pytest.mark.xfail(reason="operator record overload resolution is not yet implemented (MLS 14)")
def test_operator_record_overload():
    """Binary '+' on operator record operands resolves to the '+' operator function (MLS 14.4)."""
    flat = _flatten_inline(
        """
    operator record Complex
        Real re;
        Real im;
        encapsulated operator function '+'
            import Complex;
            input Complex c1;
            input Complex c2;
            output Complex result;
        algorithm
            result := Complex(re=c1.re + c2.re, im=c1.im + c2.im);
        end '+';
    end Complex;
    model M
        Complex a, b, c;
    equation
        c = a + b;
    end M;""",
        "M",
    )
    eq_map = {eq.left.name: eq.right for eq in flat.equations if hasattr(eq, "left")}
    # The builtin '+' must be replaced by a call to the Complex.'+' overload
    assert eq_map["c"].operator != "+"


@pytest.mark.xfail(reason="state machine transitions are not yet processed (MLS 17)")
def test_state_machine_transitions_processed():
    """transition() and initialState() define state machine semantics (MLS 17.1).

    Flattening must consume them into a state machine representation instead of
    leaving them behind as ordinary function-call equations.
    """
    flat = _flatten_inline(
        """
    model M
        inner Integer i(start = 0);
        block State1
            outer output Integer i;
        equation
            i = previous(i) + 2;
        end State1;
        State1 state1;
        block State2
            outer output Integer i;
        equation
            i = previous(i) - 1;
        end State2;
        State2 state2;
    equation
        initialState(state1);
        transition(state1, state2, i > 10, immediate = false);
        transition(state2, state1, i < 1, immediate = false);
    end M;""",
        "M",
    )
    leftover = [
        eq
        for eq in flat.equations
        if isinstance(eq, ast.Function) and eq.name in ("initialState", "transition")
    ]
    assert not leftover


def test_modelica_error_pickle_roundtrip():
    """ModelicaError must pickle and deepcopy for multiprocessing error marshalling."""
    err = tree.ModelicaSemanticError("some message")
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, tree.ModelicaSemanticError)
    assert str(restored) == "some message"
    assert str(copy.deepcopy(err)) == "some message"


def test_alias_type_input_output_prefix_preserved():
    """input/output prefixes on an alias-typed variable reach its flattened
    builtin leaf (MLS 5.6.2 step 1.3)."""
    flat = _flatten_inline(
        """
    model M
        type Flow = Real;
        input Flow u;
        output Flow y;
    equation
        y = u;
    end M;""",
        "M",
    )
    assert "input" in flat.symbols["u"].prefixes
    assert "output" in flat.symbols["y"].prefixes


def test_alias_type_array_dimensions_propagated():
    """Array dims on an alias-typed variable reach its flattened builtin leaf
    (MLS 5.6.2 step 1.3), including n=0, which must give a zero-length array."""
    flat = _flatten_inline(
        """
    model M
        type Flow = Real;
        input Flow u[3];
        parameter Integer n = 0;
        input Flow v[n];
    end M;""",
        "M",
    )
    (dim_u,) = flat.symbols["u"].dimensions
    assert dim_u[0].value == 3
    (dim_v,) = flat.symbols["v"].dimensions
    assert dim_v[0].value == 0


def test_modification_expression_rescopes_array_index():
    """A ComponentRef used as an array index inside an unfoldable modification
    expression is rescoped to its flat name too, not just the ref it indexes
    into (MLS 5.6.2 point B)."""
    flat = _flatten_inline(
        """
    model Inner
        Real x;
    end Inner;
    model Holder
        parameter Integer n = 2;
        Real b[3](min = 0);
        Inner c(x = max(b[1], b[n]));
    end Holder;
    model M
        Holder h;
    end M;""",
        "M",
    )
    (eq,) = [eq for eq in flat.equations if _ref_name(eq.left) == "h.c.x"]
    b_1, b_n = eq.right.operands  # max(b[1], b[n])
    assert b_1.name == "h.b"
    assert b_n.name == "h.b"
    (index,) = b_n.indices[0]
    assert index.name == "h.n"


def test_modification_array_literal_resolves_in_modification_scope():
    """Names in an array literal modification value resolve in the scope where
    the modification appears, not in the modified component (MLS 7.2.4)."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Integer n = 3;
        parameter Real x[3];
        parameter Real p[2];
        Real y[2];
    end Inner;
    model Holder
        parameter Real x[3];
        Inner c(y = {x[1], x[n]}, p = {x[2], n});
        parameter Integer n = 3;
    end Holder;
    model M
        Holder h;
    end M;""",
        "M",
    )
    (eq,) = [eq for eq in flat.equations if _ref_name(eq.left) == "h.c.y"]
    x_1, x_n = eq.right.values
    assert x_1.name == "h.x"
    assert x_n.name == "h.x"
    (index,) = x_n.indices[0]
    assert index.name == "h.n"
    x_2, n = flat.symbols["h.c.p"].value.values
    assert x_2.name == "h.x"
    assert n.name == "h.n"


def test_binding_equation_keeps_array_subscript():
    """A declaration binding equation whose value is a subscripted reference
    binds that array element, not the whole array (MLS 5.6.2 step 1.4)."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Integer n = 4;
        Real H[n];
    end Inner;
    model M
        Inner s(n = 4);
        Real y = s.H[s.n];
    end M;""",
        "M",
    )
    (eq,) = [eq for eq in flat.equations if _ref_name(eq.left) == "y"]
    assert eq.right.name == "s.H"
    (index,) = eq.right.indices[-1]
    assert index.name == "s.n"


def test_binding_equation_subscript_function_call_discovered():
    """A function called inside a binding equation's subscript is discovered like
    one called in the binding expression itself."""
    flat = _flatten_inline(
        """
    function idx
        input Real u;
        output Integer i;
    algorithm
        i := 1;
    end idx;
    model M
        Real a[2];
        Real y = a[idx(1)];
    equation
        a = {1, 2};
    end M;""",
        "M",
    )
    assert list(flat.functions) == ["idx"]


def test_constant_via_composite_name_lookup_resolves_dimension():
    """A constant reached through a nested package (composite name lookup,
    instantiated by _resolve_name rather than the normal flatten walk) resolves
    its declared value when used as an array dimension, e.g. a fill()/ones()
    size argument."""
    flat = _flatten_inline(
        """
    package Lib
        package Sub
            constant Integer k = 3;
        end Sub;
    end Lib;
    model M
        Real x[Lib.Sub.k];
    end M;""",
        "M",
    )
    (dim,) = flat.symbols["x"].dimensions
    assert dim[0].value == 3


def test_modification_expression_inlines_constant_operand():
    """A constant operand (never itself instantiated as a component) in an
    unfoldable modification expression is inlined as a literal, not just
    renamed like a regular ComponentRef operand (MLS 5.6.2)."""
    flat = _flatten_inline(
        """
    package Constants
        constant Real D2R = 0.017453292519943295;
    end Constants;
    model Inner
        Real x;
    end Inner;
    model Holder
        Real rotation_deg;
        Inner c(x = Constants.D2R * rotation_deg);
    end Holder;
    model M
        Holder h;
    end M;""",
        "M",
    )
    (eq,) = [eq for eq in flat.equations if _ref_name(eq.left) == "h.c.x"]
    d2r, rotation_deg = eq.right.operands
    assert isinstance(d2r, ast.Primary)
    assert d2r.value == 0.017453292519943295
    assert rotation_deg.name == "h.rotation_deg"


def test_constant_resolved_through_type_alias_extends_chain():
    """A constant whose type is an alias one level removed from a builtin
    (e.g. Modelica.Units.SI.Acceleration-style types) has its declared value
    threaded through the alias's own unnamed extends, not just direct-builtin
    typed constants."""
    flat = _flatten_inline(
        """
    package Constants
        type Accel = Real(unit="m/s2");
        constant Accel g_n = 9.80665;
    end Constants;
    model M
        Real y = Constants.g_n * 2;
    end M;""",
        "M",
    )
    (eq,) = flat.equations
    assert isinstance(eq.right, ast.Primary)
    assert eq.right.value == pytest.approx(19.6133)


def test_equation_inlines_constant_never_instantiated():
    """A global library constant referenced directly in an equation body (not
    a modification) is inlined even though it is never itself instantiated as
    a component and so has no flat symbol to rename to (MLS 5.6.2)."""
    flat = _flatten_inline(
        """
    package Constants
        constant Real g_n = 9.80665;
    end Constants;
    model M
        Real theta;
        Real y;
    equation
        y = theta * Constants.g_n;
    end M;""",
        "M",
    )
    (eq,) = flat.equations
    theta, g_n = eq.right.operands
    assert theta.name == "theta"
    assert isinstance(g_n, ast.Primary)
    assert g_n.value == 9.80665


def _subscript(cref):
    """Return the single subscript of a one-dimensional ComponentRef."""
    (index,) = cref.indices[0]
    return index


def test_for_array_in_modification_kept():
    """A constructor in a modification stays one, with its names resolved (MLS 10.4.1)."""
    flat = parse_and_flatten_model("ForArrayModification.mo", "ForArrayModification")

    # min = cat(1, {..}, {max(H_b[i], max(H_b[i + 1], H_b[i + 2])) for i in 1:n - 2}, {..})
    cat = flat.symbols["H"].min
    assert cat.operator.to_tuple() == ("cat",)
    for_array = cat.operands[2]
    assert isinstance(for_array, ast.ForArray)
    assert _ref_names(for_array) == {"max", "H_b", "i", "n"}

    # Literal array neighbors in the same cat() are left untouched.
    assert [_subscript(o).value for o in cat.operands[1].values[0].operands] == [1, 2]


@pytest.mark.parametrize(
    "body",
    ["i", "k * i", "x[i]", "sum(x[i:i + 1])", "if x[i] > 0 then 1 else 0", "{j for j in 1:i}"],
    ids=["iterator", "scalar", "element", "slice", "condition", "nested"],
)
def test_for_array_kept(body):
    """Flattening does not unroll a constructor, whatever its body (MLS 10.4.1)."""
    flat = _flatten_inline(
        f"""
    model M
        parameter Real k = 2;
        parameter Real x[4] = {{1, 2, 3, 4}};
        Real a[3](min = {{{body} for i in 1:3}});
    end M;""",
        "M",
    )
    for_array = flat.symbols["a"].min
    assert isinstance(for_array, ast.ForArray)
    assert _ref_names(for_array) <= {"i", "j", "k", "x", "sum"}


def test_for_array_function_calls_discovered():
    """The functions that a constructor calls are found, so that they are flattened too."""
    ast_tree = parser.parse(
        """
    model M
        function f
            input Real u;
            output Real y;
        algorithm
            y := 2 * u;
        end f;
        parameter Real x[:] = {1, 2, 3};
        parameter Integer n = size(x, 1);
        Real a[3](min = {f(i) for i in 1:n});
    end M;"""
    )
    # Not _flatten_inline: resolving a function call in a modification rewrites the
    # parsed AST, for an array without iterators just as much as for one with.
    flat = tree.flatten_class(ast_tree, "M")
    assert isinstance(flat.symbols["a"].min, ast.ForArray)
    assert "M.f" in flat.functions


@pytest.mark.parametrize("op", ["sum", "product", "min", "max"])
def test_reduction_in_modification_kept(op):
    """A reduction in a modification stays a reduction (MLS 10.3.4.1)."""
    flat = _flatten_inline(
        f"""
    model M
        parameter Real x[3] = {{1, 2, 3}};
        Real y(min = {op}(x[i] for i in 1:3));
    end M;""",
        "M",
    )
    reduction = flat.symbols["y"].min
    assert reduction.operator.to_tuple() == (op,)
    (for_array,) = reduction.operands
    assert isinstance(for_array, ast.ForArray) and for_array.reduction


@pytest.mark.parametrize(
    "outer_declarations",
    ["", "parameter Real lo[2] = {-1, -2}; parameter Integer m = 2;"],
    ids=["no_outer_names", "same_names_outside"],
)
def test_for_array_unknown_range_names_resolved_where_written(outer_declarations):
    """A constructor resolves its names in the class of the modification (MLS 7.2.4)."""
    flat = _flatten_inline(
        f"""
    model A
        parameter Integer n = 2;
        Real x[n];
    end A;
    model B
        A a(n = 2, x(min = {{lo[i] for i in 1:m}}, max = 2 * {{lo[i] for i in 1:m}}));
        parameter Real lo[2] = {{5, 6}};
        parameter Integer m = 2;
    end B;
    model C
        {outer_declarations}
        B b;
    end C;""",
        "C",
    )
    x = flat.symbols["b.a.x"]
    assert isinstance(x.min, ast.ForArray)
    assert _ref_names(x.min) == {"b.lo", "b.m", "i"}
    assert _ref_names(x.max) == {"b.lo", "b.m", "i"}


def _ref_names(node):
    """Return the names of all ComponentRefs under node, including those in subscripts."""
    if isinstance(node, (list, tuple)):
        return {name for n in node for name in _ref_names(n)}
    if not isinstance(node, ast.Node):
        return set()
    names = {node.name} if isinstance(node, ast.ComponentRef) else set()
    return names | _ref_names(list(vars(node).values()))


@pytest.mark.parametrize(
    "declaration, equation, expected",
    [
        ("Real y[3]", "y = {2 * x[i] for i in 1:3}", {"c.x", "c.y", "i"}),
        (
            "parameter Integer n = 3; Real y[n]",
            "y = {x[i] for i in 1:n}",
            {"c.n", "c.x", "c.y", "i"},
        ),
        ("parameter Integer i = 7; Real y[3]", "y = {x[i] for i in 1:3}", {"c.x", "c.y", "i"}),
        ("Real y", "y = sum(x[i] * i for i in 1:3)", {"c.x", "c.y", "i", "sum"}),
        (
            "Real y",
            "y = sum(sum(x[j] * i for j in 1:3) for i in 1:2)",
            {"c.x", "c.y", "i", "j", "sum"},
        ),
    ],
    ids=["constructor", "range_parameter", "iterator_shadows_parameter", "reduction", "nested"],
)
def test_for_array_in_component_equation(declaration, equation, expected):
    """Names in a constructor in a component equation flatten, except the iterator."""
    flat = _flatten_inline(
        f"""
    model M
        model C
            parameter Real x[3];
            {declaration};
        equation
            {equation};
        end C;
        C c;
    end M;""",
        "M",
    )
    assert _ref_names(flat.equations) == expected


def test_for_array_in_nested_and_inherited_equation():
    """A constructor flattens through several levels of nesting and through extends."""
    flat = _flatten_inline(
        """
    model M
        partial model P
            parameter Real x[2];
            Real y[2];
        equation
            y = {x[i] for i in 1:2};
        end P;
        model B
            extends P;
        end B;
        model A
            B b;
        end A;
        A a;
    end M;""",
        "M",
    )
    assert _ref_names(flat.equations) == {"a.b.x", "a.b.y", "i"}


@pytest.mark.parametrize(
    "declarations, expected",
    [
        ("parameter Integer i = 7; Real y[3](min = {2 * x[i] for i in 1:n});", {"c.n", "c.x", "i"}),
        ("Integer i; Real y[3](min = {2 * i for i in 1:n});", {"c.n", "i"}),
        (
            "parameter Integer i = 2; Real y[2](min = {2 * i for i in 1:i + n - 3});",
            {"c.i", "c.n", "i"},
        ),
    ],
    ids=["parameter", "variable", "range_reads_member"],
)
def test_for_array_iterator_shadows_member_in_modification(declarations, expected):
    """An iterator hides a same-named member in a modification, but not in its own range."""
    txt = f"""
    model M
        model C
            parameter Real x[3];
            {declarations}
            parameter Integer n = 3;
        end C;
        C c;
    end M;"""
    flat_tree = tree.flatten(parser.parse(txt), "M")
    assert _ref_names(flat_tree.classes["M"].symbols["c.y"].min) == expected


@pytest.mark.parametrize(
    "declarations",
    [
        "parameter Integer i = 7; Real y[3] = {x[i] for i in 1:n};",
        "Real i; Real y[3] = {1.0 * i for i in 1:n};",
        "parameter Integer i = 7; Real y = sum(x[i] for i in 1:n);",
        "parameter Integer i = 7; parameter Real y[3] = {x[i] for i in 1:n};",
    ],
    ids=["parameter", "variable", "reduction", "parameter_declaration"],
)
def test_for_array_iterator_shadows_member_in_declaration_equation(declarations):
    """An iterator hides a same-named member in a declaration equation (MLS 10.4.1)."""
    flat = _flatten_inline(
        f"""
    model M
        model C
            parameter Real x[3];
            {declarations}
            parameter Integer n = 3;
        end C;
        C c;
    end M;""",
        "M",
    )
    names = _ref_names([flat.equations, flat.symbols["c.y"].value])
    assert "i" in names
    assert "c.i" not in names


@pytest.mark.parametrize(
    "start, step, stop, expected",
    [
        (1, 2, 5, [1, 3, 5]),
        (1, 2, 4, [1, 3]),
        (3, -1, 1, [3, 2, 1]),
        (1, 1, 0, []),
        (1, -1, 2, []),
        # (0.3 - 0.0) / 0.1 is just below 3
        (0.0, 0.1, 0.3, [0.0, 0.1, 0.2]),
        (0.0, 1.0, 1.0 - 2**-41, [0.0]),
        (1e-308, 1e308, 0.0, []),
        (1e308, 1e-308, 0.0, []),
    ],
)
def test_range_values(start, step, stop, expected):
    """The elements of start:step:stop are those of MLS 3.7, 10.4.3, without a tolerance."""
    assert tree.range_values(start, step, stop) == expected


def test_range_values_zero_step():
    with pytest.raises(tree.ModelicaSemanticError, match="step must not be zero"):
        tree.range_values(1, 0, 3)


def test_dimension_using_type_alias_parameter_keeps_declaration():
    """A parameter of an alias type used in an earlier dimension is flattened normally."""
    flat = _flatten_inline(
        """
        model A
          type Count = Integer;
          Real x[n + 1];
          parameter Count n = 2;
        end A;
        """,
        "A",
    )
    assert "parameter" in flat.symbols["n"].prefixes
    assert flat.symbols["n"].value == 2
    assert _dim(flat, "x") == 3


def test_dimension_using_record_array_member_keeps_outer_dimensions():
    """A record array member named in an earlier dimension keeps the array's dimensions."""
    flat = _flatten_inline(
        """
        model B
          record P
            Real y[2];
          end P;
          Real x[size(p.y, 1)];
          P p[3];
        end B;
        """,
        "B",
    )
    dims = range(len(flat.symbols["p.y"].dimensions))
    assert [_dim(flat, "p.y", axis) for axis in dims] == [3, 2]


@pytest.mark.parametrize("air, size", [("Air", 2), ("Moist", 3)])
def test_redeclared_component_drops_replaced_class_constants(air, size):
    """Equations and dimensions of a redeclared component use the same package constant."""
    flat = _flatten_inline(
        f"""
    package V
        package PM
            constant String names[:] = {{"a"}};
            final constant Integer nX = size(names, 1);
        end PM;
        package Air extends PM(names = {{"w", "a"}}); end Air;
        package Moist extends PM(names = {{"w", "a", "c"}}); end Moist;
        partial model PartialVol
            replaceable package Medium = PM;
            Real X[Medium.nX];
            Real q;
        end PartialVol;
        model Vol extends PartialVol; equation q = Medium.nX; end Vol;
        model Kept
            replaceable package Medium = PM;
            replaceable PartialVol vol(redeclare package Medium = Medium);
        end Kept;
        model M Kept k(redeclare package Medium = {air}, redeclare Vol vol); end M;
    end V;""",
        "V.M",
    )
    (equation,) = flat.equations
    assert _dim(flat, "k.vol.X") == size
    assert flat.symbols[equation.right.name].value.value == size
    assert [s.value.value for n, s in flat.symbols.items() if n.endswith("nX")] == [size]


def test_tree_walker_extends_cycle():
    """The walker skips the extends clause's back-reference to its enclosing class."""

    class Collector(tree.TreeListener):
        def __init__(self):
            super().__init__()
            self.extends = []

        def enterExtendsClause(self, node):
            self.extends.append(node)

    ast_tree = parser.parse("model A Real x; end A; model B extends A; end B; model C B b; end C;")
    listener = Collector()
    tree.TreeWalker().walk(listener, ast_tree)
    assert [e.component.name for e in listener.extends] == ["A"]

    # Reaches the extends clause through the instance's AST reference
    instance = tree.instantiate(ast_tree, "C")
    listener = Collector()
    tree.TreeWalker().walk(listener, instance.symbols["b"])
    assert [e.component.name for e in listener.extends] == ["A"]


def test_instance_symbol_attribute_count():
    """A fresh InstanceSymbol stays under CPython's 30-key compact instance dict"""
    from pymoca.tree.instance import InstanceSymbol

    symbol = InstanceSymbol()
    assert len(vars(symbol)) <= 29
    assert (symbol.redeclared_by, symbol.incomplete, symbol.constraining_clause) == (
        None,
        False,
        None,
    )

    # A set value survives copying and does not leak to the class default
    symbol.incomplete = True
    symbol.constraining_clause = ast.ConstrainingClause()
    for copied in (pickle.loads(pickle.dumps(symbol)), copy.deepcopy(symbol), symbol.clone()):
        assert copied.incomplete is True
        assert isinstance(copied.constraining_clause, ast.ConstrainingClause)
    assert InstanceSymbol().incomplete is False
    assert len(vars(ast.Symbol())) <= 24
    assert len(vars(ast.Class())) <= 21


if __name__ == "__main__":
    import pytest as _pytest

    _pytest.main([__file__])
