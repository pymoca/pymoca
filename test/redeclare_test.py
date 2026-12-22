#!/usr/bin/env python
"""
Tests for redeclaration semantics.
"""

import os

from conftest_parse import (
    MODEL_DIR,
    check_redeclare_expects,
    parse_and_flatten_model,
    parse_and_instantiate_model,
    parse_model_files,
    redeclare_expect,
)

from pymoca import ast
from pymoca import parser
from pymoca import tree

import pytest


def test_flattening_redeclare_class_extends():
    """Test redeclare class extends construct"""

    flat = parse_and_flatten_model("RedeclareClassExtends.mo", "P.TestOK")
    assert "ma.X" in flat.symbols
    assert "ma.T" in flat.symbols
    assert "eta" in flat.symbols

    eq_map = {eq.left.name: eq.right for eq in flat.equations if hasattr(eq, "left")}
    assert "ma.X" in eq_map
    assert [v.value for v in eq_map["ma.X"].values] == [0, 1]
    assert "eta" in eq_map
    assert eq_map["eta"].operator == "P.MoistAir.dynamicViscosity"


@pytest.mark.xfail(
    reason="undefined array-dimension constants are not yet detected (MLS §10.1)",
)
def test_undefined_array_dimension_constant():
    """A constant used as an array dimension must be evaluable (MLS §10.1).
    P.TestFail2 isolates the nX-undefined intent of MLS §7.3.1 (MoistAir2) without
    triggering the §5.3.2 partial-class lookup error that masks it in P.TestFail."""
    with pytest.raises(tree.ModelicaSemanticError):
        parse_and_instantiate_model("RedeclareClassExtends.mo", "P.TestFail2")


def test_redeclare_class():
    """Test redeclaration of class of contained components"""

    instance = parse_and_instantiate_model("RedeclareClass.mo", "Package.Model")

    expect = [
        redeclare_expect("b0.b", "Boolean", False, False),
        redeclare_expect("b1.b", "Integer", 3, False),
        redeclare_expect("b2.b", "Boolean", False, False),
    ]
    check_redeclare_expects(instance, expect)

    # Symbols themselves were not declared replaceable
    for name in ("b0", "b1", "b2"):
        assert not instance.symbols[name].replaceable


def test_redeclare_components():
    """Test redeclaration of components of same type"""

    instance = parse_and_instantiate_model("RedeclareComponents.mo", "Package.Model")

    expect = [
        redeclare_expect("b1.x", "Integer", 1, False),
        redeclare_expect("b2.x", "Integer", 2, False),
        redeclare_expect("b0.x", "Real", 0.0, True),
    ]
    check_redeclare_expects(instance, expect)

    # Symbols themselves were not declared replaceable
    for name in ("b1", "b2", "b0"):
        assert not instance.symbols[name].replaceable


def test_redeclare_component_in_extends():
    """Test redeclaration of components in extends clause"""

    instance = parse_and_instantiate_model("RedeclareComponentInExtends.mo", "M")

    expect = [
        redeclare_expect("M.d1.x", "Integer", 1, False),
        redeclare_expect("M.d2.x", "Integer", 2, False),
        redeclare_expect("M.d3.x", "Integer", 3.0, True),
        redeclare_expect("M.d4.x", "Integer", 4.0, True),
        redeclare_expect("M.d5.x", "String", "5", True),
    ]
    check_redeclare_expects(instance, expect)

    # Symbols themselves were not declared replaceable
    for name in ("d1", "d2", "d3", "d4", "d5"):
        assert not instance.symbols[name].replaceable


def test_redeclare_component_in_declaration():
    """Test redeclaration of components in component declaration"""
    instance = parse_and_instantiate_model("RedeclareComponentInDeclaration.mo", "M")

    expect = [
        redeclare_expect("M.ir1.x", "Real", 1.0, False),
        redeclare_expect("M.ir2.x", "Real", 2.0, False),
        redeclare_expect("M.ir3.x", "Real", 3.0, True),
        redeclare_expect("M.ir4.x", "Real", 4.0, True),
        redeclare_expect("M.ir5.x", "Real", 5.0, True),
    ]
    check_redeclare_expects(instance, expect)

    # Symbols themselves were not declared replaceable
    for name in ("ir1", "ir2", "ir3", "ir4", "ir5"):
        assert not instance.symbols[name].replaceable, f"{name} is replaceable"


def test_redeclare_component_complicated():
    """Test more complicated cases of redeclaring components

    This includes direct and indirect redeclarations, multiple levels of inheritance
    with modifications, and redeclarations of components with different types.
    """

    instance = parse_and_instantiate_model("RedeclareComponentComplicated.mo", "P.M")
    expect = [
        redeclare_expect("num", "Integer", 4, True),
        redeclare_expect("b.num", "Integer", 5, True),
        redeclare_expect("f.num", "Real", 6.0, False),
        redeclare_expect("f2.num", "Integer", 1, True),
    ]
    check_redeclare_expects(instance, expect)

    # Symbols themselves were declared replaceable
    for name in ("f", "f2"):
        assert instance.symbols[name].replaceable, f"{name} not replaceable"

    instance = parse_and_instantiate_model("RedeclareComponentComplicated.mo", "P.M2")
    expect = [
        redeclare_expect("num", "Real", 7.0, False),
        redeclare_expect("b.num", "Integer", 5, True),
        # G is `type G = Real`, so resolves to Real at the symbol level
        redeclare_expect("g", "Real", 8.0, False),
    ]
    check_redeclare_expects(instance, expect)


def test_redeclare_component_type_compatibility():
    """Test type compatibility for redeclaration of components of builtin types"""

    # TODO: Update when value/type compatibility checking is added to flattening
    # The redeclare clears the original value, so all flattened values are None.
    # Type compatibility errors (e.g. Boolean x = true redeclared as Integer)
    # should be caught in a future type-checking pass.

    instance = parse_and_instantiate_model("RedeclareTypeCompatibility.mo", "M")
    expect = [
        redeclare_expect("b2i.x", "Integer", True, True),
        redeclare_expect("b2r.x", "Real", True, True),
        redeclare_expect("b2s.x", "String", True, True),
        redeclare_expect("i2r.x", "Real", -1, True),
        redeclare_expect("i2s.x", "String", -1, True),
        redeclare_expect("r2i.x", "Integer", 3.5, True),
        redeclare_expect("r2b.x", "Boolean", 3.5, True),
        redeclare_expect("r2s.x", "String", 3.5, True),
        redeclare_expect("sr2b.x", "Boolean", 3.5, True),
        redeclare_expect("sr2i.x", "Integer", 3.5, True),
        redeclare_expect("ss2r.x", "Real", "foo", True),
        redeclare_expect("ss2rv.x", "Real", 3.5, True),
    ]
    check_redeclare_expects(instance, expect)

    # Flattening succeeds (no type errors raised yet)
    flat = tree.flatten_instance(instance)
    assert len(flat.symbols) == 12


def test_redeclare_class_with_symbol_error():
    """Test redeclaration of a class with a symbol is disallowed"""

    txt = """
        model A
            model B
                replaceable model C
                    Real c;
                end C;
                C b;
            end B;
            B a;
            B b(redeclare model C = a); // Error: redeclare class C with component a
        end A;
    """
    ast_tree = parser.parse(txt)
    with pytest.raises(
        tree.ModelicaSemanticError, match="Redeclaring C with component a in scope A"
    ):
        _ = tree.instantiate(ast_tree, "A")


def test_missing_redeclare_class_error():
    """Test redeclaration with a class that can't be found"""

    txt = """
        model A
            model B
                replaceable model C
                    Real c;
                end C;
                C b;
            end B;
            B b(redeclare model C = D); // Error: D doesn't exist
        end A;
    """
    ast_tree = parser.parse(txt)
    with pytest.raises(tree.ModelicaSemanticError, match="Redeclare class D not found in scope A"):
        _ = tree.instantiate(ast_tree, "A")


def test_redeclare_in_extends():
    instance = parse_and_instantiate_model("RedeclareInExtends.mo", "ChannelZ")

    assert "Z" in instance.extends[0].symbols["down"].type.symbols

    flat_tree = tree.flatten_instance(instance)

    assert "down.Z" in flat_tree.symbols


def test_redeclaration_scope():
    instance = parse_and_instantiate_model("RedeclarationScope.mo", "ChannelZ")

    c_type = instance.symbols["c"].type
    assert "Z" in c_type.symbols["up"].type.extends[0].symbols
    assert "A" in c_type.symbols["down"].type.symbols

    flat_tree = tree.flatten_instance(instance)

    assert "c.up.Z" in flat_tree.symbols
    assert "c.down.A" in flat_tree.symbols


def test_redeclaration_scope_alternative():
    instance = parse_and_instantiate_model("RedeclarationScopeAlternative.mo", "ChannelZ")

    c_type = instance.symbols["c"].type
    assert "Z" in c_type.symbols["up"].type.extends[0].symbols
    assert "A" in c_type.symbols["down"].type.symbols

    flat_tree = tree.flatten_instance(instance)

    assert "c.up.Z" in flat_tree.symbols
    assert "c.down.A" in flat_tree.symbols


def test_extends_redeclareable():
    ast_tree = parser.parse_file(os.path.join(MODEL_DIR, "ExtendsRedeclareable.mo"))

    with pytest.raises(
        tree.ModelicaSemanticError, match="In D extends C, C and parents cannot be replaceable"
    ):
        instance = tree.instantiate(ast_tree, "E")  # noqa: F841


def test_redeclare_nonreplaceable():
    ast_tree = parser.parse_file(os.path.join(MODEL_DIR, "RedeclareNonReplaceable.mo"))

    with pytest.raises(tree.ModelicaSemanticError, match="Redeclaring D.C that is not replaceable"):
        instance = tree.instantiate(ast_tree, "E")  # noqa: F841


def test_redeclare_nested():
    with pytest.raises(parser.ModelicaSyntaxError, match="missing '=' at '.'"):
        _ = parse_model_files("RedeclareNestedClass.mo.fail_parse")


# --- Prefix check/preserve tests (MLS 7.3) ---


def _flatten_inline(txt, model_name):
    ast_tree = parser.parse(txt)
    instance = tree.instantiate(ast_tree, model_name)
    return tree.flatten_instance(instance)


def test_redeclare_connector_prefix_preserved_from_original():
    """flow prefix from original is preserved when redeclare omits it."""
    flat = _flatten_inline(
        """
    connector C
        replaceable flow Real x;
    end C;
    connector D
        extends C(redeclare Real x);
    end D;""",
        "D",
    )
    assert "flow" in flat.symbols["x"].prefixes


def test_redeclare_connector_prefix_matches_original():
    """Redeclare that repeats the original flow prefix is accepted."""
    flat = _flatten_inline(
        """
    connector C
        replaceable flow Real x;
    end C;
    connector D
        extends C(redeclare flow Real x);
    end D;""",
        "D",
    )
    assert "flow" in flat.symbols["x"].prefixes


def test_redeclare_connector_prefix_mismatch_raises():
    """Adding flow to a non-flow original raises ModelicaSemanticError."""
    with pytest.raises(
        tree.ModelicaSemanticError,
        match=r"Redeclare of 'C\.x' changes connector prefix from None to 'flow'",
    ):
        _flatten_inline(
            """
    connector C
        replaceable Real x;
    end C;
    connector D
        extends C(redeclare flow Real x);
    end D;""",
            "D",
        )


def test_redeclare_variability_strengthen_accepted():
    """Redeclare may strengthen variability from continuous to parameter."""
    flat = _flatten_inline(
        """
    model Base
        replaceable Real x = 0.0;
    end Base;
    model Derived
        extends Base(redeclare parameter Real x = 1.0);
    end Derived;""",
        "Derived",
    )
    assert "parameter" in flat.symbols["x"].prefixes


def test_redeclare_variability_loosen_raises():
    """Explicit weakening of variability from parameter to discrete raises."""
    with pytest.raises(
        tree.ModelicaSemanticError,
        match=r"Redeclare of 'Base\.x' loosens variability from 'parameter' to 'discrete'",
    ):
        _flatten_inline(
            """
    model Base
        replaceable parameter Real x = 0.0;
    end Base;
    model Derived
        extends Base(redeclare discrete Real x = 1.0);
    end Derived;""",
            "Derived",
        )


def test_redeclare_variability_omit_preserves():
    """Omitting variability in a redeclare preserves the original prefix (MLS 7.3)."""
    flat = _flatten_inline(
        """
    model Base
        replaceable parameter Real x = 0.0;
    end Base;
    model Derived
        extends Base(redeclare Real x = 1.0);
    end Derived;""",
        "Derived",
    )
    assert "parameter" in flat.symbols["x"].prefixes


def test_redeclare_causality_mismatch_raises():
    """Redeclare that changes causality from input to output raises."""
    with pytest.raises(
        tree.ModelicaSemanticError,
        match=r"Redeclare of 'Base\.x' changes causality prefix from 'input' to 'output'",
    ):
        _flatten_inline(
            """
    block Base
        replaceable input Real x;
    end Base;
    block Derived
        extends Base(redeclare output Real x);
    end Derived;""",
            "Derived",
        )


# --- Class-kind compatibility tests (MLS 6.4 / 7.3.2) ---


def test_redeclare_class_same_kind_accepted():
    """Redeclare a replaceable class with another class of the same kind."""
    flat = _flatten_inline(
        """
    model A Real x = 1.0; end A;
    model B extends A; Real y = 2.0; end B;
    model M
        replaceable model Inner = A;
        Inner m;
    end M;
    model D
        extends M(redeclare model Inner = B);
    end D;""",
        "D",
    )
    assert "m.x" in flat.symbols
    assert "m.y" in flat.symbols


def test_redeclare_class_kind_mismatch_rejected():
    """Redeclare that changes class kind from model to connector raises."""
    with pytest.raises(
        tree.ModelicaSemanticError,
        match=r"changes class kind from 'model' to 'connector'",
    ):
        _flatten_inline(
            """
    connector C Real x; end C;
    model M
        replaceable model Inner end Inner;
        Inner m;
    end M;
    model D
        extends M(redeclare connector Inner = C);
    end D;""",
            "D",
        )


def test_redeclare_package_with_package_accepted():
    """Replacing one package with another of the same kind is accepted."""
    flat = _flatten_inline(
        """
    package PA constant Real k = 1.0; end PA;
    package PB constant Real k = 2.0; end PB;
    model M
        replaceable package P = PA;
        parameter Real v = P.k;
    end M;
    model D
        extends M(redeclare package P = PB);
    end D;""",
        "D",
    )
    assert "v" in flat.symbols
    # P.k resolves to PB.k = 2.0 after the redeclare; constant is now folded to literal.
    assert flat.symbols["v"].value == 2.0


def test_redeclare_component_preserves_original_modifier():
    """MLS §7.3.2 spec example: redeclare B a(y=2) merges with original a(x=1).

    Equivalent result: B a(x=1, y=2) — original modifier x=1 must survive.
    """
    flat = _flatten_inline(
        """
    class A
        parameter Real x = 0.0;
    end A;
    class B
        parameter Real x = 0.0;
        parameter Real y = 0.0;
    end B;
    class C
        replaceable A a(x = 1.0);
    end C;
    class D
        extends C(redeclare B a(y = 2.0));
    end D;""",
        "D",
    )
    assert "a.x" in flat.symbols
    assert "a.y" in flat.symbols
    assert flat.symbols["a.x"].value == 1.0
    assert flat.symbols["a.y"].value == 2.0


def test_redeclare_inherited_modifier_preserved():
    """Modifier on replaceable symbol survives redeclare when the modified parameter
    lives only via extends in the redeclare target class (not as a direct symbol).
    """
    instance = parse_and_instantiate_model("RedeclareInheritsMods.mo", "P.User")
    flat = tree.flatten_instance(instance)

    assert "src.offset" in flat.symbols
    assert flat.symbols["src.offset"].value == 1.0


def test_redeclare_qualified_type_name():
    """Redeclare with a qualified (dotted) type name resolves the full path.

    When the redeclare type is a composite name like Inner.Concrete, lookup
    must traverse the full ComponentRef, not just the first segment.
    """
    instance = parse_and_instantiate_model("RedeclareQualifiedType.mo", "P.User")
    flat = tree.flatten_instance(instance)

    assert "src.offset" in flat.symbols
    assert flat.symbols["src.offset"].value == 1.0


def _values(flat):
    """Return the right-hand side value or name of each equation by left-hand side name."""
    values = {}
    for eq in flat.equations:
        assert eq.left.name not in values, f"duplicate equation for {eq.left.name}"
        values[eq.left.name] = getattr(eq.right, "value", None) or eq.right.name
    return values


def test_redeclared_component_replaces_class_contents():
    """Only the replacement's elements and equations are in the flat model (MLS 7.3)."""
    flat = _flatten_inline(
        """
    package L
        type Temp = Real(unit = "K");
        model P parameter Real y[4]; end P;
        model V0 P p[3]; Real a; parameter Temp T = 300; equation a = time; end V0;
        model V1 extends V0; Real q; equation q = a; end V1;
        model Other Real a; Real b; equation a = 2; b = 3; end Other;
        model K replaceable V0 vol; end K;
        model Array replaceable V0 vol[2]; end Array;
        model M
            K k(redeclare V1 vol); K o(redeclare Other vol); K own; Array r(redeclare Other vol);
        end M;
    end L;""",
        "L.M",
    )
    assert set(flat.symbols) == {
        *("k.vol.p.y", "k.vol.a", "k.vol.T", "k.vol.q"),
        *("o.vol.a", "o.vol.b", "r.vol.a", "r.vol.b"),
        *("own.vol.p.y", "own.vol.a", "own.vol.T"),
    }
    assert [level[0].value for level in flat.symbols["r.vol.a"].dimensions] == [None, 2, None]
    assert _values(flat) == {
        "k.vol.a": "time",
        "k.vol.q": "k.vol.a",
        "o.vol.a": 2,
        "o.vol.b": 3,
        "r.vol.a": 2,
        "r.vol.b": 3,
        "own.vol.a": "time",
    }
    for name in ("k.vol", "own.vol"):
        dims = [dim.value for level in flat.symbols[f"{name}.p.y"].dimensions for dim in level]
        assert dims == [None, None, 3, 4]
        assert "parameter" in flat.symbols[f"{name}.T"].prefixes
        assert flat.symbols[f"{name}.T"].value == 300


@pytest.mark.parametrize(
    "redeclares, expected",
    [
        ("redeclare A u, redeclare C v", {"h.u.a": 1, "h.v.c": 2}),
        ("redeclare C v, redeclare A u", {"h.u.a": 1, "h.v.c": 2}),
        ("redeclare C u, redeclare A v", {"h.u.c": 2, "h.v.a": 1}),
        ("redeclare A v", {"h.v.a": 1}),
        ("redeclare A u(a = 5), redeclare A v", {"h.u.a": 5, "h.v.a": 1}),
    ],
)
def test_redeclared_component_does_not_affect_siblings(redeclares, expected):
    """A redeclare replaces one component, not others declared with the same type."""
    flat = _flatten_inline(
        f"""
    package S
        model P Real p; end P;
        model A extends P; Real a = 1; end A;
        model C extends P; Real c = 2; end C;
        model H replaceable P u; replaceable P v; P w; end H;
        model M H h({redeclares}); H o; end M;
    end S;""",
        "S.M",
    )
    inherited = {f"{holder}.{name}.p" for holder in ("h", "o") for name in "uvw"}
    assert set(flat.symbols) == inherited | set(expected)
    assert _values(flat) == expected


@pytest.mark.parametrize("first", [True, False])
def test_redeclared_component_keeps_sibling_modifications(first):
    """Modified siblings of a redeclared component keep their other defaults."""
    siblings = "B c(k = 6); B d(j = 3);"
    redeclared = "replaceable B b;"
    body = f"{redeclared} {siblings}" if first else f"{siblings} {redeclared}"
    flat = _flatten_inline(
        f"""
    package S
        model B parameter Real k = 1; parameter Real j = 2; end B;
        model G extends B(j = 7); end G;
        model H {body} end H;
        model M H h(redeclare G b); end M;
    end S;""",
        "S.M",
    )
    assert {name: symbol.value for name, symbol in flat.symbols.items()} == {
        **{"h.b.k": 1, "h.b.j": 7},
        **{"h.c.k": 6, "h.c.j": 2},
        **{"h.d.k": 1, "h.d.j": 3},
    }


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "kind, prefix, replacement",
    [
        ("record", "parameter", "Derived"),
        ("record", "parameter", "Other"),
        ("model", "", "Derived"),
        ("model", "", "Other"),
    ],
)
def test_redeclared_component_member_references(kind, prefix, replacement, first):
    """References to members of a redeclared component name the component (MLS 5.6.2)."""
    declaration = f"replaceable {prefix} Generic per;"
    uses = """
        parameter Real p = per.g;
        Use u(x = per.g);
        Real s(start = per.g);
        Real a[per.n];"""
    text = f"""
    package P
        {kind} Generic
            parameter Real g = 1; parameter Integer n = 1; parameter Real v[:] = {{0}};
        end Generic;
        {kind} Derived extends Generic(g = 9, n = 3, v = {{1, 2}}); end Derived;
        {kind} Other
            parameter Real g = 9; parameter Integer n = 3; parameter Real v[:] = {{1, 2}};
        end Other;
        model Use parameter Real x = 0; end Use;
        model H {declaration + uses if first else uses + declaration} end H;
        model M H h(redeclare {prefix} {replacement} per); end M;
    end P;"""
    flat = _flatten_inline(text, "P.M")
    assert set(flat.symbols) == {
        *("h.per.g", "h.per.n", "h.per.v"),
        *("h.p", "h.u.x", "h.s", "h.a"),
    }
    assert flat.symbols["h.per.g"].value == 9
    assert flat.symbols["h.p"].value.name == "h.per.g"
    assert flat.symbols["h.u.x"].value.name == "h.per.g"
    assert flat.symbols["h.s"].start.name == "h.per.g"
    for name in ("h.per.g", "h.p", "h.u.x"):
        assert "parameter" in flat.symbols[name].prefixes


@pytest.mark.parametrize(
    "redeclares, x_size, y_size",
    [
        ("redeclare D x", 4, 2),
        ("redeclare D y", 2, 4),
        ("redeclare D x, redeclare D y", 4, 4),
    ],
)
def test_redeclared_component_dimension_uses_own_member(redeclares, x_size, y_size):
    """A dimension through one of two components of a type uses that component's value."""
    flat = _flatten_inline(
        f"""
    package S
        model B parameter Integer n = 2; end B;
        model D extends B(n = 4); end D;
        model H replaceable B x; replaceable B y; Real q[x.n]; Real r[y.n]; end H;
        model M H h({redeclares}); end M;
    end S;""",
        "S.M",
    )
    assert set(flat.symbols) == {"h.x.n", "h.y.n", "h.q", "h.r"}
    assert flat.symbols["h.x.n"].value == x_size
    assert flat.symbols["h.y.n"].value == y_size
    assert flat.symbols["h.q"].dimensions[-1][0].value == x_size
    assert flat.symbols["h.r"].dimensions[-1][0].value == y_size


@pytest.mark.parametrize("prefix, replaceable", [("", False), ("replaceable", True)])
def test_redeclared_component_replaceable(prefix, replaceable):
    """A redeclared component is replaceable only if its redeclaration is (MLS 7.3)."""
    instance = tree.instantiate(
        parser.parse(
            f"""
    package S
        model B Real x; end B;
        model D extends B; end D;
        model H replaceable B b; end H;
        model M H h(redeclare {prefix} D b); end M;
    end S;"""
        ),
        "S.M",
    )
    component = instance.symbols["h"].type.symbols["b"]
    assert component.type.ast_ref.name == "D"
    assert component.replaceable == replaceable


EXTENDS_REDECLARED_CLASS = """
    package P
        package Lib
            replaceable model A parameter Real k = 1; end A;
            replaceable model C parameter Real c = 1; end C;
        end Lib;
        model B parameter Real k = 2; end B;
        model D parameter Real c = 2; end D;
        package L1 = Lib(redeclare replaceable model A = B, redeclare model C = D);
        package L2 extends Lib(redeclare model A = B); end L2;
        model M1 extends L1.C; end M1;
        model M2 extends L2.A; end M2;
        model M3 extends L1.A; end M3;
        model M4 extends L2.C; end M4;
    end P;"""


@pytest.mark.parametrize("name, symbol", [("M1", "c"), ("M2", "k")])
def test_extends_class_redeclared_as_not_replaceable(name, symbol):
    """A class redeclared without `replaceable` can be extended (MLS 7.1.4)."""
    flat = _flatten_inline(EXTENDS_REDECLARED_CLASS, f"P.{name}")
    assert list(flat.symbols) == [symbol]


@pytest.mark.parametrize("name", ["M3", "M4"])
def test_extends_class_still_replaceable(name):
    """A sibling's redeclaration does not make a replaceable class extendable (MLS 7.1.4)."""
    with pytest.raises(tree.ModelicaSemanticError, match="cannot be replaceable"):
        _flatten_inline(EXTENDS_REDECLARED_CLASS, f"P.{name}")


def test_redeclared_builtin_component():
    """Redeclared components of simple type keep their own value and type attributes."""
    flat = _flatten_inline(
        """
    package B
        type T1 = Real(unit = "K");
        type T2 = T1(min = 1);
        type T3 = Real(min = 2);
        model S replaceable Real x; replaceable T1 y = 2; replaceable T1 z = 3; T1 w = 4; end S;
        model M S s(redeclare T2 x = 8, redeclare T2 y, redeclare T3 z = 9); end M;
    end B;""",
        "B.M",
    )
    assert _values(flat) == {"s.x": 8, "s.y": 2, "s.z": 9, "s.w": 4}
    assert [flat.symbols[f"s.{name}"].min for name in "xyz"] == [1, 1, 2]


def test_redeclared_builtin_component_used_before_declaration():
    """A redeclared parameter named by an earlier declaration keeps its prefix (MLS 7.3)."""
    flat = _flatten_inline(
        """
    package S
        model H
            parameter Integer p = k; Real a[k]; replaceable parameter Integer k = 2;
        end H;
        model M H h(redeclare parameter Integer k = 5); end M;
    end S;""",
        "S.M",
    )
    assert flat.symbols["h.k"].prefixes == ["parameter"]
    assert flat.symbols["h.k"].value == 5
    assert not flat.equations


def test_redeclared_enumeration_component():
    """A component whose type is an alias of an enumeration is one symbol (MLS 4.5.1)."""
    flat = _flatten_inline(
        """
    package P
        type E = enumeration(a, b, c);
        type F = E;
        type G = F;
        model H replaceable parameter E e = E.b; parameter Real q = 3; end H;
        model M
            H h(redeclare parameter F e); H k(redeclare parameter G e = F.c);
            parameter F e = E.b;
        end M;
    end P;""",
        "P.M",
    )
    assert set(flat.symbols) == {"h.e", "h.q", "k.e", "k.q", "e"}
    for name, literal in {"h.e": "P.E.b", "k.e": "P.F.c", "e": "P.E.b"}.items():
        assert flat.symbols[name].prefixes == ["parameter"]
        assert flat.symbols[name].value.name == literal


def test_redeclared_enumeration_component_type_name():
    """The flat type name of a redeclared component is that of its replacement (MLS 7.3)."""
    ast_tree = parser.parse(
        """
    package P
        type E1 = enumeration(a, b);
        type E2 = enumeration(a, b, c);
        type F = E2;
        model H replaceable parameter E1 e = E1.a; end H;
        model M
            H h(redeclare parameter E2 e = E2.c); H k(redeclare parameter F e = E2.b); H d;
        end M;
    end P;"""
    )
    symbols = tree.flatten(ast_tree, "P.M").classes["P.M"].symbols
    type_names = {name: symbol.type.name for name, symbol in symbols.items()}
    assert type_names == {"h.e": "E2", "k.e": "F", "d.e": "E1"}


@pytest.mark.parametrize("medium, size", [("Air", 2), ("Moist", 3)])
def test_redeclared_component_dimension_uses_replacement_package(medium, size):
    """A dimension the replaced class inherits uses the replacement's package."""
    flat = _flatten_inline(
        f"""
    package V
        package PM
            constant Integer nS = 1;
        end PM;
        package Air extends PM(nS = 2); end Air;
        package Moist extends PM(nS = 3); end Moist;
        partial model Base replaceable package Medium = PM; Real X[Medium.nS]; end Base;
        partial model PartialVol extends Base; Real q; end PartialVol;
        model Vol extends PartialVol; equation q = Medium.nS; end Vol;
        model Kept
            replaceable package Medium = PM;
            replaceable PartialVol vol(redeclare package Medium = Medium);
        end Kept;
        model M Kept k(redeclare package Medium = {medium}, redeclare Vol vol); end M;
    end V;""",
        "V.M",
    )
    assert flat.symbols["k.vol.X"].dimensions[-1][0].value == size
    assert [n for n in flat.symbols if n.endswith("nS")] == ["k.vol.Medium.nS"]
    value = flat.symbols["k.vol.Medium.nS"].value
    assert getattr(value, "value", value) == size


@pytest.mark.parametrize("nested", ["record", "package"])
@pytest.mark.parametrize("inherited", [True, False])
def test_redeclared_component_nested_class_constant_not_default(nested, inherited):
    """A constant of a class nested in a replacement does not take an unmodified default."""
    declarations = f"""
        constant Integer n = 1;
        {nested} Loc constant Integer a = n + 1; end Loc;"""
    ast_tree = parser.parse(
        f"""
    package S
        partial model Base Real q; end Base;
        model Mid extends Base; {declarations if inherited else ""} end Mid;
        model Der
            extends Mid; {"" if inherited else declarations}
            Real x[Loc.a]; parameter Integer k = Loc.a;
        end Der;
        model H replaceable Base b; end H;
        model M H h3(redeclare Der b(n = 3)); H h4(redeclare Der b(n = 4)); end M;
    end S;"""
    )
    flat = tree.flatten(ast_tree, "S.M").classes["S.M"]
    for name, n in {"h3.b": 3, "h4.b": 4}.items():
        assert flat.symbols[f"{name}.n"].value.value == n
        # Symbolic or n + 1, never the 2 that the default n gives
        size = flat.symbols[f"{name}.x"].dimensions[-1][0]
        for value in (size, flat.symbols[f"{name}.k"].value):
            symbolic = getattr(value, "name", None) == f"{name}.Loc.a"
            assert symbolic or value.value == n + 1


@pytest.mark.parametrize(
    "redeclares, k, n",
    [
        ("redeclare F b", 6, 5),
        ("redeclare G b", 6, 5),
        ("redeclare L b", 6, 5),
    ],
)
def test_redeclared_component_declaration_modifiers(redeclares, k, n):
    """Declaration modifiers reach a replacement (MLS 7.3.2)."""
    flat = _flatten_inline(
        f"""
    package S
        model B parameter Real k = 1; parameter Integer n = 1; Real v[n]; end B;
        model D extends B; end D;
        model F extends B; end F;
        model G extends B(k = 20, n = 2); end G;
        model L parameter Real k = 30; parameter Integer n = 3; Real v[n]; end L;
        model H replaceable D b(k = 6, n = 5); end H;
        model M H h({redeclares}); end M;
    end S;""",
        "S.M",
    )
    assert flat.symbols["h.b.k"].value == k
    assert flat.symbols["h.b.n"].value == n
    assert flat.symbols["h.b.v"].dimensions[-1][0].value == n


def test_redeclared_package_declaration_modifiers():
    """Package modifiers reach a replacement (MLS 7.3.2)."""
    flat = _flatten_inline(
        """
    package S
        package PM constant Integer nS = 1; constant Integer nC = 1; end PM;
        package Two extends PM(nS = 2); end Two;
        package Three extends PM(nS = 3); end Three;
        model Inner
            replaceable package Medium = PM;
            Real x[Medium.nS];
        end Inner;
        model Wrap
            replaceable package Medium = Two(nS = 5);
            Inner c(redeclare package Medium = Medium);
            Real v[Medium.nS];
        end Wrap;
        model M Wrap w(redeclare package Medium = Three); end M;
    end S;""",
        "S.M",
    )
    assert flat.symbols["w.v"].dimensions[-1][0].value == 5
    assert flat.symbols["w.c.x"].dimensions[-1][0].value == 5


def test_redeclared_model_declaration_modifiers():
    """Short class modifiers reach a replacement (MLS 7.3.2)."""
    flat = _flatten_inline(
        """
    package S
        model B parameter Real k = 1; parameter Integer n = 1; Real v[n]; end B;
        model D extends B; end D;
        model G extends B(k = 20, n = 2); end G;
        model H replaceable model Q = D(k = 6, n = 5); Q q; end H;
        model M H h(redeclare model Q = G); end M;
    end S;""",
        "S.M",
    )
    assert flat.symbols["h.q.k"].value == 6
    assert flat.symbols["h.q.n"].value == 5
    assert flat.symbols["h.q.v"].dimensions[-1][0].value == 5


@pytest.mark.parametrize(
    "model, symbol, value",
    [
        ("Component", "c.r.k", "c.a * c.b"),
        ("ShortClass", "c.h.k", "c.a * c.b"),
        ("Subscript", "c.r.k", "c.v[2]"),
        ("Nested", "c.s.r.k", "c.a * c.b"),
    ],
)
def test_redeclare_modifier_resolves_in_modifier_scope(model, symbol, value):
    """A modifier inside a redeclare names elements of the enclosing class (MLS 7.2.4)."""
    flat = _flatten_inline(
        f"""
    package S
        model R0 parameter Real k = 0; end R0;
        model R extends R0; end R;
        model Base
            replaceable model H = R0; H h; replaceable R0 r; parameter Real a = 1;
            parameter Real b = 2; parameter Real v[2] = {{3, 4}};
        end Base;
        model Sub replaceable R0 r; end Sub;
        model Component extends Base(redeclare R r(k = a * b)); end Component;
        model ShortClass extends Base(redeclare model H = R(k = a * b)); end ShortClass;
        model Subscript extends Base(redeclare R r(k = v[2])); end Subscript;
        model Nested extends Base; Sub s(redeclare R r(k = a * b)); end Nested;
        model M {model} c; end M;
    end S;""",
        "S.M",
    )
    k = flat.symbols[symbol].value
    if isinstance(k, ast.Expression):
        assert f"{k.operands[0]} {k.operator} {k.operands[1]}" == value
    else:
        assert k.name == "c.v" and k.indices[-1][0].value == 2


if __name__ == "__main__":
    import pytest as _pytest

    _pytest.main([__file__])
