package NamedArguments
  function f
    input Real x;
    input Real y = 2 * x;
    input Real z = 3;
    output Real r;
  algorithm
    r := x + 10 * y + 100 * z;
  end f;

  function smooth_switch = f(z = 4);

  partial function Base
    input Real a;
  end Base;

  function inherited
    extends Base;
    input Real b = a + 1;
    output Real r;
  algorithm
    r := a + 10 * b;
  end inherited;

  function arrayDefault
    input Real v[:];
    input Integer n = size(v, 1);
    output Real r;
  algorithm
    r := n;
  end arrayDefault;

  function second
    input Real v[:];
    input Real w = v[2];
    output Real r;
  algorithm
    r := w;
  end second;

  function callsNamed
    input Real u;
    output Real r;
  algorithm
    r := f(z = 0, x = u);
  end callsNamed;

  class Table
    extends ExternalObject;
    function constructor
      input String fileName = "";
      input String tableName;
      output Table table;
      external "C" table = openTable(fileName, tableName);
    end constructor;
    function destructor
      input Table table;
      external "C" closeTable(table);
    end destructor;
  end Table;

  model Constructor
    parameter Table t = Table(tableName = "a");
  end Constructor;

  model M
    input Real u;
    Real named = f(y = 1, x = u);
    Real mixed = f(u, z = 5);
    Real positional = f(u);
    Real defaultOfInput = f(x = u, z = 6);
    Real alias = smooth_switch(u, y = 7);
    Real inheritedInput = inherited(b = 8, a = u);
    Real arrayInput = arrayDefault(v = {1, 2, 3});
    Real inFunction = callsNamed(u);
    parameter Real p[2] = {4, 5};
    Real indexedArray = second({4, 5});
    Real indexedComponent = second(v = p);
  end M;

  model EnclosingDefault
    parameter Real k = 2;
    replaceable function scaled = f(z = k);
    Real r = scaled(y = 1, x = 3);
  end EnclosingDefault;

  model UnknownName
    Real r = f(1, w = 2);
  end UnknownName;

  model TwiceFilled
    Real r = f(1, x = 2);
  end TwiceFilled;

  model MissingInput
    Real r = f(y = 2);
  end MissingInput;

  model TooManyPositional
    Real r = f(1, 2, 3, 4);
  end TooManyPositional;
end NamedArguments;
