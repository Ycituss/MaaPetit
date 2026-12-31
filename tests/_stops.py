"""Where a stop could end, for ``test_layers.py``.

The player's stop is an exception, ``TaskStopped``, and by its parents a ``ValueError``: a handler that only means a number which
does not read catches it as well. It comes out of whatever looks at the game, acts in it or waits, and out of all that calls that.
So a handler is asked two things: can a stop come out of what stands in its ``try``, and does it pass it on, whatever else it does?

What a call leads to is followed by the names in the source, and through the annotations of what is handed in. Where those say
nothing only the name of the method is known: it counts when a method in the layers with that name can be stopped, unless a text
or a list has one of that name, too. What stands beside the layers has no game to look at.
"""

from __future__ import annotations

import ast
import builtins
from collections.abc import Callable, Iterator, Mapping
from typing import Protocol

from obsyc.agent.layers.l1 import BasicOps
from obsyc.agent.layers.task import Task
from obsyc.agent.task_control import TaskStopped

CATCH_IT = {kind.__name__ for kind in TaskStopped.__mro__} - {"object"}
OF_A_VALUE = {"ValueError"}  # often caught where nothing can be stopped, to read a number. Nobody catches the others for that.
# What L1 does that a stop ends. The rest says something, or reads a picture that is there already. ``RunAccount`` looks through a
# function that it was given.
WAITS = {name for kind in (BasicOps, Task) for name, what in vars(kind).items() if callable(what) and not name.startswith("_")
         } - {"is_current", "invalidate", "now", "log", "overlay", "diagnostic", "read"} | {"look_again"}
DATA = {name for kind in (str, bytes, dict, list, set, tuple, int, float) for name in dir(kind)}
IN_LAYERS = {"l1", "l2", "l3", "l4", "wiring"}
MADE = "__init__", "__iter__", "__next__", "__enter__", "__call__"  # who makes an object uses it, too
FUNCTIONS = ast.FunctionDef, ast.AsyncFunctionDef

type Place = tuple[str, str]  # the file, and the name in it: ``function`` or ``Class.method``
type Known = Mapping[str, ast.expr]  # what the source says of a name: its annotation, or the class it is made from


class Sources(Protocol):
    sources: Mapping[str, str]

    def file(self, module: str) -> str | None: ...
    def own(self, file: str) -> tuple[str, str]: ...


class Stops:
    """The packages of a tree, by what in them can be stopped."""

    def __init__(self, tree: Sources, parsed: Callable[[str], ast.Module], from_module: Callable[[ast.ImportFrom, str], str]):
        self._tree, self._parsed = tree, parsed
        self._from = {file: self._imported(file, from_module) for file in tree.sources if tree.own(file)[0]}
        self._here = {file: self._defined(file) for file in self._from}
        self._stopped, self._methods = self._spread()

    # ── what a name is ──────────────────────────────────────────────────
    def _imported(self, file: str, from_module: Callable[[ast.ImportFrom, str], str]) -> dict[str, Place]:
        """The names that a module has from another one of the program, a module itself with an empty name."""
        package = f"obsyc/agent/{file}".rpartition("/")[0].replace("/", ".")
        found: dict[str, Place] = {}
        for node in ast.walk(self._parsed(self._tree.sources[file])):
            for alias in node.names if isinstance(node, ast.ImportFrom) else ():
                module = from_module(node, package)
                if (whole := self._tree.file(f"{module}.{alias.name}")) is not None:
                    found[alias.asname or alias.name] = whole, ""
                elif (part := self._tree.file(module)) is not None:
                    found[alias.asname or alias.name] = part, alias.name
        return found

    def _defined(self, file: str) -> dict[str, ast.AST]:
        """What stands at the top of a module, with the methods, and what a name there was given."""
        found: dict[str, ast.AST] = {}
        for node in self._parsed(self._tree.sources[file]).body:
            if isinstance(node, (*FUNCTIONS, ast.ClassDef)):
                found[node.name] = node
            if isinstance(node, ast.ClassDef):
                found |= {f"{node.name}.{part.name}": part for part in node.body if isinstance(part, FUNCTIONS)}
            if isinstance(node, ast.Assign):
                found |= {target.id: node.value for target in node.targets if isinstance(target, ast.Name)}
        return found

    def _look_up(self, file: str, name: str) -> tuple[Place, ast.AST] | None:
        """What a dotted name means in a module. A method may be that of a class which the one named is made from."""
        if file not in self._here:
            return None
        first, _, rest = name.partition(".")
        if first in self._from[file]:
            where, there = self._from[file][first]
            return self._look_up(where, ".".join(filter(None, (there, rest)))) if there or rest else None
        if name in self._here[file]:
            return (file, name), self._here[file][name]
        kind = self._here[file].get(first)
        parents = kind.bases if isinstance(kind, ast.ClassDef) and rest else ()
        return next((found for parent in parents if (found := self._look_up(file, f"{ast.unparse(parent)}.{rest}")) is not None), None)

    def _attributes(self, file: str, own: str) -> dict[str, ast.expr]:
        """What the source says of ``self.name`` in a class: beside its name, or by what ``__init__`` was given for it."""
        found: dict[str, ast.expr] = {}
        kind = self._here[file].get(own)
        for line in kind.body if isinstance(kind, ast.ClassDef) else ():
            if isinstance(line, ast.AnnAssign):
                found[f"self.{ast.unparse(line.target)}"] = line.annotation
        begins = self._here[file].get(f"{own}.__init__")
        given = _said_of(begins) if isinstance(begins, FUNCTIONS) else {}
        for line in ast.walk(begins) if begins is not None else ():
            if isinstance(line, ast.AnnAssign):
                found[ast.unparse(line.target)] = line.annotation
            for target in line.targets if isinstance(line, ast.Assign) else ():
                both = isinstance(target, ast.Tuple) and isinstance(line.value, ast.Tuple)
                for one, value in zip(target.elts, line.value.elts) if both else [(target, line.value)]:
                    if (said := given.get(ast.unparse(value)) or (value.func if isinstance(value, ast.Call) else None)) is not None:
                        found[ast.unparse(one)] = said
        return found

    def _class_of(self, file: str, said: ast.expr | None) -> tuple[Place, ast.ClassDef] | bool | None:
        """The class of the packages that an annotation names. False for a kind of data, None when nobody can say."""
        while isinstance(said, (ast.Subscript, ast.BinOp)):  # ``Walk[Row]``, ``Page | None``
            said = said.value if isinstance(said, ast.Subscript) else said.left
        name = said.value if isinstance(said, ast.Constant) and isinstance(said.value, str) else ast.unparse(said) if said is not None else ""
        found = self._look_up(file, name) if name else None
        if found is not None and isinstance(found[1], ast.ClassDef):
            return found[0], found[1]
        return False if name in vars(builtins) or name in ("Path", "Mapping", "Sequence", "Iterable") else None

    # ── what can be stopped ─────────────────────────────────────────────
    def _leads_to(self, file: str, node: ast.AST, own: str, known: Known) -> Iterator[Place | str]:
        """What these lines call, or hand on to be called, in the class ``own``: a place in the packages, or the bare name of a
        method, with a dot before it when it certainly is one of ours."""
        for part in ast.walk(node):
            if isinstance(part, ast.Raise) and part.exc is not None and "TaskStopped" in ast.unparse(part.exc):
                yield "wait"
            if isinstance(part, ast.Call) and not (isinstance(part.func, ast.Name) and part.func.id in vars(builtins)):
                yield from (one.attr for one in (*part.args, *(word.value for word in part.keywords)) if isinstance(one, ast.Attribute) and one.attr in WAITS)
            called = part.func if isinstance(part, ast.Call) else part
            if not isinstance(called, (ast.Name, ast.Attribute)) or not isinstance(part, ast.Call) and isinstance(part, ast.Name):
                continue
            name = ast.unparse(called)
            found = self._look_up(file, f"{own}.{name.removeprefix('self.')}" if own and name.startswith("self.") else name)
            kind = self._class_of(file, known.get(ast.unparse(called.value))) if found is None and isinstance(called, ast.Attribute) else None
            if isinstance(kind, tuple) and isinstance(called, ast.Attribute):
                found = self._look_up(kind[0][0], f"{kind[0][1]}.{called.attr}")
                if found is not None and _says_nothing(found[1]):  # each that is made from it does it its own way
                    yield f".{called.attr}"
                    continue
            if found is not None and isinstance(found[1], ast.ClassDef):
                yield from (made[0] for one in MADE if (made := self._look_up(found[0][0], f"{found[0][1]}.{one}")) is not None)
            elif found is not None and isinstance(found[1], FUNCTIONS):
                if isinstance(part, ast.Call) or any("property" in ast.unparse(one) for one in found[1].decorator_list):
                    yield found[0]
            elif isinstance(part, ast.Call) and isinstance(called, ast.Attribute) and kind is not False:
                yield called.attr

    def _spread(self) -> tuple[set[Place], set[str]]:
        """Every function that a stop can come out of, from the one that waits to all that call it, and the names of methods."""
        calls = {}
        for file, here in self._here.items():
            for name, node in here.items() if self._tree.own(file)[1] in IN_LAYERS else ():
                if isinstance(node, FUNCTIONS):
                    own = name.rpartition(".")[0]
                    calls[file, name] = [*self._leads_to(file, node, own, self._attributes(file, own) | _said_of(node))]
        stopped: set[Place] = set()
        methods = WAITS | {f".{name}" for name in WAITS}
        while more := {place for place, made in calls.items() if place not in stopped and any(one in stopped or one in methods for one in made)}:
            stopped |= more
            ends = {name.rpartition(".")[2] for _, name in more if "." in name}
            methods |= ends - DATA | {f".{name}" for name in ends}
        return stopped, methods

    def _can_stop(self, file: str, body: list[ast.stmt], own: str, known: Known) -> bool:
        return any(one in self._stopped or one in self._methods for line in body for one in self._leads_to(file, line, own, known))

    # ── what catches it ─────────────────────────────────────────────────
    def _kinds(self, file: str, kind: ast.expr | None) -> Iterator[str]:
        """The classes that a handler names, also by one name for several."""
        if kind is None:
            yield "BaseException"
        elif isinstance(kind, ast.Starred):
            yield from self._kinds(file, kind.value)
        elif isinstance(kind, (ast.Tuple, ast.List)):
            for one in kind.elts:
                yield from self._kinds(file, one)
        elif (found := self._look_up(file, ast.unparse(kind))) is not None and isinstance(found[1], ast.expr):
            yield from self._kinds(found[0][0], found[1])
        else:
            yield ast.unparse(kind).split(".")[-1]

    def lost(self, file: str) -> list[int]:
        """The lines of a module where a stop would end, and the task go on or call it a failure: a handler or ``suppress``, a
        ``finally`` that leaves the function or its loop, and ``time.sleep``, which hears of no stop."""
        return sorted(set(self._lost_in(file, self._parsed(self._tree.sources[file]), "", {})))

    def _lost_in(self, file: str, node: ast.AST, own: str, known: Known) -> Iterator[int]:
        if isinstance(node, ast.ClassDef):
            own, known = node.name, self._attributes(file, node.name)
        if isinstance(node, FUNCTIONS):
            known = {**known, **_said_of(node)}
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "time.sleep":
            yield node.lineno
        if isinstance(node, (ast.Try, ast.TryStar)):
            for handler in node.handlers:
                if self._caught(file, handler.type, node.body, own, known):
                    if not _passes_on(handler.body, handler.name):
                        yield handler.lineno
                    break  # what comes after it sees no stop
            yield from (line.lineno for part in node.finalbody for line in _leaves(part))
        for item in node.items if isinstance(node, ast.With) else ():
            call = item.context_expr
            if isinstance(call, ast.Call) and ast.unparse(call.func).split(".")[-1] == "suppress":
                if self._caught(file, ast.Tuple(call.args), node.body, own, known):
                    yield node.lineno
        for child in ast.iter_child_nodes(node):
            yield from self._lost_in(file, child, own, known)

    def _caught(self, file: str, kind: ast.expr | None, body: list[ast.stmt], own: str, known: Known) -> bool:
        """Whether a stop would be caught here."""
        caught = {*self._kinds(file, kind)} & CATCH_IT
        return bool(caught - OF_A_VALUE) or bool(caught) and self._can_stop(file, body, own, known)


def _said_of(function: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, ast.expr]:
    """What the source says of the names in a function: of its arguments beside them, and of what is made or opened here."""
    given = function.args
    found = {one.arg: one.annotation for one in (*given.posonlyargs, *given.args, *given.kwonlyargs) if one.annotation is not None}
    for line in ast.walk(function):
        if isinstance(line, ast.Assign) and isinstance(line.value, ast.Call):
            found |= {target.id: line.value.func for target in line.targets if isinstance(target, ast.Name)}
        if isinstance(line, ast.withitem) and isinstance(line.optional_vars, ast.Name) and ast.unparse(line.context_expr).partition("(")[0].endswith("open"):
            found[line.optional_vars.id] = ast.Name("Path")
    return found


def _says_nothing(function: ast.AST) -> bool:
    """A method that only says what one of this kind has to do."""
    return isinstance(function, FUNCTIONS) and all(isinstance(line, ast.Expr) and isinstance(line.value, ast.Constant) for line in function.body)


def _passes_on(body: list[ast.stmt], name: str | None) -> bool:
    """Whether every way through a handler raises the stop again. To make a failure of it is to lose it."""
    for line in body:
        if isinstance(line, ast.Raise):
            return _is_it(line, name)
        if isinstance(line, ast.If) and ast.unparse(line.test).startswith("isinstance(") and "TaskStopped" in ast.unparse(line.test):
            return _passes_on(line.body, name)
        if isinstance(line, ast.If) and _passes_on(line.body, name) and _passes_on(line.orelse, name):
            return True
        if isinstance(line, ast.Try) and _passes_on(line.finalbody, name):
            return True
        if any(_leaves(line)) or any(isinstance(one, ast.Raise) and not _is_it(one, name) for one in _of(line)):
            return False  # on one way at least
    return False


def _is_it(line: ast.Raise, name: str | None) -> bool:
    return line.exc is None or ast.unparse(line.exc) == name or ast.unparse(line.exc).partition("(")[0].endswith("TaskStopped")


def _of(node: ast.AST) -> Iterator[ast.AST]:
    """All that runs as part of it: not what is only defined there."""
    yield node
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (*FUNCTIONS, ast.Lambda, ast.ClassDef)):
            yield from _of(child)


def _leaves(node: ast.AST, loop: bool = False) -> Iterator[ast.stmt]:
    """The statements that leave a ``finally`` or a handler, and forget with it what was raised."""
    if isinstance(node, ast.Return) or isinstance(node, (ast.Break, ast.Continue)) and not loop:
        yield node
    if not isinstance(node, (*FUNCTIONS, ast.Lambda, ast.ClassDef)):
        for child in ast.iter_child_nodes(node):
            yield from _leaves(child, loop or isinstance(node, (ast.For, ast.While)))
