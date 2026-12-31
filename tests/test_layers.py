"""What may use what in the agent's packages on the layered framework (``obsyc.agent.layers``), and where a new module goes.

Every rule says what is wrong and what to do instead. None of them knows a feature by name: a new package is let in as it is
and held to the same rules (``test_a_new_feature_is_let_in_and_held_to_the_same_rules``).

- A rule that stops somebody (``STOPS``) has in ``PAIRS`` a mistake that does harm, which it refuses, and another honest way to
  write the same, which it lets pass. One that cannot tell the two apart only advises (``ADVISES``): what goes by the name of a
  file, or by a word that may be there for another reason. Its line is reported (``_report.py``), and nothing fails.
- What is found in a module outside the packages is only reported as well: there somebody may know nothing of them. To refuse that is
  for the maintainers to decide, once nothing of the packages stands outside any more: then ``test_the_program_keeps_the_rule``
  refuses all that ``STOPS`` finds.

What they hold:

- ``layers`` has what is general: how to look, click, turn pages and run a task. Take every name of the game out, and it still
  makes sense. ``shared`` has what is the same in every place of the game: its items, the account, the pictures that show in
  more than one. Every task of the agent may use them, in a package or not: one with a ``Runtime`` of its own puts
  ``RuntimeOps`` over it.
- A feature is about one place and a package of its own, with its layers (``l2``, ``l3``, ``l4``, ``wiring``) beside its data,
  records and recognition. Its layers are its own. Names use the words of the glossary.
- A place where much is done is cut into parts, a folder for each thing (``cooking/slots``), with layers of their own. The parts
  lean one way: what puts several of them together belongs to the one that starts it. Two that do the same thing, each in its
  own way, do not lean on each other at all, nor does a third one (``SIDE_BY_SIDE``).
- A click that uses something up goes out in one place alone, which knows what may be gone when the task ends there (``SPENDS``).
- There is one direction: a feature uses ``shared``, and ``shared`` uses ``layers``. Neither uses what is above it, and features
  do not use each other: what two places need goes below them. A module outside the packages is no way around it: what it loads
  counts as used by whoever imports it (``Tree.reaches``).
- In a package a layer uses only itself and the one directly below, and none uses ``wiring``. What stands beside the layers
  uses none: a picture, or a record, is enough to ask it. ``main`` imports the wiring entries.
- ``l2`` looks at the game, through L1. What only says what a picture shows stands beside the layers.
- In a package the L1 adapter is constructed by ``wiring`` alone, and so is what else a task has one of (``ONE_OF``). It is not
  re-exported from the L1 package. Nothing above L1 imports ``Runtime``, and importing L2 and L3 does not load it through another
  module either.
- The packages and their tests never reach the old cooking modules, not even through a shared module, and those take nothing
  new from the layers: so they can be deleted as they are.
- No layer opens a picture file: that is done beside the layers, once per process.
- A stop is never lost: no layer sleeps outside L1's ``wait``, or catches a stop, by whatever name, and goes on (``_stops.py``).
- A run is about one account: whose game it is, and what is known of them, hangs on one ``RunAccount``.
- What is kept for the player is found in one place, and written under its lock alone.
- What one module decides for all is not decided again in another, as far as the code shows it: by what nobody who decides it himself
  gets around (``KEPT``, ``OWNERS``). The guide has all the owners (``docs/zh-cn/develop/layered-framework.md``, 要改这件事，去哪里);
  most of them only a reviewer can hold to.

The type check (``ty check``) holds more, wherever such code stands (``test_layers_types.py``).
"""

from __future__ import annotations

import ast
from collections import deque
from collections.abc import Sequence, Callable, Iterator, Mapping
from functools import cache, cached_property
import re
import subprocess
import sys
from typing import NamedTuple

import pytest

from tests._packages import AGENT, FEATURES, ROOT, modules
from tests._report import report
from tests._stops import Stops

LAYERS = ("l1", "l2", "l3", "l4")
PRIVATE = (*LAYERS, "wiring", "whole")  # a package imported as a whole: any layer can be reached through it
# What ``layers`` has above ``l1``. A module gets in here when every feature can need it and it knows none.
FRAMEWORK = {"task", "closed_loop", "paging", "cards", "checkpoint", "coverage", "failure", "task_params", "task_report"}
# A module lying about in ``agent`` or ``agent/action`` that starts with such a word belongs to the feature. Only for features
# that have all of theirs together; one that is not here is not looked for.
WORDS = {"cooking": {"cook", "cooking", "cuisine", "dish", "ingredient", "recipe"}, "album": {"album"},
         "backpack": {"backpack", "bag"}, "crafting": {"craft", "crafting"}, "neighbors": {"neighbor", "neighbors"}}
# These stand outside the packages all the same.
OUTSIDE = {"recipe_hint_window": "the overlay window of every task"}
# Words that the glossary (docs/zh-cn/develop/layered-framework.md) has another one for.
RETIRED = {"cuisine": "cooking", "bag": "backpack", "unlock": "explore", "tier": "quality or proficiency"}
A = "obsyc.agent."
ADAPTER = f"{A}layers.l1.runtime_adapter"
RUNTIME = f"{A}daily.runtime"
# What L1 sends inputs with.
INPUT = {RUNTIME, f"{A}navigation.controller", f"{A}mouse_guard"}
# The program itself, on which every task hangs. What these load is no way from one place of the game to another.
EVERYBODY = {"registration.py", "daily/runtime.py"}
# What L1 cannot do yet, so that a task that needs it stays in ``action``: walk, eat, hold a key down, run in the background.
BEYOND_L1 = (f"{A}navigation.", f"{A}stamina"), {"hold_key", "pressed_keys", "allow_background"}

# The stable edition's cooking modules, which the refactored tasks replace (``recipe_hint`` and
# ``recipe_survey`` stay for the hint overlay until that is retired). ``cooking.vision``, ``cooking.after_start``
# and ``recipe_hint_window`` are not among them: the layers and the resident assist use them too.
OLD_COOKING = {A + name for name in ("action.recipe_explore", "action.recipe_hint", "recipe_history",
                                     "recipe_inventory", "recipe_result", "recipe_survey", "recipe_vision")}
OLD_TESTS = {"tests.test_cooking_overlay_locale", "tests.test_recipe_hint"}


# Functions where a stop may end, and why.
STOP_ENDS_HERE = {
    "layers/l4/task_report.py _stopped": "asks whether a stop broke the connection, over that connection",
}
OPENERS = {"np.load", "numpy.load", "cv2.imread", "IngredientAtlas"}  # they open a picture file, or build the atlas from one


# ── the modules ─────────────────────────────────────────────────────────
@cache
def _parsed(source: str) -> ast.Module:
    return ast.parse(source)


# Each rule is asked of many trees that differ in a file or two. So what the text of a module alone says is worked out once.
@cache
def _import_lines(source: str, loaded: bool) -> list[ast.Import | ast.ImportFrom]:
    """``loaded``: without those that only a type hint needs."""
    for_types = {id(part) for node in ast.walk(_parsed(source)) if loaded and isinstance(node, ast.If) and ast.unparse(node.test).endswith("TYPE_CHECKING")
                 for line in node.body for part in ast.walk(line)}
    return [node for node in ast.walk(_parsed(source)) if isinstance(node, (ast.Import, ast.ImportFrom)) and id(node) not in for_types]


class Tree:
    """The modules of the program: the source of each file. One of the agent is named from ``agent`` on
    (``cooking/stove/l2/stove.py``), any other from ``src`` on (``obsyc/mcp/server.py``)."""

    def __init__(self, sources: Mapping[str, str]):
        self.sources = sources
        self._imports: dict[tuple[str, bool], set[str]] = {}
        self._reached: dict[str, dict[str, tuple[str, ...]]] = {}

    def adding(self, files: Mapping[str, str]) -> Tree:
        return Tree({**self.sources, **files})

    @cached_property
    def features(self) -> tuple[str, ...]:
        return tuple(sorted({file.split("/")[0] for file in self.sources if file.split("/")[1:2] == ["wiring"]}))

    @property
    def packages(self) -> tuple[str, ...]:
        return "layers", "shared", *self.features

    def file(self, module: str) -> str | None:
        base = module.replace(".", "/").removeprefix("obsyc/agent/")
        return next((file for file in (f"{base}.py", f"{base}/__init__.py") if file in self.sources), None)

    def show(self, module: str) -> str:
        """A module as the messages name it."""
        return self.file(module) or module

    def imports(self, file: str, *, loaded: bool = False) -> set[str]:
        """The modules that a file imports. ``loaded``: without those that only a type hint needs, and that never come along."""
        if (file, loaded) not in self._imports:
            package = (file if file.startswith("obsyc/") else f"obsyc/agent/{file}").rpartition("/")[0].replace("/", ".")
            self._imports[file, loaded] = self.modules(self.sources[file], package, loaded=loaded)
        return self._imports[file, loaded]

    def reaches(self, file: str) -> dict[str, tuple[str, ...]]:
        """The modules that a file of a package gets hold of, each with the shortest way to it: those it imports, and those that a
        module outside the packages brings along."""
        if file not in self._reached:
            found = self._reached[file] = {name: (file, self.show(name)) for name in sorted(self.imports(file))}
            ways = deque(found[name] for name in sorted(self.imports(file, loaded=True)))
            while ways:
                way = ways.popleft()
                if way[-1] in self.sources and way[-1] not in EVERYBODY and not self.own(way[-1])[0]:
                    more = {name: (*way, self.show(name)) for name in sorted(self.imports(way[-1], loaded=True)) if name not in found}
                    found.update(more)
                    ways.extend(more.values())
        return self._reached[file]

    def uses(self, file: str, name: str) -> str:
        """How the messages say it, with the way when the file does not import it itself."""
        way = self.reaches(file)[name]
        return f"{file} uses {way[-1]}" + (f" ({' → '.join(way)})" if len(way) > 2 else "")

    def modules(self, source: str, package: str, *, loaded: bool = False) -> set[str]:
        """The modules that a module of ``package`` imports: ``from a import b`` gives ``a.b`` when that is a module,
        else ``a``."""
        names: set[str] = set()
        for node in _import_lines(source, loaded):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            else:
                module = _from_module(node, package)
                names.update(name if self.file(name := f"{module}.{alias.name}") else module for alias in node.names)
        return names

    def part(self, module: str) -> tuple[str, str]:
        """(package, layer or module of its own) for a module of the packages, else two empty texts."""
        parts = module.removeprefix(A).split(".")
        if module.startswith(A) and parts[0] in self.packages:
            return parts[0], _where(parts[1:])
        return "", ""

    def own(self, file: str) -> tuple[str, str]:
        """The same for a file."""
        package, _, rest = file.partition("/")
        return (package, _where(rest.removesuffix(".py").split("/"))) if package in self.packages and rest else ("", "")

    def thing(self, module: str) -> str | None:
        """The part of a place that a module or a file belongs to (``cooking/slots``)."""
        parts = module.removeprefix(A).removesuffix(".py").replace("/", ".").split(".")
        return "/".join(parts[:2]) if parts[0] in self.features and len(parts) > 2 and parts[2] in LAYERS else None

    def files(self, *parts: str) -> Iterator[str]:
        """The files in these layers, or in all layers and the wiring, of every package."""
        return (file for file in self.sources if self.own(file)[1] in (parts or (*LAYERS, "wiring")))


def _where(rest: Sequence[str]) -> str:
    """Where in its package a module is: in a layer, of the package or of a part of it (``slots/l3``), or beside them."""
    return "whole" if not rest else rest[1] if len(rest) > 1 and rest[1] in LAYERS else rest[0]


def _from_module(node: ast.ImportFrom, package: str) -> str:
    base = package.split(".")[: len(package.split(".")) - node.level + 1] if node.level else []
    return ".".join([*base, *([node.module] if node.module else [])])


# ── the rules: what is wrong with a tree, a line for each ───────────────
def new_modules_go_to_their_package(tree: Tree) -> list[str]:
    """Of a module in the wrong place this sees one put into ``layers`` or lying about in ``agent`` and ``agent/action``."""
    users: dict[str, set[str]] = {}  # of a module lying about: the first part of the path of all that import it
    for file in tree.sources:
        for name in tree.imports(file):
            users.setdefault(name, set()).add(file.split("/")[0])
    found = []
    for file in tree.sources:
        folder, _, name = file.removesuffix(".py").rpartition("/")
        if folder.startswith("layers") and folder != "layers/l1" and name not in {"__init__", *FRAMEWORK}:
            layer = folder.removeprefix("layers").strip("/") or "its layer"
            found.append(f"{file}: the layers of a feature are in its own package, like cooking/{layer}/, and another place of the game gets a "
                         "new one. Can every feature need it, and does it know none? Then name it in FRAMEWORK.")
        module = A + file.removesuffix(".py").replace("/", ".")
        if folder not in ("", "action") or file.removesuffix(".py") in OUTSIDE or module in OLD_COOKING:
            continue
        feature = next((feature for feature, words in WORDS.items() if name.split("_")[0] in words), None)
        ours = users.get(module, set())
        if feature and folder == "action" and _needs_more_than_l1(tree, file):
            continue
        if feature:
            found.append(f"{file} goes to {feature}/, or to shared/ when it is the same in every place of the game. Only a task that has to walk, hold a "
                         "key down, eat, or run in the background stays in action/, until L1 can do that.")
        elif ours and ours <= set(tree.packages):
            found.append(f"{file}: only {', '.join(sorted(ours))} uses it. What is about one place of the game goes to its package, "
                         "what is the same in all of them to shared/, and how to look, click or run a task to layers/.")
    return found


def _needs_more_than_l1(tree: Tree, file: str) -> bool:
    modules, names = BEYOND_L1
    said = {node.arg if isinstance(node, ast.keyword) else node.attr for node in ast.walk(_parsed(tree.sources[file]))
            if isinstance(node, (ast.keyword, ast.Attribute))}
    return bool(said & names) or any(name.startswith(modules) for name in tree.imports(file))


def names_use_the_words_of_the_glossary(tree: Tree) -> list[str]:
    return [f"{file}: say {RETIRED[word]}, not {word}" for file in tree.sources if tree.own(file)[0]
            for word in file.rpartition("/")[2].removesuffix(".py").split("_") if word in RETIRED]


def packages_go_one_way(tree: Tree) -> list[str]:
    """From a feature to ``shared`` and from there to ``layers``: never back, and never to another feature."""
    below = ("What both need goes below them: to shared/ when it is about the game's items, the account or a picture that shows in more than one "
             "place (shared/l2/ when it takes a look or a click), to layers/ when it is how to look, click, turn pages or run a task. Move it there "
             "first, in a pull request of its own that changes nothing else.")
    found = []
    for file in tree.sources:
        package, _ = tree.own(file)
        for name in sorted(tree.reaches(file)) if package else ():
            other, _ = tree.part(name)
            if other in tree.features and other != package:
                found.append(f"{tree.uses(file, name)}: features do not use each other. {below}" if package in tree.features
                             else f"{tree.uses(file, name)}: {package}/ is below the features and knows none of them.")
            elif package == "layers" and other == "shared":
                found.append(f"{tree.uses(file, name)}: layers/ is at the bottom and knows nothing of the game: take every name of the game out, "
                             "and it still makes sense. What it has to know it takes as an argument, or the part that knows the game goes to shared/.")
    return found


def the_parts_of_a_place_lean_one_way(tree: Tree) -> list[str]:
    leans: dict[str, dict[str, str]] = {}
    for file in sorted(tree.sources):
        for name in sorted(tree.imports(file)) if (own := tree.thing(file)) else ():
            if name.startswith(A) and (other := tree.thing(name)) and other != own:
                leans.setdefault(own, {}).setdefault(other, f"{file} uses {tree.show(name)}")

    def reached(part: str) -> set[str]:
        found, ways = set(), deque([part])
        while ways:
            more = leans.get(ways.popleft(), {}).keys() - found
            found |= more
            ways.extend(more)
        return found

    return [f"{use}: {part} and {other} lean on each other, so neither can be read, or changed, alone. What both need goes to the one below, "
            "and what puts them together to the part that starts it." for part, uses in sorted(leans.items()) for other, use in sorted(uses.items())
            if part in reached(other)]


def a_layer_uses_only_the_next_one_below(tree: Tree) -> list[str]:
    found = []
    for file in tree.files(*LAYERS):
        own = tree.own(file)[1]
        below = LAYERS[max(0, LAYERS.index(own) - 1)]
        ask = (f"Ask {below} for it, and let that one ask further down. A stop, the time, the log and the account are in the task that {below} "
               "hands on (layers/task.py).")
        told = (f"What is above {own} knows why, and hands down what {own} has to go by, as an argument that it can ask (cooking/stock/allowance.py: "
                "whether something may be used, and never for what reason not).")
        found += [f"{tree.uses(file, name)}: a layer uses only itself and the one below it, here {below}. {told if other in LAYERS[LAYERS.index(own):] else ask}"
                  for name in sorted(tree.reaches(file)) if (other := tree.part(name)[1]) in PRIVATE and other not in (own, below)]
    return found


def what_stands_beside_the_layers_uses_none(tree: Tree) -> list[str]:
    """Data, records and recognition."""
    return [f"{tree.uses(file, name)}: what stands beside the layers says what is known or what a picture shows, and uses no layer. Take "
            "what it needs as an argument, or put it into the layer." for file in tree.sources if tree.own(file)[0] and tree.own(file)[1] not in PRIVATE
            for name in sorted(tree.reaches(file)) if tree.part(name)[1] in PRIVATE or name == RUNTIME]


def the_layers_of_a_place_are_its_own(tree: Tree) -> list[str]:
    return [f"{file} uses {tree.show(name)}: the layers of a place are its own. What every task may use is in layers/ and shared/, over "
            "RuntimeOps(runtime) of layers/l1/runtime_adapter.py. What this needs of that place moves down to shared/l2/ first."
            for file in tree.sources if not tree.own(file)[0] and file != "main.py"
            for name in sorted(tree.imports(file)) if tree.part(name)[0] in tree.features and tree.part(name)[1] in PRIVATE]


def the_old_cooking_tasks_take_nothing_new(tree: Tree) -> list[str]:
    return [f"{file} uses {tree.show(name)}: this module is deleted as it is once the refactored cooking tasks have replaced it, so nothing new "
            "goes into it." for file in sorted({tree.show(name) for name in OLD_COOKING} & tree.sources.keys())
            for name in sorted(tree.imports(file)) if tree.part(name)[0] == "layers" or tree.part(name)[0] == "shared" and tree.part(name)[1] in PRIVATE]


def main_imports_the_wiring_entries_only(tree: Tree) -> list[str]:
    return [f"main.py imports {tree.show(name)}: of a feature it imports the modules in wiring/, which register its tasks."
            for name in sorted(tree.imports("main.py")) if tree.part(name)[0] and (tree.part(name)[1], name.count(".")) != ("wiring", 4)]


def the_second_layer_looks_at_the_game(tree: Tree) -> list[str]:
    return [f"{file} never goes through L1 (layers/l1). What only says what a picture shows stands beside the layers, like cooking/vision/."
            for file in tree.files("l2") if not file.endswith("__init__.py")
            and not any(name.startswith(f"{A}layers.l1") for name in tree.imports(file))]


def only_wiring_constructs_the_l1_adapter(tree: Tree) -> list[str]:
    may = {f"{ADAPTER.removeprefix(A).replace('.', '/')}.py", *tree.files("wiring")}
    return [f"{file} imports the L1 adapter: in a package only wiring/ constructs it, once per callback, and every part of the task shares it. An L2 "
            "object takes BasicOps as an argument." for file in tree.sources if tree.own(file)[0] and file not in may and ADAPTER in tree.imports(file)]


# What a task has one of besides the adapter, so that every part of it knows what another one saw: the class, and who may make one by himself.
ONE_OF = {"CookingPages": frozenset({"cooking/ingredients/l2/ingredient_list.py"})}  # its own when it is alone


def what_a_task_has_one_of_is_made_by_the_wiring(tree: Tree) -> list[str]:
    return [f"{file} makes a {name} of its own: what it sees is not known to the other parts of the task, nor to it what they see. There is one, "
            "which wiring/ makes and hands to all of them: take it as an argument." for name, may in ONE_OF.items()
            for file in tree.files(*LAYERS) if file not in may and calls(name)(tree, file)]


def nothing_above_l1_asks_the_runtime(tree: Tree) -> list[str]:
    # What a wiring module does while it assembles a task is checked by ``test_layers_wiring``.
    return [f"{file} imports {tree.show(name)}: above L1 a task looks and clicks through BasicOps (layers/l1/ops.py), which knows whether a picture still "
            "holds. One that has to walk, hold a key down, eat, or run in the background goes to action/, until L1 can do that."
            for file in tree.files("l2", "l3", "l4", "wiring") for name in sorted(tree.imports(file))
            if name in INPUT or name.startswith(BEYOND_L1[0]) and name != f"{A}navigation.models"]


def no_package_uses_the_old_tasks(tree: Tree) -> list[str]:
    return [f"{tree.uses(file, name)}: the packages take nothing from action/. What both need goes to shared/."
            for file in tree.sources if tree.own(file)[0] for name in sorted(tree.reaches(file)) if name.startswith(f"{A}action")]


def no_layer_opens_a_picture_file(tree: Tree) -> list[str]:
    """One opened per construction is read again for every callback, and its arrays could be changed under another task."""
    return [f"{file}:{node.lineno} opens a picture file: that is done beside the layers, once per process and read-only, like in shared/item_icons.py. "
            "The wiring hands the pictures on." for file in tree.files() for node in ast.walk(_parsed(tree.sources[file])) if isinstance(node, ast.Call)
            and (ast.unparse(node.func) in OPENERS or ast.unparse(node.func).endswith(".IngredientAtlas"))]


def _stops_end_in(tree: Tree) -> dict[str, int]:
    """Where a stop is lost, as ``STOP_ENDS_HERE`` names it, and the line."""
    found, stops = {}, Stops(tree, _parsed, _from_module)
    for file in tree.files():
        functions = [node for node in ast.walk(_parsed(tree.sources[file])) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for line in stops.lost(file):
            inner = max((node for node in functions if node.lineno <= line <= (node.end_lineno or line)), key=lambda node: node.lineno, default=None)
            found[f"{file} {inner.name if inner else line}"] = line
    return found


def no_layer_loses_a_stop(tree: Tree) -> list[str]:
    return [f"{where} (line {line}): a stop ends here, and the task would go on or call it a failure. A stop is a ValueError by its parents: let it "
            "through first (except TaskStopped: raise), or read the value that may be wrong in a try of its own. And wait with wait(), which a stop "
            "ends, not with time.sleep()." for where, line in _stops_end_in(tree).items() if where not in STOP_ENDS_HERE]


# ── what one place decides ──────────────────────────────────────────────
type Does = Callable[[Tree, str], bool]


def by_its_text(says: Callable[[str], bool]) -> Does:
    known = cache(says)
    return lambda tree, file: known(tree.sources[file])


@cache
def _nodes(source: str) -> list[ast.AST]:
    """All of a module but its docstrings."""
    nodes = list(ast.walk(_parsed(source)))
    docs = {id(node.body[0].value) for node in nodes if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
            and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    return [node for node in nodes if id(node) not in docs]


def _text(node: ast.AST | None) -> str:
    """What a text says, and an f-string but for the parts that are filled in."""
    if isinstance(node, ast.JoinedStr):
        return "".join(map(_text, node.values))
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _called(node: ast.Call) -> str:
    return node.func.attr if isinstance(node.func, ast.Attribute) else ast.unparse(node.func)


def imports(*names: str) -> Does:
    return lambda tree, file: not tree.imports(file).isdisjoint(names)


def calls(*functions: str) -> Does:
    return by_its_text(lambda source: any(isinstance(node, ast.Call) and _called(node) in functions for node in _nodes(source)))


def names(text: str) -> Does:
    return by_its_text(lambda source: any(_text(node).startswith(text) for node in _nodes(source)))


PATHS = {"Path", "joinpath", "join", "open", "read_json", "write_json"}


def opens_below(folder: str) -> Does:
    """Puts a path together with it, or opens one."""
    def does(source: str) -> bool:
        pieces = [piece for node in _nodes(source)
                  for piece in ([node.left, node.right] if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                                else node.args if isinstance(node, ast.Call) and _called(node) in PATHS else ())]
        return any(folder in _text(piece).split("/") for piece in pieces)
    return by_its_text(does)


def reads(key: str, *of: str) -> Does:
    """Takes ``key`` out of something, in a module that has one of the modules ``of`` to get it from."""
    takes = by_its_text(lambda source: any(
        isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and _text(node.slice) == key
        or isinstance(node, ast.Call) and _called(node) in {"get", "pop"} and bool(node.args) and _text(node.args[0]) == key
        for node in _nodes(source)))
    return lambda tree, file: (not of or imports(*of)(tree, file)) and takes(tree, file)


SEARCHES = re.compile(r"find|search|match|wait_for|click_text|text_place|says|shows$|startswith|endswith|keyword")  # by the names of functions


def looks_for(text: str) -> Does:
    """Compares it with what was read, or has it looked for: by itself, as one of some words, or in a pattern. To say it to
    the player, or to have a word for it in a table, is something else."""
    def does(source: str) -> bool:
        nodes = _nodes(source)

        def is_text(node: ast.AST) -> bool:
            return text in re.split(r"[|()]", _text(node))

        def words(node: ast.AST) -> bool:
            return isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Call)) and any(map(is_text, ast.walk(node)))

        named = {ast.unparse(target).split(".")[-1] for node in nodes if isinstance(node, ast.Assign) for target in node.targets
                 if any(map(words, node.value.values if isinstance(node.value, ast.Dict) else [node.value]))}

        def is_it(node: ast.AST) -> bool:
            if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
                return ast.unparse(node.value if isinstance(node, ast.Subscript) else node).split(".")[-1] in named
            return is_text(node) or isinstance(node, (ast.Tuple, ast.List, ast.Set)) and any(map(is_it, node.elts))

        one_by_one = {ast.unparse(node.target) for node in nodes if isinstance(node, (ast.comprehension, ast.For)) and is_it(node.iter)}

        def looks(node: ast.AST) -> bool:
            if isinstance(node, ast.Compare):
                return any(is_it(one) or ast.unparse(one) in one_by_one for one in (node.left, *node.comparators))
            if isinstance(node, ast.Call) and SEARCHES.search(_called(node)):
                return any(map(is_it, [*node.args, *([node.func.value] if isinstance(node.func, ast.Attribute) else [])]))
            return isinstance(node, ast.MatchValue) and is_it(node.value)

        return any(map(looks, nodes))
    return by_its_text(does)


def lists(*words: str) -> Does:
    """Has them all in one list of words. Whoever opens one of these looks for that one alone, and whoever passes such words by has
    others."""
    return by_its_text(lambda source: any(isinstance(node, (ast.Tuple, ast.List, ast.Set)) and {*words} <= {_text(one) for one in node.elts}
                                          for node in _nodes(source)))


class Owner(NamedTuple):
    decides: str
    does: Does  # what nobody who decides it himself gets around, and nobody else does
    owner: str
    instead: str
    may: frozenset[str] = frozenset()  # besides
    everywhere: bool = False  # outside the packages as well, but for ``FISHING``


FISHING = re.compile(r"fish|coastal|inland|pond|cast_aim|star_orders|ui_overlays")  # its files; it goes by what shows while a line is out


RECORDS = (f"{A}cooking.record", f"{A}shared.account_files", f"{A}shared.backpack_record")
# What the program keeps for the player: whoever does this asks somebody else's files.
KEPT = (
    Owner("where the program keeps its files, and which one is an account's", opens_below("config"), "shared/account_files.py",
          "Ask account_file(), or config_dir() for a file that is no account's."),
    Owner("which account counts", reads("active_game_account"), "shared/current_account.py", "Ask RunAccount."),
    Owner("what is in the backpack's file", imports(f"{A}shared.backpack_record"), "cooking/record.py",
          "Cooking takes off as it goes. Any other task that goes by how many there are of something is told when it starts, as a parameter: the "
          "page or the host that starts it asks the one place that knows. What it found or used up goes into its report."),
    Owner("what goes into a record", calls("locked_files"), "cooking/record.py",
          "What a task read goes into its report (KeptReport in shared/l4/reading.py), and the host puts it into the record when the task has ended, "
          "for the next one of the queue as well."),
    Owner("what cooking changes in the record as it goes", calls("mark_unlocked", "mark_collected", "changing_inventory", "consume_inventory", "merge_inventory_levels"),
          "cooking/owed.py", "A scan of the kitchen reports what it read like any other (KeptReport in shared/l4/reading.py): the host "
          "knows whose it is, whether it was taken in before, and what the player has changed since.", frozenset({"cooking/record.py"})),
    Owner("into whose record goes what a run of the kitchen did, and when", imports(f"{A}cooking.owed"), "cooking/dish/l4/account.py",
          "Tell the Account of the run what was read, used or learned. It writes that once it is certain whose game it is."),
)
# What looks like somebody else's answer by a word, or by the name of a picture. It can stand there for another reason.
OWNERS = (
    Owner("how much there is of an ingredient, and how sure that is", reads("inventory", *RECORDS), "cooking/record.py", "Ask read_inventory(key)."),
    *(Owner("which page of the cooking screen is open", looks_for(words), "cooking/screen/l2/cooking_page.py", "Ask CookingPages, or go_to the page.")
      for words in ("自由烹饪", "退出自由烹饪", "烹饪能力")),
    Owner("the look of the skip badge", names("cooking/cook_skip_esc"), "shared/cutscene.py", "Use SkipBadge."),
    Owner("the look of the page 获得物品", names("cooking/cook_reward_title"), "shared/reward_page.py", "Use RewardPage, or ask shows_reward."),
    Owner("what the game asks before it cooks", calls("detect_high_quality_warning"), "cooking/vision/questions.py",
          "Ask detect_question, which knows everything that it asks."),
    Owner("whether the recipe list has a dish, and how it stands with it", calls("select_dish"), "cooking/recipes/l4/listed_dishes.py",
          "Ask ListedDishes.look_up. Who makes dishes has the dish selected already."),
    # The same two, by the text that somebody without the pictures would look for.
    Owner("whether a scene can be skipped", looks_for("跳过"), "shared/cutscene.py", "Use SkipBadge."),
    Owner("whether the page 获得物品 is there", looks_for("获得物品"), "shared/reward_page.py", "Use RewardPage, or ask shows_reward."),
    # What most tasks begin and end with, wherever they are: seven modules had a list for the first and five for the second.
    Owner("whether the player is in the world with nothing open", lists("络米足迹", "背包"), "shared/world_hud.py",
          "Ask shows_world, or world_buttons for where one of the buttons is.", everywhere=True),
    Owner("whether the phone is open", lists("奇物商城", "星订单"), "shared/phone.py",
          "Ask shows_phone, or phone_apps for where one of the apps is.", everywhere=True),
)


def _decided_again(tree: Tree, owners: tuple[Owner, ...]) -> list[str]:
    def looked_at(file: str, everywhere: bool) -> bool:
        return bool(tree.own(file)[0]) or everywhere and not file.startswith("obsyc/") and not FISHING.search(file)

    return [f"{file}: {decides}: that is decided in {owner}. {instead}" for decides, does, owner, instead, may, everywhere in owners
            for file in tree.sources if looked_at(file, everywhere) and file not in {owner, *may} and does(tree, file)]


def what_is_kept_is_found_in_one_place(tree: Tree) -> list[str]:
    return _decided_again(tree, KEPT)


def a_thing_is_decided_in_one_place(tree: Tree) -> list[str]:
    return _decided_again(tree, OWNERS)


def a_run_is_about_one_account(tree: Tree) -> list[str]:
    """Who asks the game for the UID by himself has a key that knows nothing of what was read under the one before."""
    return [f"{file} asks for account_key() itself. The UID can read late, or change: make one RunAccount(task.account_key) of "
            "shared/current_account.py when the run begins, hang all that is known of the account on it, and look_again() before something is "
            "written or used up. The report of a scan does it by itself (shared/l4/reading.py)."
            for file in tree.sources if tree.own(file)[0] in tree.features and calls("account_key")(tree, file)]


RECORD_PATHS = {"account_file", "record_path", "backpack_path"}  # they say where a record of an account is


def _writes_to(node: ast.Call) -> ast.expr | None:
    """The path that a call writes to or takes away."""
    name, args = ast.unparse(node.func), node.args
    if name in ("os.replace", "os.rename", "shutil.move", "shutil.copy", "shutil.copyfile") and len(args) > 1:
        return args[1]
    method = isinstance(node.func, ast.Attribute)
    mode = [*args[0 if method else 1:][:1], *(word.value for word in node.keywords if word.arg == "mode")]
    if name in ("open", "io.open") or name.endswith(".open"):
        written = any(set(_text(one)) & {*"wax+"} for one in mode)
        return (node.func.value if isinstance(node.func, ast.Attribute) and name != "io.open" else args[0] if args else None) if written else None
    if name.split(".")[-1] in ("write_json", "save_stored"):
        return args[0] if args else None
    return node.func.value if isinstance(node.func, ast.Attribute) and node.func.attr in ("write_text", "write_bytes", "unlink") else None


def only_the_lock_writes_a_record(tree: Tree) -> list[str]:
    """The type check asks for the lock where ``LockedFiles`` saves. This looks for whoever goes past it."""
    def past_it(file: str) -> bool:
        nodes = _nodes(tree.sources[file])
        named: set[str] = set()

        def is_record(path: ast.expr | None) -> bool:
            if isinstance(path, ast.Call):
                return _called(path) in RECORD_PATHS or isinstance(path.func, ast.Attribute) and is_record(path.func.value)
            return isinstance(path, ast.Name) and path.id in named or isinstance(path, ast.Attribute) and is_record(path.value)

        named |= {target.id for node in nodes if isinstance(node, ast.Assign) and is_record(node.value) for target in node.targets if isinstance(target, ast.Name)}
        return any(isinstance(node, ast.Call) and is_record(_writes_to(node)) for node in nodes)

    return [f"{file}: a record of an account is written by LockedFiles.save alone, which holds the lock. Take it with locked_files()."
            for file in tree.sources if tree.own(file)[0] and file != "shared/account_files.py" and past_it(file)]


# Parts of a place that do the same thing, each in its own way: all that have a class with these in it, for which the part that says what
# the thing is asks (and the type check with it). And where what is the same about it goes. So a new one is held to it as well, whatever
# it is called and without a line here.
SIDE_BY_SIDE = {"cooking/dish": (("make", "own_page"),  # a place where dishes are made: ``dish.l4.cooker.Cooker``
                                 "to cooking/start/ when it is about a press of 开始烹饪, to cooking/recipes/ when it is about finding the dish, to "
                                 "cooking/dish/ when it is about what is asked for and what became of it")}


@cache
def _has(source: str, asked: tuple[str, ...]) -> bool:
    """A class in there has all of these, as a method or a field."""
    def has(node: ast.ClassDef) -> set[str]:
        return {ast.unparse(target) for line in node.body for target in (line.targets if isinstance(line, ast.Assign) else [line.target] if isinstance(line, ast.AnnAssign) else ())
                } | {line.name for line in node.body if isinstance(line, ast.FunctionDef)}

    return any(has(node).issuperset(asked) for node in ast.walk(_parsed(source)) if isinstance(node, ast.ClassDef))


def _ways(tree: Tree, thing: str) -> set[str]:
    return {way for file in tree.sources if file.startswith(f"{thing.split('/')[0]}/") and (way := tree.thing(file)) not in (None, thing)
            and _has(tree.sources[file], SIDE_BY_SIDE[thing][0])}


def two_ways_to_do_a_thing_do_not_use_each_other(tree: Tree) -> list[str]:
    """That one uses the other goes one way, too. But then the second changes with the first, and a third has to choose."""
    found = []
    for thing, (_, below) in SIDE_BY_SIDE.items():
        ways = _ways(tree, thing)
        found += [f"{file} uses {tree.show(name)}: {own} and {other} do the same thing, each in its own way, and neither is to change with the "
                  f"other. What both need goes below them, {below}." for file in sorted(tree.sources) if (own := tree.thing(file)) in ways
                  for name in sorted(tree.imports(file)) if (other := tree.thing(name)) in ways and other != own]
    return found


# The click that uses something up, as L2 has it: (the place, the method, how many arguments, and where its button and the yes to what is asked
# are), who alone clicks there, and what to do instead.
SPENDS = (("cooking", "start", 2, ("click_point", "confirm_point"), "cooking/start/l3/start.py",
           "Click 开始烹饪 through Start.click. It knows whether the ingredients may be gone, whatever ends the cook, and what the game asks is answered."),)


def what_uses_something_up_is_clicked_in_one_place(tree: Tree) -> list[str]:
    return [f"{file}:{node.lineno} clicks it itself. {instead}" for place, method, arguments, points, owner, instead in SPENDS for file in tree.files("l3", "l4")
            if tree.own(file)[0] == place and file != owner for node in ast.walk(_parsed(tree.sources[file]))
            if isinstance(node, ast.Attribute) and node.attr in points
            or isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == method and len(node.args) == arguments]


STOPS = (packages_go_one_way, the_parts_of_a_place_lean_one_way, two_ways_to_do_a_thing_do_not_use_each_other,
         what_uses_something_up_is_clicked_in_one_place, a_layer_uses_only_the_next_one_below, what_stands_beside_the_layers_uses_none, the_layers_of_a_place_are_its_own,
         the_old_cooking_tasks_take_nothing_new, main_imports_the_wiring_entries_only, only_wiring_constructs_the_l1_adapter,
         what_a_task_has_one_of_is_made_by_the_wiring,
         nothing_above_l1_asks_the_runtime, no_package_uses_the_old_tasks, no_layer_opens_a_picture_file, no_layer_loses_a_stop,
         a_run_is_about_one_account, what_is_kept_is_found_in_one_place, only_the_lock_writes_a_record)
ADVISES = (new_modules_go_to_their_package, names_use_the_words_of_the_glossary, the_second_layer_looks_at_the_game, a_thing_is_decided_in_one_place)
RULES = (*STOPS, *ADVISES)

PROGRAM = Tree({path.relative_to(ROOT / "src").as_posix().removeprefix("obsyc/agent/"): path.read_text(encoding="utf-8")
                for path in (ROOT / "src" / "obsyc").rglob("*.py")})
class _Bare(Tree):
    """The same modules with nothing in them but what a rule asks for, and without those that lie in a wrong place, so that one more is all there is to
    see. They are put together when a test first asks for them: every worker loads this file, and few of them run its tests."""

    def __init__(self):
        self._imports, self._reached = {}, {}

    @cached_property
    def sources(self) -> dict[str, str]:
        misplaced = {problem.split(maxsplit=1)[0].strip(":") for problem in new_modules_go_to_their_package(PROGRAM)}
        return {file: "\n".join(["from obsyc.agent.layers.l1 import BasicOps"] * ("/l2/" in file)
                                 + [f"class Way:\n    {' = '.join(asked)} = None" for asked, _ in SIDE_BY_SIDE.values() if _has(source, asked)])
                for file, source in PROGRAM.sources.items() if file not in misplaced}


EMPTY = _Bare()


@pytest.mark.parametrize("rule", RULES, ids=lambda rule: rule.__name__)
def test_the_program_keeps_the_rule(rule, capfd):
    refused = _held_to_the_rules(rule(PROGRAM), capfd, stops=rule in STOPS)
    if refused:
        pytest.fail("\n".join(refused), pytrace=False)


def _held_to_the_rules(problems: list[str], capfd: pytest.CaptureFixture[str], tree: Tree = PROGRAM, *, stops: bool = True) -> list[str]:
    """The problems that are refused: those of the packages, by a rule that ``stops``. The others are reported. A problem starts
    with the file that has it."""
    found = [(re.split("[: ]", problem)[0], problem) for problem in problems]
    report([(f"src/{file}" if file.startswith("obsyc/") else f"src/obsyc/agent/{file}", problem)
            for file, problem in found if not stops or not tree.own(file)[0]], capfd)
    return [problem for file, problem in found if stops and tree.own(file)[0]]


@cache
def _problems(tree: Tree) -> list[str]:
    return [problem for rule in RULES for problem in rule(tree)]


def mistakes(files: Mapping[str, str], tree: Tree = EMPTY) -> list[str]:
    """What is said about these files when they are added, or stand in the place of the ones there."""
    return [problem for problem in _problems(tree.adding(files)) if problem not in _problems(tree)]


def test_what_is_found_outside_the_packages_or_goes_by_a_name_is_only_reported(monkeypatch, tmp_path, capfd):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    other = "from obsyc.agent.cooking.stove.l3.stove import StoveMacros"
    tree = EMPTY.adding({"action/npc_chat.py": other, "backpack/bag_notes.py": "", "backpack/l3/sorting.py": other})
    with pytest.warns(UserWarning, match="^action/npc_chat.py uses cooking/stove/l3/stove.py"):
        refused, = _held_to_the_rules([problem for rule in STOPS for problem in rule(tree)], capfd, tree)
    assert refused.startswith("backpack/l3/sorting.py uses cooking/stove/l3/stove.py")
    with pytest.warns(UserWarning, match="^backpack/bag_notes.py: say backpack, not bag"):
        assert _held_to_the_rules(names_use_the_words_of_the_glossary(tree), capfd, tree, stops=False) == []
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").startswith("### Layers (advisory)\n- action/npc_chat.py uses cooking/")


def test_the_exceptions_are_still_there(capfd):
    assert set(STOP_ENDS_HERE) <= set(_stops_end_in(PROGRAM))
    # Whoever takes one of these away need not know of our list.
    report([("tests/test_layers.py", f"{file}.py is not there any more: its line in OUTSIDE can go") for file in OUTSIDE if f"{file}.py" not in PROGRAM.sources], capfd)
    report([("tests/test_layers.py", f"layers/ has no {name} any more: it can go from FRAMEWORK") for name in FRAMEWORK
            if not any(PROGRAM.file(f"{A}layers{layer}.{name}") for layer in ("", ".l2", ".l3", ".l4"))], capfd)
    report([("tests/test_layers.py", f"{file} makes no {name} any more: it can go from ONE_OF") for name, may in ONE_OF.items() for file in may
            if file not in PROGRAM.sources or not calls(name)(PROGRAM, file)], capfd)
    for thing, (asked, _) in SIDE_BY_SIDE.items():
        assert len(_ways(PROGRAM, thing)) > 1, f"{thing}: nothing has {' and '.join(asked)} any more. SIDE_BY_SIDE has to say what it asks for now"
    for decides, does, owner, _, may, _ in (*KEPT, *OWNERS):
        assert owner in PROGRAM.sources and {file for file in may if not does(PROGRAM, file)} == set(), (
            f"{decides}: not decided there any more. Where it is decided now, KEPT and OWNERS in tests/test_layers.py have to say")


# ── what each rule lets pass, and what it refuses ───────────────────────
class Pair(NamedTuple):
    harm: str
    wrong: dict[str, str]  # somebody writes this
    right: dict[str, str]  # and could write that


SEES = "from obsyc.agent.layers.l1 import BasicOps\n"
PAIRS = {
    packages_go_one_way: Pair(
        "cooking cannot be changed, or taken out, without a look at the backpack",
        {"backpack/l4/sorting.py": "from obsyc.agent.fish_notes import fish", "fish_notes.py": "from obsyc.agent.cooking.record import read_record"},
        {"backpack/l4/sorting.py": "from obsyc.agent.fish_notes import fish", "fish_notes.py": "from obsyc.agent.shared.item_lists import living_items"}),
    the_parts_of_a_place_lean_one_way: Pair(
        "who changes how a slot is filled has to know how the stove goes on, and the other way round",
        {"cooking/slots/l3/heat.py": "from obsyc.agent.cooking.stove.l3.stove import StoveMacros",
         "cooking/stove/l3/heat.py": "from obsyc.agent.cooking.slots.l3.slots import SlotMacros"},
        {"cooking/plans/l4/heat.py": "from obsyc.agent.cooking.slots.l3.slots import SlotMacros\nfrom obsyc.agent.cooking.stove.l3.stove import StoveMacros"}),
    two_ways_to_do_a_thing_do_not_use_each_other: Pair(
        "a round at the stove is changed, and free cooking cooks differently",
        {"cooking/free/l3/oven.py": "from obsyc.agent.cooking.stove.l3.cook_policy import STALE_RECHECKS"},
        {"cooking/free/l3/oven.py": "from obsyc.agent.cooking.start.l3.start import CONFIRMS"}),
    what_uses_something_up_is_clicked_in_one_place: Pair(
        "the player stops the task, and nobody says that the ingredients may be gone",
        {"cooking/free/l3/oven.py": "def make(vision, seen, button):\n    vision.start(seen, button)"},
        {"cooking/free/l3/oven.py": "from obsyc.agent.cooking.start.l3.start import Start\ndef make(vision, seen, button):\n"
                                    "    Start(vision, poll=0.1, pause=0.5).click(seen, button)"}),
    a_layer_uses_only_the_next_one_below: Pair(
        "the task aims at a picture that nobody has looked at again, and its tests need a whole game",
        {"cooking/stove/l4/menu.py": "from ..l2.stove import CookingStoveVision"},
        {"cooking/stove/l4/menu.py": "from ..l3.stove import StoveMacros\ndef menu(macros: StoveMacros):\n    macros.task.log('菜单')"}),
    what_stands_beside_the_layers_uses_none: Pair(
        "the resident assist, which runs no task, cannot ask it any more, nor can a test with one picture",
        {"cooking/bars.py": "from obsyc.agent.daily.runtime import Runtime\ndef full(runtime: Runtime):\n    return runtime.capture()[0, 0, 0] > 9"},
        {"cooking/bars.py": "def full(frame):\n    return frame[0, 0, 0] > 9"}),
    the_layers_of_a_place_are_its_own: Pair(
        "who changes a step of the backpack breaks a task that he never heard of",
        {"action/npc_chat.py": "from obsyc.agent.backpack.l3.backpack import BackpackMacros"},
        {"action/npc_chat.py": "from obsyc.agent.shared.l2.backpack_panel import BackpackPanel"}),
    the_old_cooking_tasks_take_nothing_new: Pair(
        "they can no longer be deleted as they are",
        {"recipe_vision.py": "from obsyc.agent.layers.l4.task_report import run_task"},
        {"recipe_vision.py": "from obsyc.agent.shared.item_cell import stars"}),
    main_imports_the_wiring_entries_only: Pair(
        "nothing is registered, and the task is not there when a player starts it",
        {"main.py": "import obsyc.agent.cooking.plans.l4.auto_cook"},
        {"main.py": "from obsyc.agent.cooking.wiring import auto_cook"}),
    only_wiring_constructs_the_l1_adapter: Pair(
        "a second adapter does not hear of the clicks of the first one, and takes an old picture for a new one",
        {"cooking/stove/l2/bars.py": f"{SEES}from obsyc.agent.layers.l1 import runtime_adapter\nclass Bars:\n    def __init__(self, context):\n"
                               "        self._ops: BasicOps = runtime_adapter.runtime_ops(context)"},
        {"cooking/stove/l2/bars.py": f"{SEES}class Bars:\n    def __init__(self, ops: BasicOps):\n        self._ops = ops"}),
    what_a_task_has_one_of_is_made_by_the_wiring: Pair(
        "one part of the task has seen another page open, and the list of ingredients is looked for where the last one had it",
        {"cooking/stove/l2/bars.py": f"{SEES}from ...screen.l2.cooking_page import CookingPages\nclass Bars:\n    def __init__(self, ops: BasicOps):\n"
                               "        self._pages = CookingPages(ops)"},
        {"cooking/stove/l2/bars.py": f"{SEES}from ...screen.l2.cooking_page import CookingPages\nclass Bars:\n    def __init__(self, ops: BasicOps, pages: CookingPages):\n"
                               "        self._pages = pages"}),
    nothing_above_l1_asks_the_runtime: Pair(
        "a click at a place in a picture that no longer holds",
        {"cooking/stove/l2/bars.py": f"{SEES}from obsyc.agent.daily.runtime import Runtime\ndef press(runtime: Runtime):\n    runtime.click(9, 9)"},
        {"cooking/stove/l2/bars.py": f"{SEES}from obsyc.agent.navigation.models import GameWindowClosed\ndef press(ops: BasicOps, seen):\n    ops.click(9, 9, basis=seen)"}),
    no_package_uses_the_old_tasks: Pair(
        "a change of one task changes another",
        {"backpack/parcels.py": "from obsyc.agent.action.npc_chat import talk"},
        {"backpack/parcels.py": "from obsyc.agent.shared.item_names import name_on_card"}),
    no_layer_opens_a_picture_file: Pair(
        "read again for every callback, and changed under another task",
        {"cooking/stove/l3/bars.py": "import numpy as np\nclass Bars:\n    def __init__(self):\n        self._pictures = np.load('bars.npz')"},
        {"cooking/stove/l3/bars.py": "class Bars:\n    def __init__(self, pictures):\n        self._pictures = pictures",
         "cooking/bars.py": "from functools import cache\nimport numpy as np\n@cache\ndef pictures():\n    return np.load('bars.npz')"}),
    no_layer_loses_a_stop: Pair(
        "the player stops the task, and it goes on",
        {"cooking/stove/l2/bars.py": f"{SEES}def count(ops: BasicOps):\n    try:\n        return int(number_on(ops.observe()))\n    except ValueError:\n        return None"},
        {"cooking/stove/l2/bars.py": f"{SEES}def count(ops: BasicOps):\n    text = number_on(ops.observe())\n    try:\n        return int(text)\n    except ValueError:\n        return None"}),
    a_run_is_about_one_account: Pair(
        "the recipes of one account decide, and the record of another one is changed",
        {"cooking/stove/l4/menu.py": "def menu(macros):\n    known = read_record(macros.task.account_key())\n    note_dishes(macros.task.account_key(), known)"},
        {"cooking/stove/l4/menu.py": "from obsyc.agent.shared.current_account import RunAccount\ndef menu(macros):\n"
                               "    whose = RunAccount(macros.task.account_key, unread='opened')\n    known = read_record(whose.key)\n    if whose.look_again() is None:\n"
                               "        note_dishes(whose.key, known)"}),
    what_is_kept_is_found_in_one_place: Pair(
        "a second folder of records, which the client never opens",
        {"crafting/l4/pieces.py": "def pieces(root, key):\n    return read_json(root / 'config' / 'pieces' / f'{key}.json')"},
        {"crafting/l4/pieces.py": "from obsyc.agent.shared.account_files import account_file\ndef pieces(key):\n    return read_json(account_file('pieces', key))"}),
    only_the_lock_writes_a_record: Pair(
        "what the client has saved in between is gone",
        {"cooking/forget.py": "from .record import record_path\ndef forget(key):\n    path = record_path(key)\n    write_json(path, {})"},
        {"cooking/export.py": "from .record import record_path\ndef export(key, to):\n    record = read_json(record_path(key))\n    write_json(to, record)"}),
}


def test_a_rule_that_stops_somebody_has_both():
    """Who adds a rule writes them first. One that cannot be told from the other is for ``ADVISES``."""
    assert set(PAIRS) == set(STOPS)


@pytest.mark.parametrize("rule", STOPS, ids=lambda rule: rule.__name__)
def test_a_rule_refuses_what_does_harm_and_lets_the_other_way_pass(rule):
    harm, wrong, right = PAIRS[rule]
    assert set(rule(EMPTY.adding(wrong))) - set(rule(EMPTY)), harm
    assert {problem for one in STOPS for problem in one(EMPTY.adding(right))} - {problem for one in STOPS for problem in one(EMPTY)} == set()


# ── a new feature ───────────────────────────────────────────────────────
EXAMPLE = {  # as small as a feature gets, with a page that others open, too
    "shared/l2/__init__.py": "", "shared/l2/phone.py": "from obsyc.agent.layers.l1 import BasicOps\nfrom obsyc.agent.layers.l2.closed_loop import aim",
    "example/__init__.py": "", "example/letters.py": "import cv2\nfrom obsyc.agent.shared.item_cell import stars",
    "example/l2/__init__.py": "", "example/l2/page.py": "from obsyc.agent.layers.l1 import BasicOps\nfrom obsyc.agent.shared.l2.phone import Phone\n"
                                                        "from obsyc.agent.shared.item_names import name_on_card\nfrom ..letters import letters",
    "example/l3/__init__.py": "", "example/l3/page.py": "from obsyc.agent.layers.l3.coverage import ListReader\nfrom ..l2.page import PageVision",
    "example/l4/__init__.py": "", "example/l4/visit.py": "from obsyc.agent.layers.l4.task_report import run_task\nfrom obsyc.agent.shared.l4.reading import KeptReport\n"
                                                         "from obsyc.agent.shared.item_lists import living_items\nfrom ..l3.page import PageMacros",
    "example/wiring/__init__.py": "", "example/wiring/visit.py": "from obsyc.agent.layers.l1 import runtime_adapter\nfrom ..l2.page import PageVision\n"
                                                                 "from ..l3.page import PageMacros\nfrom ..l4.visit import visit_task",
}


def test_a_new_feature_is_let_in_and_held_to_the_same_rules():
    """It takes no line in here, nor in the other tests that ask every package (``tests._packages``)."""
    registered = {"main.py": PROGRAM.sources["main.py"] + "\nimport obsyc.agent.example.wiring.visit"}
    assert mistakes({**EXAMPLE, **registered}, PROGRAM) == []
    for file, line, said in (
        ("example/l2/page.py", "from obsyc.agent.backpack.l2.backpack import BackpackVision", "shared/l2/"),
        ("example/l4/visit.py", "from ..l2.page import PageVision", "here l3"),
        ("example/letters.py", "from .l2.page import PageVision", "uses no layer"),
        ("shared/l2/phone.py", "from obsyc.agent.example.l2.page import PageVision", "below the features"),
        ("backpack/l2/backpack.py", "from obsyc.agent.example import letters", "features do not use each other"),
        ("layers/l2/closed_loop.py", "from obsyc.agent.shared.l2.phone import Phone", "knows nothing of the game"),
        ("layers/l4/task_report.py", "from obsyc.agent.shared.current_account import game_account", "takes as an argument"),
        ("action/npc_chat.py", "from obsyc.agent.example.l2.page import PageVision", "the layers of a place are its own"),
    ):
        tree = EMPTY.adding(EXAMPLE)
        problem, = mistakes({file: f"{tree.sources[file]}\n{line}"}, tree)
        assert problem.startswith(f"{file} uses ") and said in problem


COMMON = """
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.layers.l2.closed_loop import aim, text_place
from obsyc.agent.layers.l3.coverage import ListReader
from obsyc.agent.layers.l4.task_params import refuse_unknown
from obsyc.agent.shared.l2.phone import Phone
"""


@pytest.mark.parametrize("file", ["action/npc_chat.py", "glenn_food.py", "action/assist/loop.py"])
def test_what_is_common_is_for_every_task(file):
    tree = EMPTY.adding(EXAMPLE)
    assert mistakes({file: COMMON}, tree) == []
    assert "goes into it" in mistakes({"action/recipe_explore.py": COMMON}, tree)[0]


# ── what the rules see ──────────────────────────────────────────────────
@pytest.mark.parametrize("source, found", [
    ("from obsyc.agent.cooking.slots.l3.slots import SlotMacros", "cooking/slots/l3/slots.py"),
    ("from obsyc.agent.cooking.plans.l4 import auto_cook", "cooking/plans/l4/auto_cook.py"),
    ("from obsyc.agent.cooking import wiring", "cooking/wiring/__init__.py"),
    ("import obsyc.agent.cooking.wiring.kitchen", "cooking/wiring/kitchen.py"),
    ("from ...cooking.stove import l3\nfrom ...cooking import record", "cooking/record.py cooking/stove/l3/__init__.py"),
    ("def f():\n    from ...cooking.vision import CookingVision", "cooking/vision/__init__.py"),
    ("from obsyc.agent import cooking", "cooking/__init__.py"),
    ("import obsyc.agent.cooking", "cooking/__init__.py"),
    ("from obsyc.agent.layers.l2.closed_loop import StaleBudget", ""),
    ("from obsyc.agent.shared.item_cell import stars", ""),
    ("from ..l2 import backpack", ""),
])
def test_a_feature_that_uses_another_one_is_found(source, found):
    said = packages_go_one_way(EMPTY.adding({"backpack/l3/sorting.py": source}))
    assert [line.split(": ")[0] for line in said] == [f"backpack/l3/sorting.py uses {name}" for name in found.split()]


def test_a_module_outside_the_packages_is_no_way_around_a_rule():
    """The shortest way is said, for whoever wrote none of the modules on it. What only a type hint needs is never loaded."""
    helpers = {"notes.py": "from obsyc.agent import prices, more_notes", "more_notes.py": "from obsyc.agent import prices",
               "prices.py": "from obsyc.agent.cooking import record\nfrom obsyc.agent.cooking.stove.l2 import stove\nfrom obsyc.agent.action import npc_chat"}
    way = "backpack/l4/sorting.py → notes.py → prices.py → "
    tree = EMPTY.adding({**helpers, "backpack/l4/sorting.py": "from obsyc.agent.notes import f"})
    assert [line.split(": ")[0] for rule in (packages_go_one_way, a_layer_uses_only_the_next_one_below, no_package_uses_the_old_tasks) for line in rule(tree)] == [
        f"backpack/l4/sorting.py uses {name} ({way}{name})" for name in ("cooking/record.py", "cooking/stove/l2/stove.py", "cooking/stove/l2/stove.py", "action/npc_chat.py")]
    for_a_type = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from obsyc.agent.prices import Price"
    for file, source in (("notes.py", for_a_type), ("notes.py", "from obsyc.agent.shared import item_lists"), ("backpack/l4/sorting.py", "from obsyc.agent.registration import agent_action")):
        assert packages_go_one_way(tree.adding({"registration.py": "from obsyc.agent import prices", file: source})) == []


@pytest.mark.parametrize("source, found", [
    ("from obsyc.agent.cooking.stove.l2.stove import Batch", "cooking/stove/l2/stove.py"),
    ("import obsyc.agent.cooking.stove.l2.stove", "cooking/stove/l2/stove.py"),
    ("from obsyc.agent.cooking.stove import l2", "cooking/stove/l2/__init__.py"),
    ("from .. import l2", "cooking/stove/l2/__init__.py"),
    ("from ..l2 import stove", "cooking/stove/l2/stove.py"),
    ("def f():\n    from ..l2.stove import Batch", "cooking/stove/l2/stove.py"),
    ("from obsyc.agent.cooking import wiring", "cooking/wiring/__init__.py"),
    ("from ...wiring.kitchen import Kitchen", "cooking/wiring/kitchen.py"),
    ("from obsyc.agent.layers import l1", "layers/l1/__init__.py"),
    ("from obsyc.agent import cooking", "cooking/__init__.py"),
    ("from .. import l3, record", ""),
    ("from obsyc.agent.layers.l3.failure import MacroFailed", ""),
    ("from . import groups", ""),
])
def test_a_layer_that_uses_one_further_down_is_found(source, found):
    said = a_layer_uses_only_the_next_one_below(EMPTY.adding({"cooking/stove/l4/menu.py": source}))
    assert [line.split(": ")[0] for line in said] == [f"cooking/stove/l4/menu.py uses {name}" for name in found.split()]


@pytest.mark.parametrize("file, source, said", [
    ("layers/l3/oven.py", "", "cooking/l3/"),
    ("dish_prices.py", "", "goes to cooking/"),
    ("action/neighbor_visit.py", "", "goes to neighbors/"),
    ("action/backpack_parcels.py", "from obsyc.agent.shared.l2.backpack_panel import BackpackPanel", "goes to backpack/"),
    ("cooking/bag_notes.py", "", "say backpack, not bag"),
    ("cooking/stove/l2/bars.py", "import cv2", "never goes through L1"),
    ("cooking/stove/l2/bars.py", "from obsyc.agent.layers.l1 import BasicOps\nfrom obsyc.agent.daily.runtime import Runtime", "through BasicOps"),
    ("cooking/stove/l4/snack.py", "from obsyc.agent.stamina import StaminaService", "goes to action/, until L1 can"),
    ("cooking/stove/l3/bars.py", "from obsyc.agent.layers.l1.runtime_adapter import runtime_ops", "takes BasicOps as an argument"),
    ("cooking/free/l3/bars.py", "from obsyc.agent.cooking.stove.l2.stove import CookingStoveVision", "What both need goes below them, to cooking/start/ when"),
    ("cooking/campfire/l4/embers.py", "from obsyc.agent.cooking.stove.l4.stove import made_text\nclass Campfire:\n    own_page = True\n    def make(self): ...",
     "and neither is to change with the other"),
    ("cooking/stove/l3/bars.py", "def cook(stove, seen, button):\n    return stove.start(seen, button)", "bars.py:2 clicks it itself. Click 开始烹饪 through Start.click"),
    ("cooking/stove/l3/bars.py", "def yes(stove, seen, asked):\n    return stove.click(seen, asked.confirm_point)", "bars.py:2 clicks it itself. Click 开始烹饪 through Start.click"),
    ("cooking/campfire/l4/embers.py", "def there(recipe_list, name):\n    return recipe_list.select_dish(name, 'simple', {name})", "Ask ListedDishes.look_up"),
    ("cooking/stove/l2/bars.py", "def asks(vision, frame):\n    return vision.detect_high_quality_warning(frame)", "Ask detect_question"),
    ("cooking/slots/l3/bars.py", "from obsyc.agent.cooking.plans.l4.limits import Reserve", "hands down what l3 has to go by, as an argument"),
    ("cooking/bars.py", "from obsyc.agent.cooking.slots.l3.slots import SlotMacros", "Take what it needs as an argument"),
    ("cooking/bars.py", "from obsyc.agent.daily.runtime import Runtime", "Take what it needs as an argument"),
    ("cooking/bars.py", "from obsyc.agent.action.npc_chat import talk", "What both need goes to shared/"),
    ("action/npc_chat.py", "from obsyc.agent.backpack.l3.backpack import BackpackMacros", "RuntimeOps(runtime) of layers/l1/runtime_adapter.py"),
    ("recipe_vision.py", "from obsyc.agent.layers.l4.task_report import run_task", "deleted as it is"),
    ("main.py", "import obsyc.agent.cooking.plans.l4.auto_cook", "the modules in wiring/"),
    ("cooking/stove/l3/bars.py", "import numpy as np\nnp.load('bars.npz')", "bars.py:2 opens a picture file"),
    ("crafting/l3/crafting.py", "def make():\n    try:\n        f()\n    except Exception:\n        pass", "crafting.py make (line 4): a stop ends here"),
    ("crafting/l4/craft_queue.py", "from obsyc.agent.shared.backpack_record import read_file", "is told when it starts, as a parameter"),
    ("cooking/recipes/l4/recipe_scan.py", "from ...record import mark_unlocked\ndef keep(key, dishes):\n    mark_unlocked(key, dishes)", "A scan of the kitchen reports what it read"),
    ("cooking/stove/l4/bars.py", "from obsyc.agent.cooking.owed import Owed, StockChange\ndef spend(key, log):\n    Owed().write(key, log)", "Tell the Account of the run"),
    ("neighbors/l4/neighbor_scan.py", "def keep(key, found):\n    with locked_files('neighbors') as files:\n        files.save('neighbors', key, found)",
     "goes into its report (KeptReport"),
    ("crafting/l4/craft_queue.py", "path = root / 'config' / 'backpack'", "that is decided in shared/account_files.py. Ask account_file(), or config_dir()"),
    ("crafting/l4/craft_queue.py", "def run(task):\n    return task.account_key()", "make one RunAccount(task.account_key)"),
    ("cooking/forget.py", "write_json(account_file('cuisine', key), record)", "Take it with locked_files()"),
    ("cooking/slots/l3/hints.py", "def in_free_cooking(texts):\n    return any('退出自由烹饪' in text for text in texts)", "Ask CookingPages, or go_to the page"),
])
def test_a_mistake_is_named_with_what_to_do_instead(file, source, said):
    assert any(said in problem for problem in mistakes({file: source}))


@pytest.mark.parametrize("file, source", [
    ("cooking/stove/l4/bars.py", "from obsyc.agent.cooking.plans.l4.options import Settings"),
    ("cooking/free/l4/bars.py", "from obsyc.agent.cooking.plans.l4.limits import Limits"),
    ("cooking/dish/l4/bars.py", "from obsyc.agent.cooking.stove.l3.cook import CookRun"),
])
def test_who_makes_a_dish_knows_nothing_of_the_run_nor_does_what_they_share(file, source):
    said = the_parts_of_a_place_lean_one_way(PROGRAM.adding({file: source}))
    assert any(problem.startswith(f"{file} uses ") for problem in said)


@pytest.mark.parametrize("source", [
    "from obsyc.agent.navigation import map_return", "from obsyc.agent.stamina import StaminaService",
    "def run(rt):\n    rt.hold_key('forward', 2)", "def run(rt):\n    with rt.pressed_keys(['forward']):\n        pass",
    "from ..daily.runtime import Runtime\ndef run(context, background):\n    Runtime(context, allow_background=background)",
])
def test_a_task_that_needs_more_than_l1_has_stays_in_action(source):
    """The first question of the list (docs/zh-cn/develop/layered-framework.md, 一个新文件放哪)."""
    assert mistakes({"action/backpack_parcels.py": source}) == []
    assert mistakes({"backpack_parcels.py": source}) != []


def test_modules_lying_about_are_looked_at_by_who_uses_them():
    def said(file: str, *users: str) -> str:
        name = file.removesuffix(".py").replace("/", ".")
        tree = EMPTY.adding({file: "", **{user: f"import obsyc.agent.{name}" for user in users}})
        return "\n".join(problem for problem in new_modules_go_to_their_package(tree) if problem.startswith(file))

    assert "goes to its package" in said("oven_tray.py", "cooking/stove/l3/stove.py")
    assert "to shared/" in said("percent.py", "cooking/stove/l3/stove.py", "album/l3/album.py")
    assert said("photo_page.py", "cooking/stove/l3/stove.py", "action/npc_chat.py") == said("action/fishing_new.py") == ""
    assert said("cooking/stove/l3/oven.py") == said("layers/l1/clock.py") == said("shared/percent.py", "cooking/stove/l3/stove.py") == ""


def _lost(source: str) -> list[int]:
    file = "crafting/l3/crafting.py"
    return Stops(EMPTY.adding({file: source, "crafting/errors.py": "ERRORS = OSError, ValueError"}), _parsed, _from_module).lost(file)


PAGE = "class Page:\n    def read(self):\n        return self._ops.observe()\n    def count(self):\n        return int(self.read())\n"
COUNTS = "try:\n            return {}.count()\n        except ValueError:\n            return None"


@pytest.mark.parametrize("source, found", [
    ("time.sleep(1)", [1]),
    # by whatever name it is caught
    ("try:\n    f()\nexcept Exception:\n    pass", [3]),
    ("try:\n    f()\nexcept:\n    pass", [3]),
    ("try:\n    f()\nexcept (ValueError, TaskStopped):\n    log()", [3]),
    ("try:\n    task.wait(1)\nexcept ValueError:\n    pass", [3]),
    ("ERRORS = (OSError, ValueError)\ntry:\n    task.wait(1)\nexcept ERRORS:\n    pass", [4]),
    ("from ..errors import ERRORS\ntry:\n    ops.observe()\nexcept (TypeError, *ERRORS):\n    pass", [4]),
    ("with suppress(ValueError):\n    task.wait(1)", [1]),
    ("def f():\n    try:\n        task.wait(1)\n    finally:\n        return 1", [5]),
    # whatever way through the handler loses it
    ("try:\n    task.wait(1)\nexcept ValueError as error:\n    raise MacroFailed(str(error)) from error", [3]),  # a stop is no failure
    ("try:\n    task.wait(1)\nexcept ValueError as error:\n    if again:\n        raise\n    log(error)", [3]),
    ("def f():\n    try:\n        task.wait(1)\n    except ValueError:\n        if tired:\n            return None\n        raise", [4]),
    ("try:\n    task.wait(1)\nexcept ValueError as error:\n    if tired:\n        raise MacroFailed('') from error\n    raise", [3]),
    # however far down it comes from
    (f"{PAGE}    def f(self):\n        {COUNTS.format('self')}", [9]),
    (f"{PAGE}class Other(Page):\n    def f(self):\n        {COUNTS.format('self')}", [10]),
    (f"{PAGE}def f(page: Page | None):\n    if page:\n        {COUNTS.format('page')}", [10]),
    (f"{PAGE}class Macros:\n    def __init__(self, page: Page):\n        self._page, self.task = page, page.task\n    def f(self):\n        {COUNTS.format('self._page')}", [12]),
    (f"{PAGE}class Rows:\n    def __iter__(self):\n        yield self._ops.observe()\ndef f(ops):\n    try:\n        return [*Rows(ops)]\n    except ValueError:\n        return []", [12]),
    ("def f(whose):\n    try:\n        return whose.look_again()\n    except ValueError:\n        return None", [4]),
    ("def f(task):\n    try:\n        return RunAccount(task.account_key)\n    except ValueError:\n        return None", [4]),
])
def test_a_lost_stop_is_found(source, found):
    assert _lost(source) == found


@pytest.mark.parametrize("file", sorted(file for file in PROGRAM.sources if file.startswith("action/assist/kinds/")))
def test_a_kind_of_help_passes_a_stop_on(file):
    """The resident assist stands in no layer, so nobody looks where a stop may come from: each handler that catches one passes it on."""
    assert _lost(PROGRAM.sources[file]) == []


@pytest.mark.parametrize("source", [
    "ops.wait(1)",
    # nothing there can be stopped
    "try:\n    f()\nexcept ValueError:\n    pass",
    "def f(text):\n    try:\n        return int(text.strip())\n    except ValueError:\n        return None",
    f"{PAGE}def f(text: str):\n    if text:\n        {COUNTS.format('text')}",
    f"{PAGE}def f(path: Path):\n    with path.open() as file:\n        try:\n            return json.loads(file.read())\n        except ValueError:\n            return None",
    "def f(timings):\n    try:\n        return float(timings.wait)\n    except ValueError:\n        return 1",
    "class Plan:\n    def parse(cls, params):\n        return int(params['count'])\ndef task(macros, params):\n    try:\n        plan = Plan.parse(params)\n"
    "    except ValueError as error:\n        macros.task.log(str(error))\n        return False",
    "try:\n    ops.observe()\nexcept (OSError, KeyError):\n    pass",
    # it is passed on
    "try:\n    f()\nexcept TaskStopped:\n    log()\n    raise\nexcept Exception:\n    log()",
    "try:\n    f()\nexcept NavigationError:\n    raise\nexcept Exception:\n    log()",
    "try:\n    f()\nexcept Exception as error:\n    if isinstance(error, (GameWindowClosed, TaskStopped)):\n        raise\n    log(error)",
    "try:\n    ops.observe()\nexcept ValueError as error:\n    if wrong:\n        raise error\n    else:\n        raise",
    "for _ in range(3):\n    try:\n        ops.observe()\n    except ValueError:\n        for line in lines:\n            if line:\n                break\n        raise",
])
def test_a_handler_that_no_stop_reaches_or_that_passes_it_on_is_left_alone(source):
    assert _lost(source) == []


@pytest.mark.parametrize("source", [
    "def f(hits): return any('跳过' in hit.text for hit in hits)", "def f(hits): return [hit for hit in hits if hit.text.startswith('跳过')]",
    "WORDS = ('跳过', 'Skip')\ndef f(texts): return any(word in text for text in texts for word in WORDS)",
    "WORDS = {'skip': ('跳过', 'Skip')}\ndef f(texts, what): return any(word in text for text in texts for word in WORDS[what])",
    "import re\nSKIP = re.compile('跳过|Skip')\ndef f(text): return SKIP.search(text)", "def f(rt): return rt.find_text(('跳过', 'Skip'), roi=(1, 2, 3, 4))",
    "def f(text):\n    match text:\n        case '跳过' | 'Skip': return True",
])
def test_whoever_looks_for_the_text_himself_is_found(source):
    assert any("Use SkipBadge" in problem for problem in mistakes({"crafting/l3/crafting.py": source}))


@pytest.mark.parametrize("source", [
    "STATUS = {'done': '完成', 'skipped': '跳过'}\ndef f(task, how): task.log(STATUS[how])", "def f(t, dish): return f\"{t('跳过')}「{t(dish)}」\"",
    "JA = {'已完成': '完了', '跳过': 'スキップ'}\ndef f(text): return JA.get(text, text)", "def f(task): task.log('点击「取消」跳过。')",
    "def f(params): return params['config'], params.get('inventory', 'all')", "def f(found): return {'inventory': len(found)}",
])
def test_whoever_only_says_the_word_is_left_alone(source):
    assert mistakes({"crafting/l3/crafting.py": source}) == []


WORLD = "WORDS = ('星湾', '络米足迹', '背包')\ndef f(rt, seen): return rt.find_text(WORDS, frame=seen) is not None"
PHONE = "def f(texts): return len({'奇物商城', '活动中心', '星订单'} & set(texts)) >= 2"


@pytest.mark.parametrize("file", ["action/npc_chat.py", "daily/ui.py", "stamina/engine.py", "network_recovery.py", "backpack/l2/backpack.py"])
@pytest.mark.parametrize("source, instead", [(WORLD, "Ask shows_world"), (PHONE, "Ask shows_phone")])
def test_a_list_of_what_a_screen_says_is_found_in_every_folder(file, source, instead, capfd):
    problems = a_thing_is_decided_in_one_place(EMPTY.adding({file: source}))
    assert len(problems) == 1 and problems[0].startswith(f"{file}: ") and instead in problems[0]
    with pytest.warns(UserWarning, match=instead):  # and nobody is stopped by it
        assert _held_to_the_rules(problems, capfd, stops=a_thing_is_decided_in_one_place in STOPS) == []


@pytest.mark.parametrize("file, source", [
    ("action/npc_chat.py", "SKIPPED = frozenset(('背包', '星湾', '显示鼠标', '家具'))\ndef f(texts): return [text for text in texts if text not in SKIPPED]"),
    ("action/npc_chat.py", "def f(rt): return rt.find_text('街市导览', roi=(1040, 0, 220, 105)) is not None or rt.click_text(('络米足迹', 'ルミートレイル'))"),
    ("daily/catalog.py", "APPS = {'curio_shop': ('奇物商城', '商城'), 'star_express': ('星订单',), 'lemi_footprints': ('络米足迹', '每日足迹')}"),
    ("fishing_vision.py", WORLD), ("action/pond_fishing.py", PHONE), ("ui_overlays.py", PHONE),
], ids=["words that are passed by", "one of them", "a table of the apps", "fishing", "fishing in the pond", "what lies over the fishing"])
def test_whoever_has_another_use_for_these_names_or_fishes_is_left_alone(file, source):
    assert a_thing_is_decided_in_one_place(EMPTY.adding({file: source})) == []


def test_a_word_in_a_docstring_decides_nothing():
    said = {file: what_is_kept_is_found_in_one_place(EMPTY.adding({"backpack/l4/sorting.py": source})) for file, source in (
        ("text", '"""config"""\npath = root / "config" / "backpack"'), ("docstring", '"""config"""'),
        ("module", "from ...shared import backpack_record"))}
    assert {file: len(lines) for file, lines in said.items()} == {"text": 1, "docstring": 0, "module": 1}


# ── what is only seen by loading the modules, or in the tests ───────────
def test_the_l1_package_does_not_re_export_the_adapter():
    import obsyc.agent.layers.l1 as l1

    assert "RuntimeOps" not in getattr(l1, "__all__", ())
    assert ADAPTER not in PROGRAM.imports("layers/l1/__init__.py")


def test_importing_l2_and_l3_does_not_load_runtime():
    # Shared recognition used to, for the folder of its templates. (L4 does, through ``telemetry``.)
    names = [".".join(path.relative_to(ROOT / "src").with_suffix("").parts).removesuffix(".__init__") for path in modules("l2", "l3")]
    code = f"import importlib, sys\nfor name in sys.argv[1:]: importlib.import_module(name)\nprint({RUNTIME!r} in sys.modules)"
    done = subprocess.run([sys.executable, "-X", "utf8", "-c", code, *names], cwd=ROOT, capture_output=True, text=True)
    assert (done.stdout.strip(), done.returncode) == ("False", 0), done.stderr


def test_the_old_cooking_modules_can_be_deleted_as_they_are(capfd):
    """Nothing in the packages reaches them, directly or through others. Importing a module runs the packages it is in, too."""
    reached: dict[str, str] = {}
    queue = list(PROGRAM.files())
    while queue:
        file = queue.pop()
        for module in PROGRAM.imports(file):
            parts = module.split(".")
            for name in (".".join(parts[:end]) for end in range(1, len(parts) + 1)):
                if name not in reached and (target := PROGRAM.file(name)):
                    reached[name] = file
                    queue.append(target)
    assert f"{A}cooking.vision" in reached  # the walk does follow imports
    assert {name: by for name, by in reached.items() if name in OLD_COOKING} == {}
    # Nothing else in the program uses them either: only each other and the registration in main.
    old = {PROGRAM.show(name) for name in OLD_COOKING}
    assert _held_to_the_rules([f"{file} uses {PROGRAM.show(name)}: that is deleted once the refactored cooking tasks have replaced it"
                               for file in PROGRAM.sources if file not in old and file != "main.py"
                               for name in sorted(PROGRAM.imports(file) & OLD_COOKING)], capfd) == []


def test_the_tests_of_the_packages_do_not_need_the_old_ones(capfd):
    """They stay when the old cooking modules and their own tests go."""
    found, seen = [], 0
    for path in (ROOT / "tests").rglob("*.py"):
        name = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        source = path.read_text(encoding="utf-8")
        imports = PROGRAM.modules(source, name.rpartition(".")[0])
        imports |= {f"{node.module}.{alias.name}" for node in _import_lines(source, False)
                    if isinstance(node, ast.ImportFrom) and node.module == "tests" for alias in node.names}
        if name not in OLD_TESTS and any(PROGRAM.part(module)[0] in ("layers", *PROGRAM.features) for module in imports):
            seen += 1
            found += [(path.relative_to(ROOT).as_posix(), f"{path.name} imports {module}, which is deleted once the refactored cooking tasks have replaced it")
                      for module in sorted(imports & (OLD_COOKING | OLD_TESTS))]
    report(found, capfd)  # a test of the old modules may use what stands beside the layers: both read the same pictures
    assert seen > 20


def test_the_rules_look_at_all_there_is():
    assert PROGRAM.features == FEATURES
    assert {path.relative_to(AGENT).as_posix() for path in modules()} <= PROGRAM.sources.keys()
    assert {PROGRAM.part(name)[0] for name in PROGRAM.imports("main.py")} >= {*FEATURES}


@pytest.mark.parametrize("source, past", [
    ("write_json(account_file('cuisine', key), record)", True), ("save_stored(record_path(key), '料理记录', record)", True), ("record_path(key).write_text(text)", True), ("backpack_path(key).unlink()", True),
    ("path = record_path(key)\nwith path.open('w') as file:\n    json.dump(record, file)", True), ("open(record_path(key), mode='a+')", True),
    ("path = backpack_path(key).with_suffix('.json')\nos.replace(temporary, path)", True),
    ("read_json(account_file('cuisine', key))", False), ("path = record_path(key)\nwith path.open('rb') as file:\n    json.load(file)", False),
    ("write_json(report, read_json(record_path(key)))", False), ("name = str(record_path(key)).replace('/', '-')\nreport.write_text(name)", False),
    ("os.replace(temporary, picture)\nread_json(record_path(key))", False), ("files.save('cuisine', key, record)", False),
])
def test_a_record_that_is_written_past_the_lock_is_seen(source, past):
    assert bool(only_the_lock_writes_a_record(EMPTY.adding({"cooking/forget.py": source}))) is past
