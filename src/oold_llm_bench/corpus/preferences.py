"""The preferred graph structure, declared over schema.org rather than coded.

schema.org states no cardinality and draws no line between a thing and a
qualifier, so a pipeline building a typed graph from it has to decide both.
Those decisions lived as Python constants consulted while rendering: a tuple
of subtree roots that are never entities, a set of links that hold many on
purpose, a set of nested properties that take one object. Each is a real claim
about how to read schema.org, none of them was readable outside this package,
and nothing could diff schema.org against what we actually mean by it.

Here they are a patch. The base collection stays byte-exact, and the
refinement is a JSON Merge Patch (:rfc:`7396`) applied per class on load, so
the preference can be published, reviewed and versioned on its own.

Merge patch and not OpenAPI Overlay: an overlay addresses nodes with JSONPath
and carries actions, which suits editing a document whose shape you do not
control. Here the unit is a class and the edit is "add this keyword to this
property", which merge patch states directly. Its one limitation, that an
array element cannot be removed, costs nothing because no refinement removes
one: cardinality is stated as a keyword on the property rather than by
rewriting a list.

The keywords are namespaced ``x-graph-`` and not ``x-oold-``. They say how
this benchmark prefers to build a graph, which is a question for a profile,
and minting an ``x-oold-`` keyword is for the schema project to do once the
preference has earned it.
"""

from __future__ import annotations

import copy
import json
import os
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ENVIRONMENT = "OOLD_GRAPH_PREFERENCES"
"""Patch directories to read instead of the shipped one, os.pathsep separated.

A preference is a claim about how to build a graph, so it is a thing to
measure rather than to settle by argument, and pointing at another directory
is the whole of what a condition has to change to measure one.
"""

PREFERENCES = Path(__file__).with_name("graph-preferences")
"""Where the shipped patch lives: a schema collection like any other.

One file per class, named and titled the way the source collection names and
titles it, so applying it is a name match and nothing else. A patch file whose
class the source does not hold is a class the patch adds.
"""

SUFFIX = ".schema.json"

WRITTEN_INSIDE = "x-graph-written-inside"
"""Set on a class whose instances are written inside the thing they qualify.

A `QuantitativeValue` is not a thing, it is how much of one. The subtree below
such a class is never offered as a class an entity may be, so nothing is ever
planned as one and nothing points at one by key.
"""

SINGLE = "x-graph-single"
"""Set on a property that takes one value rather than a list of them.

Stated on the property so the shape follows from the declaration: a slot
carrying this is rendered as the value itself and not as an array of one. A
cap on an array says the same thing and is advisory on at least one provider,
which returned two objects under a `maxItems` of 1.
"""

MANY = "x-graph-many"
"""Set on a link inside a written-inside object that holds many on purpose.

Every other link written inside such an object points at one entity, because
the object is the unit that repeats. A list's members are the case where many
is the meaning rather than a collapse of it.
"""

SUPPRESSED = "x-graph-suppressed"
"""Set on a class, naming the properties it does not carry.

The one thing a patch states that a patched collection cannot. :rfc:`7396`
says a property is gone by setting it to ``null``, and a merged document has
no ``null`` left to read: a removed member and one that was never there look
the same. Deleting it from the class is not enough either, since schema.org
puts inheritance in an ``allOf`` reference and the ancestor still declares it.

So a profile written back out as a collection carries the removals as a list
the loader reads, and a stored catalogue means what the patched one meant.
"""


def load(directories: Sequence[Path] | None = None) -> dict[str, dict[str, Any]]:
    """The patch, keyed by the class each file refines.

    Several directories layer in order, each one merged over the last, so a
    profile can be built from a shared base and a local override without
    either knowing about the other.
    """
    found: dict[str, dict[str, Any]] = {}
    for directory in directories if directories is not None else _declared():
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob(f"*{SUFFIX}")):
            schema = json.loads(path.read_text(encoding="utf-8"))
            name = schema.get("title") or path.name[: -len(SUFFIX)]
            found[name] = _combine(found.get(name), schema)
    return found


def _declared() -> tuple[Path, ...]:
    """The directories to read, from the environment or the shipped one."""
    chosen = os.environ.get(ENVIRONMENT)
    if not chosen:
        return (PREFERENCES,)
    return tuple(Path(part) for part in chosen.split(os.pathsep) if part)


RULES = "_rules"
"""Subdirectory holding rules, which name the classes they apply to.

A per-class file states a preference about one class. Most of what the profile
asserts is not about one class: a reified relation has no name whichever class
it is, and a measurement's `value` is functional wherever it is declared.
Written out per class, the same claim becomes several files that no reader can
tell apart from several claims, and a class the vocabulary adds later is
silently left out of a rule nobody wrote down.
"""

RULE_SUFFIX = ".rules.json"


def rules(directories: Sequence[Path] | None = None) -> tuple[dict[str, Any], ...]:
    """The rules, in the order the directories and then the files name them.

    Order is the precedence: a later rule layers over an earlier one, and an
    explicit per-class file layers over every rule, so the most specific
    statement about a class is the one that holds.
    """
    found: list[dict[str, Any]] = []
    for directory in directories if directories is not None else _declared():
        inside = directory / RULES
        if not inside.is_dir():
            continue
        for path in sorted(inside.glob(f"*{RULE_SUFFIX}")):
            body = json.loads(path.read_text(encoding="utf-8"))
            found += body if isinstance(body, list) else [body]
    return tuple(found)


def expand(
    stated: Sequence[dict[str, Any]],
    raw: Mapping[str, dict[str, Any]],
    parents: Mapping[str, Sequence[str]],
    inside: frozenset[str] = frozenset(),
) -> dict[str, dict[str, Any]]:
    """Rules, resolved against one collection, as a patch keyed by class.

    The result is exactly what :func:`load` returns, so nothing downstream
    learns that rules exist: :func:`merge`, :func:`suppressed`, :func:`_seed`
    and :func:`apply` take the same dict either way.

    Resolved against the collection and not against a list written by hand,
    which is the point: a class added to the vocabulary falls under the rules
    that describe it without anyone editing the profile.

    ``inside`` is what the profile's own class files already settled: every
    class written inside another. A rule cannot read that off the patch it is
    helping to build, so :func:`resolve` works it out first and hands it over.
    """
    found: dict[str, dict[str, Any]] = {}
    for rule in stated:
        body = rule.get("patch")
        if not isinstance(body, dict):
            continue
        for name in _selected(rule.get("select") or {}, raw, parents, inside):
            found[name] = _combine(found.get(name), body)
    return found


def _selected(
    select: Mapping[str, Any],
    raw: Mapping[str, dict[str, Any]],
    parents: Mapping[str, Sequence[str]],
    inside: frozenset[str] = frozenset(),
) -> list[str]:
    """The classes one rule's selector names, in the collection's order.

    Four selectors, which is what the per-class files already assert between
    them. ``below`` is a subtree, inclusive, which is the shape the
    written-inside roots are. ``declaring`` is every class that holds the
    property, whether it declares it or takes it from an ancestor, which is
    the shape a statement about a property has. ``written_inside`` is every
    class the profile's own roots reach, which is the shape a claim about
    things with no identity has. ``classes`` is the escape hatch for a claim
    that really is about a list of classes.

    A rule naming several is their intersection, so "every process class that
    holds `material`" is sayable.
    """
    chosen = set(raw)
    if "classes" in select:
        chosen &= {str(name) for name in select["classes"] or ()}
    if "below" in select:
        chosen &= _below(str(select["below"]), raw, parents)
    if "declaring" in select:
        chosen &= _declaring(str(select["declaring"]), raw, parents)
    if select.get("written_inside"):
        chosen &= inside
    return [name for name in raw if name in chosen]


def _below(root: str, raw: Mapping[str, dict[str, Any]], parents: Mapping[str, Sequence[str]]) -> set[str]:
    """``root`` and every class descending from it."""
    found = {root} if root in raw else set()
    growing = True
    while growing:
        growing = False
        for name in raw:
            if name not in found and found.intersection(parents.get(name) or ()):
                found.add(name)
                growing = True
    return found


def _declaring(prop: str, raw: Mapping[str, dict[str, Any]], parents: Mapping[str, Sequence[str]]) -> set[str]:
    """Every class holding the property, declared or inherited.

    Inherited counts, because a refinement is about what a class carries and
    not about which ancestor wrote it down. :func:`_seed` is what makes the
    patch land: it copies the ancestor's member down before the merge, so the
    refinement has a property to refine rather than a stub.
    """
    declares = {name for name, schema in raw.items() if prop in (schema.get("properties") or {})}
    return {name for name in raw if declares.intersection(_ancestry(name, parents))}


def _ancestry(name: str, parents: Mapping[str, Sequence[str]]) -> set[str]:
    """``name`` and every class above it, breadth first with a seen set."""
    found = {name}
    queue = deque(parents.get(name) or ())
    while queue:
        above = queue.popleft()
        if above in found:
            continue
        found.add(above)
        queue.extend(parents.get(above) or ())
    return found


def resolve(
    raw: Mapping[str, dict[str, Any]],
    parents: Mapping[str, Sequence[str]],
    directories: Sequence[Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """The whole profile against one collection: rules, then the class files.

    The one place the two halves are put together. Read apart, a caller sees
    whichever half it happened to ask for, and a claim moved from five files
    into one rule stops being visible to it without anything failing.

    The class files are read first so a rule can select on what they settled.
    Which classes are written inside another is one such thing: the roots are
    declared per class, the subtree follows from the collection, and a rule
    saying "nothing written inside is a thing somebody owns" has to be told
    the answer rather than work it out from the patch it is building.
    """
    held = load(directories)
    inside = _descendants(roots(held), raw, parents)
    return layer(expand(rules(directories), raw, parents, inside), held)


def _descendants(
    seeds: Sequence[str],
    raw: Mapping[str, dict[str, Any]],
    parents: Mapping[str, Sequence[str]],
) -> frozenset[str]:
    """Every class the seeds reach, the seeds included."""
    found: set[str] = set()
    for seed in seeds:
        found |= _below(str(seed), raw, parents)
    return frozenset(found)


def layer(under: dict[str, dict[str, Any]], over: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Two patches, the second stated over the first, class by class.

    What puts an explicit per-class file above every rule that reached the
    same class. The same layering :func:`load` does between directories, named
    so a caller can say which side is the more specific one.
    """
    found = dict(under)
    for name, entry in over.items():
        found[name] = _combine(found.get(name), entry)
    return found


def _combine(base: Any, over: Any) -> Any:
    """Layer one patch over another, keeping ``null`` as the value it is.

    Not :func:`merge`, which applies a patch to a document and so treats
    ``null`` as the instruction to remove a member. Two patches are not a
    document: a layer saying a class does not carry a property is stating
    that, and merging it away would lose the statement before anything read
    it. Applying the combined patch is where ``null`` does its work.
    """
    if not isinstance(over, dict):
        return over
    combined = dict(base) if isinstance(base, dict) else {}
    for name, value in over.items():
        combined[name] = value if value is None else _combine(combined.get(name), value)
    return combined


def merge(target: Any, patch: Any) -> Any:
    """JSON Merge Patch, :rfc:`7396` section 2, applied to a copy.

    ``null`` removes the member it names, an object merges member by member,
    and anything else replaces. The target is not modified, because the
    schemas are read once and patched per caller.
    """
    if not isinstance(patch, dict):
        return patch
    merged = dict(target) if isinstance(target, dict) else {}
    for name, value in patch.items():
        if value is None:
            merged.pop(name, None)
        else:
            merged[name] = merge(merged.get(name), value)
    return merged


def suppressed(patch: dict[str, dict[str, Any]]) -> dict[str, frozenset[str]]:
    """Per class, the properties the patch says it does not carry.

    :rfc:`7396` removes a member by setting it to ``null``, and that is what a
    profile means by "this class has no such property". Deleting it from the
    class's own map is not enough on its own: schema.org puts inheritance in
    an ``allOf`` reference, so a property removed from a subclass arrives
    again from the ancestor that declares it. The names are read off the patch
    before the merge, because afterwards a removed member and one that was
    never there are the same thing.

    A `HowToSupply` has a name in schema.org because everything does, and a
    supply is not a thing with a name: it is the fact that a procedure needs
    four ounces of something. Offered the slot, a step with no other way to
    say which ingredient a supply was for wrote the ingredient's key into it.
    """
    found: dict[str, frozenset[str]] = {}
    for name, entry in patch.items():
        properties = entry.get("properties") if isinstance(entry, dict) else None
        if not isinstance(properties, dict):
            continue
        gone = frozenset(prop for prop, body in properties.items() if body is None)
        if gone:
            found[name] = gone
    return found


def stated_suppressions(raw: Mapping[str, dict[str, Any]]) -> dict[str, frozenset[str]]:
    """Per class, the properties the collection itself says it does not carry.

    The reading half of :data:`SUPPRESSED`. A collection written out by
    :func:`serialize` carries its removals this way, so loading it with no
    patch reaches the same classes as loading the source with one.
    """
    found: dict[str, frozenset[str]] = {}
    for name, schema in raw.items():
        gone = schema.get(SUPPRESSED) if isinstance(schema, dict) else None
        if isinstance(gone, (list, tuple)) and gone:
            found[name] = frozenset(str(prop) for prop in gone)
    return found


def serialize(
    raw: dict[str, dict[str, Any]],
    patch: dict[str, dict[str, Any]] | None = None,
    parents: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """The patched collection, as a collection: one schema per class again.

    :func:`apply` with the removals written down. Two things do not survive
    being merged and have to be stated in the result:

    - a class refining a property it inherits ends up declaring it, because
      :func:`_seed` copies the ancestor's member down before merging. The
      output is denormalised against the source by construction, so a round
      trip is equal on the classes a loader resolves and not on the files.
    - a removal becomes :data:`SUPPRESSED`, for the reason that keyword gives.

    What makes the profile a reference rather than a build step: the result
    is an OO-LD collection like the one it came from, and a consumer needs no
    patch and no knowledge that one existed.
    """
    patched = apply(raw, patch, parents)
    gone = suppressed(patch if patch is not None else load())
    for name, names in gone.items():
        if name in patched:
            patched[name] = {**patched[name], SUPPRESSED: sorted(names)}
    return patched


def declares_a_class(entry: dict[str, Any]) -> bool:
    """Whether a patch file is a class rather than a refinement of one.

    A profile that needs a class the source has no word for should be able to
    bring one, and a refinement naming a class the caller did not load should
    not become a half-formed one. The two are told apart by what the file
    says: a class declares its shape with ``type`` or its place with
    ``allOf``, and a refinement declares neither because the class it refines
    already did.
    """
    return bool(entry.get("type") or entry.get("allOf"))


def apply(
    raw: dict[str, dict[str, Any]],
    patch: dict[str, dict[str, Any]] | None = None,
    parents: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Every loaded class with its refinement merged in.

    A patch file that declares a class the source does not hold adds it; one
    that only refines a class the source does not hold is dropped rather than
    raising, because the preference is written against schema.org as a whole
    and a caller may have loaded a subset of it. :func:`declares_a_class`
    says which is which.

    ``parents`` is what makes refining an inherited property work. Merge patch
    is defined over one document, and these documents put inheritance in an
    ``allOf`` reference rather than in the member being refined:
    ``HowToSupply`` carries no ``item`` of its own, so patching a description
    onto it produced a new member holding a description and nothing else,
    which carries no range and is not a property at all. Given the chain, the
    nearest ancestor's whole member is seeded first and the patch merges onto
    that, which is the result the RFC describes against a document whose
    references have been resolved.

    A class that refines an inherited property declares it, and that is the
    reading everything downstream takes: the member is now the class's own,
    the ancestor keeps its unrefined one, and a catalogue built from either
    says what that class means by the property rather than what its ancestor
    did.
    """
    held = load() if patch is None else patch
    seeded = _seed(raw, held, parents or {})
    added = {name: entry for name, entry in held.items() if name not in seeded and declares_a_class(entry)}
    patched = {name: merge(schema, held[name]) if name in held else schema for name, schema in seeded.items()}
    return {**patched, **added}


def _seed(
    raw: dict[str, dict[str, Any]],
    patch: dict[str, dict[str, Any]],
    parents: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, Any]]:
    """Each refined member filled in from the nearest ancestor that has it."""
    seeded = dict(raw)
    for name, entry in patch.items():
        wanted = entry.get("properties") if isinstance(entry, dict) else None
        if name not in seeded or not isinstance(wanted, dict):
            continue
        own = dict(seeded[name].get("properties") or {})
        added = False
        for prop in wanted:
            if prop in own:
                continue
            found = _inherited(name, prop, seeded, parents)
            if found is not None:
                own[prop] = copy.deepcopy(found)
                added = True
        if added:
            seeded[name] = {**seeded[name], "properties": own}
    return seeded


def _inherited(
    name: str,
    prop: str,
    raw: dict[str, dict[str, Any]],
    parents: Mapping[str, Sequence[str]],
) -> dict[str, Any] | None:
    """The nearest ancestor's definition of ``prop``, or None.

    Breadth first, so the closest ancestor wins where a class has more than
    one, and cycle safe, because a collection is read as given and a chain
    that loops is a reason to return nothing rather than to recurse forever.
    """
    seen = {name}
    queue = deque(parents.get(name, ()))
    while queue:
        above = queue.popleft()
        if above in seen:
            continue
        seen.add(above)
        found = (raw.get(above, {}).get("properties") or {}).get(prop)
        if isinstance(found, dict):
            return found
        queue.extend(parents.get(above, ()))
    return None


def roots(patch: dict[str, dict[str, Any]] | None = None) -> tuple[str, ...]:
    """The classes the patch marks as written inside, in its own order."""
    held = load() if patch is None else patch
    return tuple(name for name, entry in held.items() if entry.get(WRITTEN_INSIDE))


def named(patch: dict[str, dict[str, Any]], keyword: str) -> frozenset[str]:
    """Property names the patch marks with ``keyword``.

    Read off the patch and not off the schemas, because a renderer holds one
    property at a time and not the collection it came from. :func:`flagged`
    answers the same question for a caller that does hold it.
    """
    return frozenset(
        name
        for entry in patch.values()
        for name, body in (entry.get("properties") or {}).items()
        if isinstance(body, dict) and body.get(keyword)
    )


def marked(raw: Mapping[str, dict[str, Any]], keyword: str) -> tuple[str, ...]:
    """Classes carrying ``keyword`` on themselves, in the collection's order.

    The class-level counterpart of :func:`flagged`, and what makes a written
    collection self-describing: a profile written out by :func:`serialize`
    carries its roots on the classes, so a loader reading the collection
    alone reaches the same entity boundary as one reading the patch.
    """
    return tuple(name for name, schema in raw.items() if isinstance(schema, dict) and schema.get(keyword))


def flagged(raw: Mapping[str, dict[str, Any]], keyword: str) -> frozenset[str]:
    """Property names carrying ``keyword`` anywhere in the patched collection.

    Read back off the schemas rather than off the patch, so a property a
    vendored schema already declares this way counts the same as one the
    patch adds. The refinement is the schema's, however it got there.
    """
    found = {
        name
        for schema in raw.values()
        for name, body in (schema.get("properties") or {}).items()
        if isinstance(body, dict) and body.get(keyword)
    }
    return frozenset(found)
