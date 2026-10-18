"""Tasks generated from the schema.org corpus by round trip.

The quantity corpus measures one reading at a time: a magnitude, a unit, a
class. Nothing is attached to a subject, so order carries no information and
no arm can get the wrong value onto the right entity. That is a deliberate
simplification and it leaves the most common extraction failure unmeasured.

schema.org supplies the missing shape. A class here is a subject with several
properties of different types at once, so a document states four or five facts
about one entity and an arm has to keep them together. The property slot is
also where the closed enumeration lives: ``bookFormat`` admits six members and
nothing else, which makes a wrong value detectable rather than merely odd, the
same property that made the unit enumeration worth leading with.

The vocabulary is the reason for the second variant. Every model has read
schema.org, so a native document can be answered partly from memory, and an
arm given no schema scores higher by whatever it remembers. Each
document is therefore emitted twice: once with the real class and property
names, once with the same structure and the same values under opaque
identifiers. The gap between the two measures what pretraining exposure is worth.

Labelling is the second axis, and it exists because the first one was not
enough. Every frame below interpolates the property it carries and the opening
interpolates the class, so a schema shown in the prompt states nothing the
document has not already stated. Measured over the 120 documents of ``g3b``:
the class is readable in 120 and all 480 property names appear. Under
:attr:`Labelling.IMPLIED` a document states its values and names nothing, and
the three decisions that took are these.

*What tells a reader which property a value fills.* The value's own form,
against the properties the catalogue lists for the class: a duration reads as a
duration, a URL as a URL, an enumeration member as a member of the one
enumeration that holds it. The forms are read as a partition rather than as the
subtype lattice schema.org declares, so a member of a closed list is not also a
candidate for a free-text slot. Integer and number are the one pair where the
specific form does not rule the general slot out, and they are folded into one
form for that reason.

*What happens to the slots that form cannot tell apart.* They are not drawn.
Drawing them and leaving them out of the answer would make a correct reading a
false positive; drawing them and keeping them would put a ceiling on the corpus
that moves per document and cannot be stated. The price is paid in the pool
instead, where it can be counted. Text is 1392 of the 3047 slots the
describable classes carry and a URL is another 562, so most classes declare
several of each and neither form is alone often. Of the 122 describable classes
only 24 keep three slots a value can point at, 19 of those also have a slot set
no other class in the catalogue could take, and 19 is the pool this mode draws
from; at four slots both numbers fall to 5. What survives is mostly closed
enumerations, 33 of the 67 slots, which is the property that made them worth
leading with.

*The class.* The opening frame does not name it. Otherwise class selection is
still read off the page, which is the differentiator the benchmark is built on.
A perfect answer then has to pick the class out of the catalogue by the forms
alone, so the corpus draws only slot sets that fit one class in the pool and no
other, and the ceiling stays at 1.00 rather than at the 181 of 240 an
unfiltered draw reaches. Measured over 120 documents against the same
catalogue as the labelled set: the class name is readable in none of them and
none of the 360 property names appears.

Notation is the third axis, and it moves the values rather than the names.
:func:`spell` wrote every value as the schema stores it, so a date reached the
page as ``2008-11-05``, a duration as ``PT3H18M`` and a boolean as ``true``.
Nothing in a document like that has to be normalised, and normalisation from a
surface form to a canonical value is most of what extraction is. Under
:attr:`~oold_llm_bench.corpus.quantities.Notation.WRITTEN` the same draw writes
``5 November 2008``, ``3 h 18 min`` and ``yes`` while the answer stays what it
was, so reaching it takes a rule instead of a copy.

What that is worth is measurable, and the measurement is the one the quantity
corpus made when it found 115 of its 120 documents answerable by transcription.
An arm that copies each value exactly as the page states it and normalises
nothing is perfect on 88 of 120 labelled documents under the canonical
notation and on 10 under the written one, 86 of 120 against 0 under the implied
one. The built-in spelling control cannot say this: it looks for a number and
the words beside it and submits them as a magnitude and a unit, which is not
the shape any schema.org answer takes, so it scores 0.00 under both notations
and separates neither.

*Which slots move.* Seven kinds of the eleven: date, datetime, time, duration,
boolean, number and integer. Text, URL and email are already what a document
writes, and rewriting them would invent a convention rather than follow one.
Enumeration members stay canonical too, and that is a decision and not an
oversight: ``EventScheduled`` has no published surface form, the corpus's
``x-oold-ui-enum-titles`` repeats the identifier and schema.org's
``rdfs:comment`` is a definition and not a phrase, so nothing deterministic
supplies one. Measured over the 122 describable classes, 272 of their 706
declared slots are of a kind this mode respells; over the 19 classes the
implied mode draws from, 21 of the 67 legible ones.

*Injectivity, one form at a time.* A date is ``5 November 2008``: day, month
name, four-digit year, and no leading zero on the day, so one string spells one
date. A datetime is ``13 May 2000 at 10:55:18 pm UTC``, which is that date form
and :func:`written_time` with the zone spelled out. A time is ``10:55:18 pm``,
a bijection onto the twenty-four-hour clock once midnight is ``12 am`` and noon
is ``12 pm``, which :func:`written_time` states rather than assumes. A duration
is ``3 h 18 min``, every component carrying its own label, which is what keeps
``1 mo`` and ``1 min`` apart where ISO 8601 spells both ``M``. A boolean is
``yes`` or ``no``. A number is ``76,037.1179``, digits grouped in threes, which
is typography and returns the value exactly. :data:`DECLINED` is the list of
forms a document does write and this module does not, each with the collision
that rules it out.

*The pool.* Unchanged, which is the difference from the quantity corpus. Every
kind the corpus draws has a written form, so no class leaves the pool and no
slot leaves a draw, and the cost of the mode is zero against the 79 quantity
kinds that lose theirs. The one thing measured rather than assumed is the
boolean: none of the 530 distinct enumeration members the describable classes
carry is ``yes`` or ``no``, so a boolean value still points at the boolean slot.

*What a written prompt has to carry.* The answer is the canonical value and the
document no longer shows it, so the kind of a slot has to reach the model. It
reaches it through the catalogue entry and nowhere else, which is the gap
:func:`_refuse_a_silent_catalogue` already closes for the implied mode, so a
written task with a catalogue is refused unless the catalogue is described.

*The implied mode.* Composes, and the reason is that :func:`legible_slots` and
:func:`identifying_sets` read the schema and never the page, so the pool of 19
classes is the same pool under either notation. What could still break is
whether a reader names the form of a value correctly, and the written forms
stay pairwise apart: a datetime carries a clock where a date does not, a time
carries a meridiem where a duration carries labelled components, and a grouped
number carries no word. This is where ``3:18`` would have cost something beyond
its own ambiguity, since it is also how a time reads.

The one pair that touches is a date inside a datetime, ``13 May 2000`` inside
``13 May 2000 at 10:55:18 pm UTC``. Each value still stands on the page in full
and the longer one carries a clock, so the two are told apart by what they
state and not by where they start, which is the relation ``2000-05-13`` and
``2000-05-13T22:55:18Z`` already had. It is also unreachable: no identifying
set in the pool of 19 carries a date and a datetime at once.

*The grader.* Unchanged, as it was for the quantity corpus. The expected value
is still canonical and :func:`~oold_llm_bench.grading.compare.same_value` still
compares it, so a correct answer is accepted without a variant list. One
leniency is worth naming: that function already strips digit separators before
comparing numbers, so ``"76,037.1179"`` passes for ``76037.1179`` and the two
numeric kinds add surface variation without adding a normalisation the score
depends on. Measured over 120 written documents, the kinds a transcriber still
gets right are text, email, an enumeration member, an integer and a number, and
the five that carry the mode are the date, the datetime, the time, the duration
and the boolean.

Linking is the fourth axis, and it is the first thing here that is not flat.
Every task under the three above expects one entity per record and no record
says anything about another, so multi-entity extraction was never exercised and
no ground truth asserted an edge. Under ``linked`` a draw is laid out as pairs,
a source and the target it reaches, and the expected answer carries a
:class:`~oold_llm_bench.grading.triples.Reference` where the source's link is.
An answer is then right on the edge when it reaches the entity the expected
edge reaches, whatever either side called that entity.

*How a reader knows which entity a property points at.* By a value. The
document names the target with one of the values the target's own record
shows, and the frame it sits in says it is a cross-reference rather than a
value of its own: "the {prop} column refers to the record of Calder Wynn",
with "Calder Wynn" standing on the Person record two sentences later. That is
the whole mechanism, and everything a reader cannot resolve by it is left
undrawn rather than drawn and forgiven, which is the decision
:attr:`Labelling.IMPLIED` and :func:`identifying_sets` already took.

*What that excludes, and why.* Seven things.

A value that is not text cannot name an entry. "The entry filed as 8852" is a
record number, "as 2008-11-05" a filing date, "as Hardcover" a category and "as
true" is not a phrase; each sends a reader somewhere other than the record it
meant. Code-like text goes with them, by the rule :data:`_CODE_HINTS` already
states: a designator that reads as an identifier invites an answer that copies
it as the link's value instead of resolving it, which is the one failure this
mode exists to tell apart from a correct link. Inherited text goes too, for the
reason :func:`legible_slots` gives: ``name`` is on every class, so a corpus
naming its entries by it would be naming Things. :func:`designating_slots` is
where those three are counted, and 87 of the 122 describable classes keep a
slot that can name them.

A link whose range is not in the draw reaches nothing on the page, and a link
whose range carries no designator reaches a record that cannot be named.
:func:`resolvable_links` drops both, and :func:`linked_classes` is the pool
that survives: 62 of the 122, their 524 declared links yielding 397 drawable
pairs over 38 distinct targets and 226 distinct relations. The declared-link
preference is :attr:`SchemaClass.own_links`, and it costs most of the corpus:
the same 122 classes carry 3,180 links once inheritance is counted, and drawing
those would describe most classes by ``CreativeWork``'s relations and make the
choice of class stop mattering, the argument :attr:`SchemaClass.own_slots`
makes for slots.

An enumeration member is a node in schema.org and a closed list here, and
reading it as a link would take the enumerations out of the slots that make
them worth asking about. A property whose range mixes a literal with a node
target stays a slot, because a document stating the literal satisfies it; one
property is one or the other, never both, or its ground truth would be
arguable.

:attr:`Labelling.IMPLIED` is refused outright. There a value points at its slot
by its form alone, and a designator has the form of the text values the target
already carries, so nothing on an implied page separates a value an entry holds
from a value that names another entry. :attr:`Notation.WRITTEN` composes
instead, and for a reason rather than by luck: text is one of the kinds that
mode leaves alone, so the designator reaches the page unchanged while the rest
of the record is respelled.

Two entries answering to one name is the last case, and it is a fact about the
values a seed drew rather than about the classes, so it cannot be ruled out in
the pool. Text values come from 65,536 proper nouns and
:func:`_refuse_a_shared_designator` checks every draw, as :func:`rename_map`
checks its identifiers.

*What it is worth, as a score.* A correct graph is 1.00. The same entities
with the links left out is 12 of 13 at three slots and two entities, because
two of the fourteen expected triples are edges and the rest are values, and
that gap is the finding the reference work exists for. An edge pointing at
another record on the page scores below a missing edge, 0.857 against 0.923 on
a four-entity draw, and an edge pointing at a record that is not on the page
scores below that again at 0.667, because an invented target is an invented
entity as well as a wrong link.

*The floor two linked documents share.* Stated as the labelled corpus states
its own. Over 200 pairs of documents the primary score of one document's answer
against another is zero in 195 and never above 0.143, and the edge itself
reaches the right entity in 5 of the 200, which happens when both draws took
the same class pair. A grid drawn from one pair alone therefore has an edge
that is answerable from the class structure and nothing else, and the
wrong-document control says so rather than the corpus hiding it.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from itertools import combinations
from pathlib import Path
from typing import Any, TypeVar

from oold_llm_bench.corpus import preferences
from oold_llm_bench.corpus.quantities import Notation, canonical_number, readable_kind, written_number
from oold_llm_bench.grading.triples import Reference, Scalar, normalise_property
from oold_llm_bench.tasks.models import (
    CorpusRef,
    Difficulty,
    ExpectedInstance,
    Source,
    Split,
    TaskRecord,
    Variant,
)

__all__ = [
    "BOOLEAN_WORDS",
    "CATALOGUE_SLOTS",
    "COLLECTION_ROOTS",
    "DECLINED",
    "EXCLUDED_PROPERTIES",
    "FRAME_COUNT",
    "IMPLIED_FRAME_COUNT",
    "MONTHS",
    "Edge",
    "Entity",
    "Form",
    "Kind",
    "Labelling",
    "Link",
    "Nested",
    "Notation",
    "SchemaClass",
    "Slot",
    "answer_schema",
    "branches_for",
    "canonical_value",
    "class_identifier",
    "class_phrase",
    "describable_classes",
    "designating_slots",
    "draw",
    "draw_linked",
    "embedded_for",
    "expected_for",
    "form_of",
    "generate_pair",
    "generate_task",
    "identifying_sets",
    "implied_classes",
    "implied_values",
    "legible_slots",
    "link_schema",
    "linked_classes",
    "load_classes",
    "nested_schema",
    "opaque_name",
    "property_identifier",
    "property_phrase",
    "rename_map",
    "render",
    "render_class",
    "render_entry",
    "resolvable_links",
    "seed_values",
    "spell",
    "value_object_classes",
    "written_value",
]

_SUFFIX = ".schema.json"
_MEMBER_POINTER = "#/$defs/member"
_LITERAL_TYPES = frozenset({"string", "number", "integer", "boolean"})

_PREFERRED = preferences.load()
"""The shipped profile's per-class files, without its rules.

The three constants below are derived from this, and they are a default for
callers holding a parent map and nothing else. What a run actually uses is
stamped onto the classes by :func:`load_classes`, which layers the rules
under these files and so sees what a rule states as well.
"""

COLLECTION_LINKS = preferences.named(_PREFERRED, preferences.MANY)
"""The links that hold many on purpose: a list's members.

Every other link written inside an embedded object points at one entity,
because the object is the unit that repeats. A `HowToSupply` says how much of
one thing a step needs, so three ingredients are three supplies, not one
supply naming three items. Left unbounded, a recipe told to use `supply`
answered with a single supply holding `["e5", "e6", "e29"]` and no
`requiredQuantity`, which is the shape with its point removed: there is no
amount an object can state once it names three things.

A list is the case where many is the meaning rather than a collapse of it, and
these two properties are where schema.org says so.
"""

SINGLE_NESTED = preferences.named(_PREFERRED, preferences.SINGLE)
"""The nested properties that measure their holder, so they take one object.

A supply repeats, a quantity does not: three ingredients are three supplies,
and how much of one of them a step needs is one amount. Left unbounded, the
amount arrived split across two objects, one carrying the number and the other
the unit, on 14 of 17 supplies in a run and on `recipeYield` as well:

    "requiredQuantity": [{"type": "QuantitativeValue", "value": [4]},
                         {"type": "QuantitativeValue", "unitText": ["oz"]}]

schema.org states no cardinality, and nothing in the shape separates a
measurement from a record: all 38 nested properties this catalogue offers
carry a link somewhere in their object. So the set is named rather than
derived, and holds only the properties where a second object cannot mean a
second measurement of the same subject. `additionalProperty` and `review` are
not here, and neither is `supply`.
"""

NESTED_ROOTS = preferences.roots(_PREFERRED)
"""Classes that are never an entity of their own, by subtree root.

A preference, not a reading of schema.org: a pragmatic typed knowledge graph
with few root entities. schema.org types everything that can be said, and a
graph built that way has a node for every qualifier, so "3 g of sugar" is a
thing in the world beside the sugar. This decides that it is not: the entities
are the things a document is about, and the rest is written inside them.

A blacklist over :data:`Intangible`, applied to that class and everything
descending from it. Everything else is an entity, so a class is standalone
unless someone decided otherwise and said why, and `Invoice`, `Offer`,
`TVSeries` and `Service` keep their identity without being argued for.

The test is identity, not containment: whether the thing can be named,
referenced and merged apart from the subject it hangs off. `Enumeration` is
outside the question entirely, because a closed list reaches a page as one of
its members rather than as an object.

Blacklisted wins over every other path. `HowToStep` is a `CreativeWork` and a
`ListItem`, and a step of a recipe is part of that recipe, not a work the web
cites on its own. Where a document really does point at a standalone work,
the property says so: `HowTo.step` ranges over `CreativeWork` as well, so a
recipe whose step is another recipe still links to it."""

CATALOGUE_SLOTS = 12
"""How many of a class's properties the prompt material carries.

One number for the catalogue entry, the union branches and the answer schema,
because a property an implied document was built from has to be a property the
model was shown.
"""

EXCLUDED_PROPERTIES = frozenset({
    "type",
    "id",
    "identifier",
    "sameAs",
    "additionalType",
    "potentialAction",
    "subjectOf",
    "mainEntityOfPage",
    "image",
    "disambiguatingDescription",
})
"""Properties no document is built from.

``type`` and ``id`` are the serialisation, not the content. The rest are
Thing-level bookkeeping that every class inherits, so leaving them in would
make most tasks a test of the same handful of slots regardless of which class
was drawn.
"""


class Kind(str, Enum):
    """What a property slot holds, after the datatype leaf is resolved.

    Coarser than the schema: ``Float`` and ``Number`` are one kind here,
    because the distinction changes nothing about how a value is written down
    or how it is graded, while ``Date`` and ``Text`` change both.
    """

    TEXT = "text"
    NUMBER = "number"
    INTEGER = "integer"
    BOOLEAN = "boolean"
    DATE = "date"
    DATETIME = "datetime"
    TIME = "time"
    DURATION = "duration"
    URL = "url"
    EMAIL = "email"
    ENUM = "enum"


class Labelling(str, Enum):
    """Whether a document names the fields it fills.

    ``NAMED`` is what every measured result rests on, so it is the default and
    the frames behind it are never touched. ``IMPLIED`` states the values and
    names neither the class nor the property, which leaves the schema in the
    prompt as the only thing that can attach a value to a slot.
    """

    NAMED = "named"
    IMPLIED = "implied"


class Form(str, Enum):
    """The shape a value can be recognised by, coarser than :class:`Kind`.

    A reader of an implied document names the form of a value and then looks
    for the slot the catalogue gives that form to. ``NUMBER`` and ``INTEGER``
    are one form here because an integer satisfies a number slot, so an integer
    value never rules the number slot out and the two could only be told apart
    by elimination over the whole entity.
    """

    TEXT = "text"
    NUMERIC = "numeric"
    BOOLEAN = "boolean"
    DATE = "date"
    DATETIME = "datetime"
    TIME = "time"
    DURATION = "duration"
    URL = "url"
    EMAIL = "email"
    ENUM = "enum"


_FORM_BY_KIND = {
    Kind.TEXT: Form.TEXT,
    Kind.NUMBER: Form.NUMERIC,
    Kind.INTEGER: Form.NUMERIC,
    Kind.BOOLEAN: Form.BOOLEAN,
    Kind.DATE: Form.DATE,
    Kind.DATETIME: Form.DATETIME,
    Kind.TIME: Form.TIME,
    Kind.DURATION: Form.DURATION,
    Kind.URL: Form.URL,
    Kind.EMAIL: Form.EMAIL,
    Kind.ENUM: Form.ENUM,
}


_KIND_BY_FORMAT = {
    "date": Kind.DATE,
    "date-time": Kind.DATETIME,
    "time": Kind.TIME,
    "duration": Kind.DURATION,
    "email": Kind.EMAIL,
    "uri": Kind.URL,
}


@dataclass(frozen=True)
class Slot:
    """One literal-valued property a class can carry."""

    name: str
    kind: Kind
    choices: tuple[str, ...] = ()
    """The members an enumerated slot admits. Closed, so a wrong value is
    detectable and not merely implausible, which is the property the unit
    enumeration gave the quantity corpus."""
    description: str = ""
    inherited: bool = False
    """Whether the class declares this slot or takes it from an ancestor."""
    single: bool = False
    """Whether the slot takes one value rather than an array of them.

    Stamped at load from the profile that was loaded, not read from a module
    constant at render time. Two profiles disagree about which properties are
    functional, and a renderer reaching for a global answers with whichever
    profile was imported first, which makes comparing two of them impossible."""


@dataclass(frozen=True)
class Link:
    """One property whose value is another entity rather than a literal.

    Held apart from :class:`Slot` because the two are graded differently. A
    slot is compared against what the document spells; a link is compared
    against the entity it reaches, whatever either side called that entity.
    """

    name: str
    ranges: tuple[str, ...]
    """The classes the property may point at, as the projection names them.

    A tuple because schema.org ranges are unions: ``author`` is a ``Person``
    or an ``Organization``, and keeping only the first would drop half the
    pairs a document could be built from."""
    description: str = ""
    inherited: bool = False
    many: bool = False
    """Whether the link holds a collection on purpose, as a list's members do.

    Stamped at load, for the reason :attr:`Slot.single` gives."""


@dataclass(frozen=True)
class Nested:
    """One property whose value is an object the document carries in place.

    The third thing a schema.org property can hold. A :class:`Slot` is a
    literal the document spells out, a :class:`Link` is a reference to an
    entity the document states somewhere else, and this is the entity itself,
    standing where the property stands. Nothing on the page points at it, so
    an answer has to produce the object rather than reach one, which is why it
    is held apart from both.

    ``Person.address`` is the shape: ``Text`` or an embedded
    ``PostalAddress``. A reader that takes the text branch alone has the
    property down as an array of strings and the address nowhere.
    """

    name: str
    ranges: tuple[str, ...]
    """The classes the property may embed, as the projection names them.

    A tuple for the reason :attr:`Link.ranges` is one, and 42 declarations in
    the collection need it: ``baseSalary`` embeds a ``MonetaryAmount`` or a
    ``PriceSpecification``, and keeping only the first would say the property
    admits half of what it admits."""
    description: str = ""
    inherited: bool = False
    single: bool = False
    """Whether the property takes one object, as a measurement of its holder does.

    Stamped at load, for the reason :attr:`Slot.single` gives."""


@dataclass(frozen=True)
class Edge:
    """One drawn link: where it points, and what the document calls that."""

    link: Link
    target: str
    """The key of the entity in the same draw that the link reaches."""
    designator: str
    """The value the document names the target by.

    Carried here as well as on the target, so one entity can be written down
    without the rest of the draw in hand."""


_Property = TypeVar("_Property", Slot, Link, Nested)
"""A slot, a link or a nested object. All three are inherited by one rule."""

_Ranged = TypeVar("_Ranged", Link, Nested)
"""A link or a nested object. Both name the classes they may reach."""


@dataclass(frozen=True)
class SchemaClass:
    """One schema.org class, with the literal slots it can be described by."""

    name: str
    slots: tuple[Slot, ...]
    links: tuple[Link, ...] = ()
    nested: tuple[Nested, ...] = ()
    """The properties that embed an object instead of naming one.

    Kept beside the slots and the links rather than among them, for the
    reason the links are: the three are answered in three different shapes,
    and a draw has to ask for one of them and not another."""
    required: tuple[str, ...] = ()
    """The properties an instance of this class is not an instance without.

    A profile's claim, not schema.org's, which requires nothing of anything.
    `HowToSupply` without `item` is an amount with no word for what it
    measures, so a graph that holds one has not said less, it has said
    nothing. Read by the fill step beside what the property step chose: what
    a class requires is not a thing to ask a model about.
    """
    parents: tuple[str, ...] = ()
    """Every class named in ``allOf``, in the order the schema names them.

    A tuple and not one name: 48 of the 901 classes declare two parents or
    three, and ``LocalBusiness`` is both an ``Organization`` and a ``Place``.
    Keeping only the last would lose every property of the first, which for
    ``LocalBusiness`` is the whole organisation half of the class."""
    label: str = ""
    description: str = ""
    iri: str = ""
    written_inside: bool = False
    """Whether the class is only ever an object inside another, never an entity.

    Stamped at load from the profile's roots and everything descending from
    them, for the reason :attr:`Slot.single` gives. A reader downstream asks
    the class rather than recomputing the subtree against a module constant,
    which is what made the parameter to :func:`load_classes` a half-measure."""

    @property
    def parent(self) -> str | None:
        return self.parents[0] if self.parents else None

    @property
    def own_slots(self) -> tuple[Slot, ...]:
        """The slots this class declares itself.

        A task prefers these. Every class inherits Thing's, so drawing without
        a preference would describe most classes with the same four
        properties and the choice of class would stop mattering.
        """
        return tuple(slot for slot in self.slots if not slot.inherited)

    @property
    def own_links(self) -> tuple[Link, ...]:
        """The links this class declares itself.

        The preference :attr:`own_slots` states, for the same reason and with
        one more behind it: an inherited relation belongs to the ancestor that
        declared it, so a document built on one says which ancestor the subject
        is and not which class.
        """
        return tuple(link for link in self.links if not link.inherited)

    @property
    def own_nested(self) -> tuple[Nested, ...]:
        """The nested properties this class declares itself.

        The preference :attr:`own_links` states, for the same reason. An
        inherited embedding belongs to the ancestor that declared it, and over
        the describable classes inheritance turns 159 declared nested
        properties into 309, so a set that counted them would describe a class
        by the addresses and quantitative values an ancestor admits.
        """
        return tuple(item for item in self.nested if not item.inherited)

    @property
    def has_slots(self) -> bool:
        return bool(self.slots)


@dataclass(frozen=True)
class DataType:
    """A datatype leaf reduced to the JSON type and format it ends at."""

    name: str
    json_type: str
    format: str = ""


def _resolve_datatypes(raw: dict[str, dict]) -> dict[str, DataType]:
    """Follow the datatype leaves down to the JSON type each one bottoms out at.

    schema.org models refinement by reference: ``Email`` is ``Text`` with a
    format, ``Integer`` is ``Number`` with one, ``URL`` and ``XPathType`` are
    both ``Text``. Reading only the declared ``type`` would classify all four
    as typeless and drop every property that uses them.
    """

    def walk(name: str, seen: frozenset[str]) -> DataType | None:
        schema = raw.get(name)
        if schema is None or name in seen:
            return None
        declared = schema.get("type")
        fmt = schema.get("format") or ""
        if isinstance(declared, str):
            return DataType(name=name, json_type=declared, format=fmt)
        ref = schema.get("$ref")
        if isinstance(ref, str) and ref.endswith(_SUFFIX):
            parent = walk(ref[: -len(_SUFFIX)], seen | {name})
            if parent is None:
                return None
            return DataType(name=name, json_type=parent.json_type, format=fmt or parent.format)
        return None

    resolved: dict[str, DataType] = {}
    for name in raw:
        datatype = walk(name, frozenset())
        if datatype is not None and datatype.json_type in _LITERAL_TYPES:
            resolved[name] = datatype
    return resolved


def _kind_of(datatype: DataType) -> Kind:
    if datatype.format in _KIND_BY_FORMAT:
        return _KIND_BY_FORMAT[datatype.format]
    if datatype.json_type == "boolean":
        return Kind.BOOLEAN
    if datatype.json_type == "integer":
        return Kind.INTEGER
    if datatype.json_type == "number":
        return Kind.NUMBER
    return Kind.TEXT


def _choices_in(node: dict) -> tuple[str, ...]:
    """The members of an enumeration, spelled as a document would spell them.

    The schema carries both ``schema:Hardcover`` and the title ``Hardcover``.
    The title is used, because ground truth a document does not
    contain is unanswerable, and no prose writes the prefixed form.
    """
    titles = node.get("x-oold-ui-enum-titles")
    if isinstance(titles, list) and titles:
        return tuple(str(title) for title in titles)
    return tuple(str(value).split(":", 1)[-1] for value in node.get("enum") or [])


def _enum_choices(raw: dict[str, dict], ref: str) -> tuple[str, ...]:
    source = ref.split("#", 1)[0]
    schema = raw.get(source[: -len(_SUFFIX)] if source.endswith(_SUFFIX) else source)
    return _choices_in(((schema or {}).get("$defs") or {}).get("member") or {})


def _literal_slots(
    name: str,
    definition: dict,
    raw: dict[str, dict],
    datatypes: dict[str, DataType],
) -> tuple[Slot, ...]:
    """Every literal a property's range offers, in the order the schema lists them.

    A property whose range is another class is a node reference, and one whose
    range mixes literals with node targets is projected as a companion key
    ending in ``_text``. Neither is drawn from. A reference has nothing to
    write down, and the companion key is an artifact of the projection rather
    than schema.org vocabulary, so a document built on it would be asking the
    model about a name schema.org does not have.

    All of them and not the first, because which one a property should be read
    as is a question only the caller can answer: ``QuantitativeValue.value``
    offers a ``Boolean``, a ``Number`` and a ``Text`` and the schema's own
    description says which of the three it means.
    """
    if name in EXCLUDED_PROPERTIES or name.endswith("_text"):
        return ()
    items = definition.get("items") if definition.get("type") == "array" else definition
    if not isinstance(items, dict):
        return ()
    description = (definition.get("description") or "").strip()

    found: list[Slot] = []
    for branch in _branches(items):
        # A property whose range spans several enumerations carries the union
        # inline instead of referencing one member definition, so the inline
        # form is checked first or every such property would be lost.
        inline = _choices_in(branch)
        if inline:
            found.append(Slot(name=name, kind=Kind.ENUM, choices=inline, description=description))
            continue
        ref = branch.get("$ref")
        if not isinstance(ref, str):
            continue
        if _MEMBER_POINTER in ref:
            choices = _enum_choices(raw, ref)
            if choices:
                found.append(Slot(name=name, kind=Kind.ENUM, choices=choices, description=description))
            continue
        if not ref.endswith(_SUFFIX):
            continue
        datatype = datatypes.get(ref[: -len(_SUFFIX)])
        if datatype is not None:
            found.append(Slot(name=name, kind=_kind_of(datatype), description=description))
    return tuple(found)


def _slot_for(
    name: str,
    definition: dict,
    raw: dict[str, dict],
    datatypes: dict[str, DataType],
) -> Slot | None:
    """One property as a slot, or ``None`` when it holds no literal.

    The first literal its range offers. A range that offers several is read as
    the one the schema lists first, which is what every result so far was
    measured against; :func:`_preferred_slot` is the stricter reading.
    """
    offered = _literal_slots(name, definition, raw, datatypes)
    return offered[0] if offered else None


def _branches(items: dict) -> list[dict]:
    """The alternatives a range offers, in the order the schema lists them.

    A range that mixes a literal with a node target, ``Number`` or
    ``MonetaryAmount`` for ``amount``, is a real schema.org range and a
    document stating the number satisfies it. Dropping the whole property
    because one branch is an object would lose the slot for the sake of a
    branch no prose would take anyway, so the first branch that resolves to a
    literal is the one the slot is built from.
    """
    alternatives = items.get("anyOf") or items.get("oneOf")
    if isinstance(alternatives, list):
        return [branch for branch in alternatives if isinstance(branch, dict)]
    return [items]


def _link_for(name: str, definition: dict) -> Link | None:
    """One property as a link, or ``None`` when nothing in it points at a node.

    A branch that is a bare IRI reference carrying ``x-oold-range`` and
    nothing else is a node target. A branch that also carries ``$ref`` or
    ``enum`` is an enumeration member, which schema.org models as a node and
    this corpus reads as a closed list. Reading those as links too would take
    the enumerations out of the slots that make them worth asking about, so
    the narrow shape is the one matched.
    """
    if name in EXCLUDED_PROPERTIES or name.endswith("_text"):
        return None
    items = definition.get("items") if definition.get("type") == "array" else definition
    if not isinstance(items, dict):
        return None
    ranges: list[str] = []
    for branch in _branches(items):
        declared = branch.get("x-oold-range")
        if declared is None or branch.get("$ref") or branch.get("enum"):
            continue
        for target in declared if isinstance(declared, list) else [declared]:
            if isinstance(target, str) and target.endswith(_SUFFIX):
                ranges.append(target[: -len(_SUFFIX)])
    if not ranges:
        return None
    return Link(
        name=name,
        ranges=tuple(dict.fromkeys(ranges)),
        description=(definition.get("description") or "").strip(),
    )


def _nested_for(name: str, definition: dict, datatypes: dict[str, DataType]) -> Nested | None:
    """One property as an embedded object, or ``None`` when no branch is one.

    A branch that is a bare ``$ref`` at a class the datatype walk did not
    reduce to a literal is an object the document carries in place. Two other
    shapes say something else with the same keyword and are ruled out by the
    keys beside it: a ``$ref`` into ``#/$defs/member`` is one member of a
    closed enumeration and reaches the page as a string, and a branch carrying
    ``x-oold-range`` is a reference to an entity stated elsewhere. Over the
    collection the separation is exact, no member branch lacking a range and
    no object branch carrying one, so neither shape needs a tie-break.

    What counts as a literal is :func:`_resolve_datatypes`'s answer rather
    than a list of names, because schema.org models two of its datatypes as
    classes: ``Duration`` and ``Email`` are ``Text`` with a format, and
    reading them as objects would take 10 ``duration`` properties and every
    email slot out of the literals.
    """
    if name in EXCLUDED_PROPERTIES or name.endswith("_text"):
        return None
    items = definition.get("items") if definition.get("type") == "array" else definition
    if not isinstance(items, dict):
        return None
    ranges: list[str] = []
    for branch in _branches(items):
        ref = branch.get("$ref")
        if not isinstance(ref, str) or branch.get("x-oold-range") is not None:
            continue
        if "#" in ref or not ref.endswith(_SUFFIX):
            continue
        target = ref[: -len(_SUFFIX)]
        if target not in datatypes:
            ranges.append(target)
    if not ranges:
        return None
    return Nested(
        name=name,
        ranges=tuple(dict.fromkeys(ranges)),
        description=(definition.get("description") or "").strip(),
    )


def _parents_of(schema: dict) -> tuple[str, ...]:
    above: list[str] = []
    for entry in schema.get("allOf") or []:
        ref = entry.get("$ref", "") if isinstance(entry, dict) else ""
        if isinstance(ref, str) and ref.endswith(_SUFFIX):
            above.append(ref[: -len(_SUFFIX)])
    return tuple(above)


def _declared_slots(schema: dict, raw: dict[str, dict], datatypes: dict[str, DataType]) -> tuple[Slot, ...]:
    """The literal-valued properties a class declares.

    A property that also embeds an object is not one of these: ``address`` is
    ``Text`` or a ``PostalAddress``, and counting it among the literals puts
    it down as an array of strings with the address nowhere. Over the
    collection the rule moves 99 declarations out of the literals, ``address``
    and ``amount`` among them, and it narrows the describable pool with them,
    since a class whose declared slots fall below three is no longer one a
    document can be built from.
    """
    found: list[Slot] = []
    for name, definition in (schema.get("properties") or {}).items():
        if not isinstance(definition, dict) or _nested_for(name, definition, datatypes) is not None:
            continue
        slot = _slot_for(name, definition, raw, datatypes)
        if slot is not None:
            found.append(slot)
    return tuple(found)


def _reads_as_link(name: str, definition: dict, raw: dict[str, dict], datatypes: dict[str, DataType]) -> bool:
    """Whether the loader reads this property as a reference to an entity.

    A property that resolves to a literal is never one, however many node
    targets its range also offers. ``logo`` is a ``URL`` or a reference to an
    ``ImageObject`` and a document stating the URL satisfies it, so it stays
    a slot and the corpus never asks for it both ways.
    """
    return _link_for(name, definition) is not None and _slot_for(name, definition, raw, datatypes) is None


def _declared_links(schema: dict, raw: dict[str, dict], datatypes: dict[str, DataType]) -> tuple[Link, ...]:
    """The node-valued properties a class declares, by :func:`_reads_as_link`."""
    found: list[Link] = []
    for name, definition in (schema.get("properties") or {}).items():
        if not isinstance(definition, dict) or not _reads_as_link(name, definition, raw, datatypes):
            continue
        link = _link_for(name, definition)
        if link is not None:
            found.append(link)
    return tuple(found)


def _declared_nested(schema: dict, raw: dict[str, dict], datatypes: dict[str, DataType]) -> tuple[Nested, ...]:
    """The object-valued properties a class declares.

    A property already read as a link is not one of these. ``location``
    offers an IRI to a ``Place`` beside an embedded ``PostalAddress``, and 50
    declarations in the collection are shaped that way; reading them as
    embeddings would take the relations the linked corpus is drawn from out
    of :attr:`SchemaClass.own_links`.

    That leaves a cycle to break, because the three pairwise rules close on
    each other: a literal outranks a link, an embedding outranks a literal,
    and a link outranks an embedding. Seven declarations hit all three at
    once, ``associatedDisease`` among them, which is a ``URL``, a reference
    to a ``MedicalCondition`` and an embedded ``PropertyValue``. They are
    read as embeddings, and the reason is that the first rule has already
    fired: a property offering a literal is not a link, so reading it as an
    embedding takes nothing out of the relations and only moves it out of the
    literals, which is what the second rule asks for.
    """
    found: list[Nested] = []
    for name, definition in (schema.get("properties") or {}).items():
        if not isinstance(definition, dict) or _reads_as_link(name, definition, raw, datatypes):
            continue
        nested = _nested_for(name, definition, datatypes)
        if nested is not None:
            found.append(nested)
    return tuple(found)


COLLECTION_ROOTS = ("ItemList", "ListItem")
"""The classes whose descendants hold members rather than describe a thing.

Two names and not a list of collections, because the list is the hierarchy's
to produce: every collection schema.org has is a subclass of one of these, and
naming ``BreadcrumbList``, ``OfferCatalog``, ``HowToStep`` and the rest here
would be a list that goes stale the next time the vocabulary grows. Over the
pinned collection the closure is 11 classes.

They are roots and not a derived property because nothing else in the
projection separates a collection from a thing. The generated schemas annotate
a mixed range with ``[value-type]`` and ``[entity]`` and call ``ItemList`` an
entity, which is true and not the distinction wanted: an ingredient is an
entity too, and the question is whether the property's target is the
ingredient or the list the ingredient sits in.
"""

_RECOMMENDED_TYPE = re.compile(r"recommended type[^.]*?'([A-Za-z]+)'")
"""Where schema.org states which of several literals a property means.

``QuantitativeValue.value`` offers a ``Boolean``, a ``Number`` and a ``Text``
and its description says "the recommended type for values is 'Number'". That
sentence is the vocabulary's own answer to the question the range leaves open,
so it is read rather than guessed at.
"""


def _descendants_of(roots: Collection[str], parents: Mapping[str, tuple[str, ...]]) -> frozenset[str]:
    """The named classes and everything that inherits from them."""
    children: dict[str, list[str]] = {}
    for name, above in parents.items():
        for parent in above:
            children.setdefault(parent, []).append(name)
    found: set[str] = set()
    queue = [name for name in roots if name in parents]
    while queue:
        current = queue.pop()
        if current in found:
            continue
        found.add(current)
        queue.extend(children.get(current, ()))
    return frozenset(found)


def _ancestry(name: str, parents: Mapping[str, tuple[str, ...]]) -> set[str]:
    """Every class this one inherits from, however many parents it has."""
    found: set[str] = set()
    queue = list(parents.get(name, ()))
    while queue:
        current = queue.pop()
        if current in found or current not in parents:
            continue
        found.add(current)
        queue.extend(parents.get(current, ()))
    return found


def _reachable(item: _Ranged, ruled_out: Collection[str]) -> _Ranged | None:
    """The same property without the targets a gate ruled out, or nothing left."""
    kept = tuple(target for target in item.ranges if target not in ruled_out)
    return replace(item, ranges=kept) if kept else None


def _preferred_slot(offered: tuple[Slot, ...], datatypes: dict[str, DataType]) -> Slot:
    """Which of several surviving literals a property is read as.

    The one the description recommends, where schema.org states a
    recommendation and the range offers it. Otherwise the narrowest numeric
    branch, because a range listing a ``Number`` beside a ``Text`` is saying
    the property carries a quantity that may also be written out, and reading
    it as text makes every magnitude in the corpus a string. Otherwise the
    first, which is what the loose rule answers and leaves the reading where it
    was.
    """
    named = _RECOMMENDED_TYPE.search(offered[0].description)
    if named is not None:
        datatype = datatypes.get(named.group(1))
        if datatype is not None:
            recommended = next((slot for slot in offered if slot.kind is _kind_of(datatype)), None)
            if recommended is not None:
                return recommended
    for kind in (Kind.INTEGER, Kind.NUMBER):
        numeric = next((slot for slot in offered if slot.kind is kind), None)
        if numeric is not None:
            return numeric
    return offered[0]


def _strict_declarations(
    schema: dict,
    raw: dict[str, dict],
    datatypes: dict[str, DataType],
    *,
    collections: frozenset[str],
    ancestors: frozenset[str],
) -> tuple[tuple[Slot, ...], tuple[Link, ...], tuple[Nested, ...]]:
    """The three declared sets at once, under the stricter reading rule.

    One pass and not three, because the stricter rule decides the three
    together. The loose rule resolves each pair on its own and the three
    pairwise answers close into a cycle, which :func:`_declared_nested`
    describes and breaks by hand.

    A property offering one reading keeps it, whatever its targets are.
    ``HowTo.supply`` points at a ``HowToSupply`` and nothing else, and a gate
    that fired here would leave the property unreadable rather than better
    read. So the gates run only where the range offers a choice, which is 206
    of the collection's 3,101 declarations.

    Where it does offer a choice, two targets are ruled out first. A
    collection is one: ``Recipe.recipeIngredient`` is a reference to an
    ``ItemList`` or an embedded ``PropertyValue``, and an ingredient is the
    property value rather than the list it is a member of. An ancestor of the
    class declaring the property is the other: ``QuantitativeValue.value``
    embeds a ``StructuredValue``, which would nest a thing inside its own kind,
    and over the collection that rules out 7 embedding branches of 377, so it
    is surgical rather than sweeping.

    What survives is read as a link, else an embedding, else a literal. A
    reference names an entity the answer states in full somewhere else and an
    embedding has to carry one in place, so where a range offers both, the
    reference is the cheaper true answer.

    That last order is where the two rules part company most widely, and it is
    worth stating in numbers. The loose rule resolves a reference against a
    literal the other way round, so ``logo`` is read as the ``URL`` it also
    admits and never as the ``ImageObject``; 57 declarations move from a
    literal to a reference here, against 7 from an embedding to a reference, 3
    from an embedding to a literal and 1 the other way. 69 of the 206 are read
    differently in all.
    """
    ruled_out = collections | ancestors
    slots: list[Slot] = []
    links: list[Link] = []
    nested: list[Nested] = []
    for name, definition in (schema.get("properties") or {}).items():
        if not isinstance(definition, dict):
            continue
        literals = _literal_slots(name, definition, raw, datatypes)
        link = _link_for(name, definition)
        embed = _nested_for(name, definition, datatypes)
        ambiguous = sum((bool(literals), link is not None, embed is not None)) > 1
        if ambiguous:
            link = _reachable(link, ruled_out) if link is not None else None
            embed = _reachable(embed, ruled_out) if embed is not None else None
        # What survives the gates is read in the order the loose rule already
        # uses: an embedding, else a literal, else a link. The gates are the
        # whole of the difference, so a property neither gate touches reads as
        # it reads today. Reordering link against literal here would move 57
        # declarations on no evidence: `logo` would become an `ImageObject`
        # where the `URL` it also admits is what a page carries, and none of
        # the properties whose right answer is known constrains that pair.
        if embed is not None:
            nested.append(embed)
        elif literals:
            slots.append(_preferred_slot(literals, datatypes) if ambiguous else literals[0])
        elif link is not None:
            links.append(link)
    return tuple(slots), tuple(links), tuple(nested)


def load_classes(
    directory: Path,
    *,
    patches: Sequence[Path] | None = None,
    strict_readings: bool = False,
) -> list[SchemaClass]:
    """Read the corpus, resolving each class's effective set of slots.

    The parent chain is followed for the same reason ``load_kinds`` follows it
    for units. A subclass declares only what it adds, so reading the declared
    properties alone would leave ``Book`` without a name and ``Restaurant``
    without an address, and both of those are what a document about one
    actually says.

    Whether a slot was declared or inherited is kept, because it decides what
    a task should be built from: every class inherits the same Thing-level
    properties, so those identify nothing.

    Links are resolved the same way and kept beside the slots rather than
    among them, because the two are graded differently and a draw has to ask
    for one or the other.

    Nested objects are the third set, resolved and kept apart for the same
    reason. A property holds a literal, a reference or an object, and two
    readings are not enough to place the third: with only the first two,
    ``address`` comes out an array of strings and the ``PostalAddress`` it
    also admits comes out nowhere.

    ``patches`` are directories of class schemas merged over the source on a
    name match, in order. They are a collection like the source and named the
    same way, so a profile is read the way a corpus is read: a file per class,
    titled with the class. A patch file whose class the source does not hold
    adds that class. ``None`` takes whatever the environment or the shipped
    preference declares, which is how every caller got it before it was a
    parameter.

    ``strict_readings`` reads a property whose range offers a choice by
    :func:`_strict_declarations` instead. Off by default, and that is the whole
    reason it is a parameter: every result so far was measured against the
    loose reading, and moving it silently would put the numbers taken before it
    and the numbers taken after it into one population with nothing in the
    record saying which was which. A run declares it through
    :attr:`~oold_llm_bench.runner.config.Condition.strict_readings`.
    """
    raw = {}
    for path in sorted(directory.glob("*.schema.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        raw[schema.get("title") or path.stem] = schema
    # The vendored collection stays byte-exact and the preference is merged
    # over it, so what this package means by schema.org is a document rather
    # than a set of constants nothing outside it can read. The chain goes in
    # with it: a class refining a property it inherits has nothing of its own
    # to merge onto until the member it means is resolved.
    lineage = {name: _parents_of(schema) for name, schema in raw.items()}
    # Rules first, per-class files over them: a rule says what holds of a kind
    # of class and a file says what holds of one, so the file is the more
    # specific statement and wins where both reach.
    held = preferences.resolve(raw, lineage, None if patches is None else tuple(patches))
    # Read before the merge: afterwards a member the patch removed and one
    # that was never there are the same thing. Beside it, what the collection
    # itself declares removed, which is how a profile written back out as a
    # collection states the one thing a merged document cannot.
    gone = _both(preferences.suppressed(held), preferences.stated_suppressions(raw))
    raw = preferences.apply(raw, held, lineage)

    parents = {name: _parents_of(schema) for name, schema in raw.items()}
    datatypes = _resolve_datatypes(raw)
    if strict_readings:
        collections = _descendants_of(COLLECTION_ROOTS, parents)
        read = {
            name: _strict_declarations(
                schema,
                raw,
                datatypes,
                collections=collections,
                ancestors=frozenset(_ancestry(name, parents)),
            )
            for name, schema in raw.items()
        }
        slots = {name: declared[0] for name, declared in read.items()}
        links = {name: declared[1] for name, declared in read.items()}
        nested = {name: declared[2] for name, declared in read.items()}
    else:
        slots = {name: _declared_slots(schema, raw, datatypes) for name, schema in raw.items()}
        links = {name: _declared_links(schema, raw, datatypes) for name, schema in raw.items()}
        nested = {name: _declared_nested(schema, raw, datatypes) for name, schema in raw.items()}

    # Off the patch and off the merged schemas both. A profile written back
    # out as a collection carries its keywords on the classes and properties
    # themselves, and a loader reading only the patch would hand a stored
    # catalogue back with its entity boundary and its cardinality gone.
    single = preferences.named(held, preferences.SINGLE) | preferences.flagged(raw, preferences.SINGLE)
    many = preferences.named(held, preferences.MANY) | preferences.flagged(raw, preferences.MANY)
    stated = preferences.roots(held) + preferences.marked(raw, preferences.WRITTEN_INSIDE)
    inside = nested_classes(parents, tuple(dict.fromkeys(stated)))
    links, nested = _inline_blacklisted(links, nested, inside)

    return [
        SchemaClass(
            name=name,
            slots=tuple(
                replace(slot, single=slot.name in single) for slot in _effective(name, parents, slots, absent=gone)
            ),
            links=tuple(
                replace(link, many=link.name in many) for link in _effective(name, parents, links, absent=gone)
            ),
            nested=tuple(
                replace(item, single=item.name in single) for item in _effective(name, parents, nested, absent=gone)
            ),
            parents=parents.get(name, ()),
            required=tuple(schema.get("required") or ()),
            label=(schema.get("title") or name).strip(),
            description=(schema.get("description") or "").strip(),
            iri=str(schema.get("x-oold-iri") or ""),
            written_inside=name in inside,
        )
        for name, schema in raw.items()
        if name not in datatypes
    ]


def _both(patched: dict[str, frozenset[str]], stated: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
    """Two readings of the same claim, unioned per class."""
    return {name: patched.get(name, frozenset()) | stated.get(name, frozenset()) for name in {**patched, **stated}}


def nested_classes(parents: Mapping[str, tuple[str, ...]], roots: tuple[str, ...] = NESTED_ROOTS) -> frozenset[str]:
    """Every class ``roots`` reaches, the roots included.

    ``roots`` defaults to the shipped profile's, so a caller holding only a
    parent map keeps working. A caller that loaded another profile passes its
    roots, because the answer is the profile's and not the module's.
    """
    return _descendants_of(roots, parents)


def _inline_blacklisted(
    links: dict[str, tuple[Link, ...]],
    nested: dict[str, tuple[Nested, ...]],
    nested_names: frozenset[str],
) -> tuple[dict[str, tuple[Link, ...]], dict[str, tuple[Nested, ...]]]:
    """Move a reference to a nested class into the nested set.

    The projection decides reference against nesting from the range's place
    in the hierarchy, which answers a different question: whether the value is
    structured, not whether it is a thing. This answers the one the graph
    asks, and a property pointing only at nested classes stops being an edge.

    A mixed range keeps both. ``HowTo.step`` reaches a ``HowToStep``, which is
    part of the recipe stating it, and a ``CreativeWork``, which is a work in
    its own right: a recipe whose step is another recipe still links to it,
    and the same property embeds the steps it owns.
    """
    kept: dict[str, tuple[Link, ...]] = {}
    embedded: dict[str, list[Nested]] = {name: list(items) for name, items in nested.items()}
    for owner, items in links.items():
        stays: list[Link] = []
        for link in items:
            inside = tuple(name for name in link.ranges if name in nested_names)
            outside = tuple(name for name in link.ranges if name not in nested_names)
            if inside:
                embedded.setdefault(owner, []).append(
                    Nested(name=link.name, ranges=inside, description=link.description)
                )
            if outside or not link.ranges:
                stays.append(replace(link, ranges=outside) if inside else link)
        kept[owner] = tuple(stays)
    return kept, {name: tuple(items) for name, items in embedded.items()}


def _effective(
    name: str,
    parents: dict[str, tuple[str, ...]],
    declared: dict[str, tuple[_Property, ...]],
    seen: frozenset[str] = frozenset(),
    absent: Mapping[str, frozenset[str]] | None = None,
) -> tuple[_Property, ...]:
    """A class's own properties, followed by the ones it takes from above.

    Slots, links and nested objects are inherited by the same rule, so one
    walk serves all three. A name a class declares itself always wins over
    the ancestor's, and everything that arrives from above is marked so a
    draw can prefer what the class says about itself.
    """
    gone = (absent or {}).get(name, frozenset())
    merged = [item for item in declared.get(name, ()) if item.name not in gone]
    taken = {item.name for item in merged} | set(gone)
    for parent in parents.get(name, ()):
        if parent in seen or parent not in declared:
            continue
        for item in _effective(parent, parents, declared, seen | {name}, absent):
            if item.name in taken:
                continue
            taken.add(item.name)
            merged.append(replace(item, inherited=True))
    return tuple(merged)


def describable_classes(classes: list[SchemaClass], min_own_slots: int = 0) -> list[SchemaClass]:
    """The classes a catalogue offers and a schema is enforced over.

    Every class by default. A class that declares no property of its own is
    still a better answer than its parent: it carries its own description, and
    where it narrows an inherited property's description or range that is a
    difference the answer turns on. Withholding it asks the model to choose
    between classes while hiding the specific one.

    It is also the only way the schema can express what some properties range
    over. ``Recipe.recipeIngredient`` ranges over ``ItemList`` and
    ``HowTo.supply`` over ``HowToSupply``; both declare nothing of their own,
    so a filter on declared slots removes the targets and leaves a link that
    can never be pinned to anything.

    ``min_own_slots`` is kept for a caller that wants the narrower pool, and
    the draw is not that caller: a document has to be built from a class that
    declares enough to distinguish it from its parent, and the draw narrows to
    those itself rather than having the whole catalogue narrowed for it.
    """
    return [cls for cls in classes if len(cls.own_slots) >= min_own_slots]


def form_of(slot: Slot) -> Form:
    return _FORM_BY_KIND[slot.kind]


def legible_slots(cls: SchemaClass) -> tuple[Slot, ...]:
    """The slots a value can point at without a label on it.

    Declared slots only, and judged against the declared slots alone, because
    the catalogue entry lists exactly those and they are the alternatives the
    prompt offers. Two slots of one form are both dropped rather than one kept:
    which of the pair a value belongs to is then a coin toss, and a task whose
    gold answer is arguable measures the annotator.

    Enumerations are compared by their members and not by the fact that both
    are enumerations. Two closed lists that never meet leave a member pointing
    at one slot, which is the whole reason the enumeration is worth having.
    """
    declared = cls.own_slots[:CATALOGUE_SLOTS]
    plain = [slot for slot in declared if slot.kind is not Kind.ENUM]
    enums = [slot for slot in declared if slot.kind is Kind.ENUM]
    alone = {form_of(slot) for slot in plain if sum(form_of(s) is form_of(slot) for s in plain) == 1}
    kept: list[Slot] = []
    for slot in declared:
        if slot.kind is Kind.ENUM:
            members = set(slot.choices)
            if members and not any(o.name != slot.name and members & set(o.choices) for o in enums):
                kept.append(slot)
        elif form_of(slot) in alone:
            kept.append(slot)
    return tuple(kept)


def _holds(offered: Slot, wanted: Slot) -> bool:
    """Whether a value written for ``wanted`` could be read as ``offered``."""
    if wanted.kind is Kind.ENUM:
        return offered.kind is Kind.ENUM and bool(set(offered.choices) & set(wanted.choices))
    return offered.kind is not Kind.ENUM and form_of(offered) is form_of(wanted)


def _assignable(wanted: tuple[Slot, ...], offered: tuple[Slot, ...]) -> bool:
    if not wanted:
        return True
    head, rest = wanted[0], wanted[1:]
    return any(
        _holds(slot, head) and _assignable(rest, offered[:index] + offered[index + 1 :])
        for index, slot in enumerate(offered)
    )


def identifying_sets(
    cls: SchemaClass,
    classes: list[SchemaClass],
    n_slots: int = 3,
) -> tuple[tuple[Slot, ...], ...]:
    """The slot sets whose forms fit this class and no other on offer.

    The analogue of :func:`~oold_llm_bench.corpus.quantities.unit_identifiable`
    for a corpus whose classes differ in their properties rather than in one
    enumeration. A document that names no class is answerable only where the
    forms it states rule every other class out, so the sets that do not are
    never drawn.

    Compared on the enumerations' members meeting rather than on the member a
    draw happened to take, so whether a set identifies its class is a fact
    about the corpus and not about the seed.
    """
    legible = legible_slots(cls)
    if len(legible) < n_slots:
        return ()
    others = [other for other in classes if other.name != cls.name]
    return tuple(
        wanted
        for wanted in combinations(legible, n_slots)
        if not any(_assignable(wanted, other.own_slots[:CATALOGUE_SLOTS]) for other in others)
    )


def designating_slots(cls: SchemaClass) -> tuple[Slot, ...]:
    """The slots whose value can stand in a sentence as the name of an entry.

    What a linked document needs of its target: a reader is sent to another
    record by a value, and finds it by seeing the same value on that record.
    The value therefore has to read as an appellation, and of the eleven kinds
    only text does. "The entry filed as 8852" is a record number, "as
    2008-11-05" is a filing date, "as Hardcover" is a category and "as true"
    is not a phrase; each of those sends a reader somewhere other than the
    entry it meant.

    Code-like text goes with them, by the rule :data:`_CODE_HINTS` already
    states. "The entry filed as AB-12345" names a catalogue number rather than
    a thing, and a designator that reads as an identifier invites an answer
    that copies it as the link's value instead of resolving it, which is the
    one failure this mode exists to separate from a correct link.

    Declared slots only, as :func:`legible_slots` takes them and for the same
    reason: ``name`` is on every class, so a document that named its entries
    by it would be naming Things.
    """
    return tuple(slot for slot in cls.own_slots[:CATALOGUE_SLOTS] if slot.kind is Kind.TEXT and not _is_code(slot))


def resolvable_links(cls: SchemaClass, classes: list[SchemaClass]) -> tuple[tuple[Link, SchemaClass], ...]:
    """Each of this class's links paired with a target a document can name.

    One entry per range, because a union range is several drawable pairs and
    collapsing it to the first would lose the rest. A range that names no
    class in ``classes`` is dropped: the target has to be an entity the
    document actually writes down, or the link reaches nothing on the page.
    """
    by_name = {other.name: other for other in classes}
    return tuple(
        (link, target)
        for link in cls.own_links
        for name in link.ranges
        if (target := by_name.get(name)) is not None and designating_slots(target)
    )


def linked_classes(classes: list[SchemaClass]) -> list[SchemaClass]:
    """The classes a linked document can be built from.

    The analogue of :func:`implied_classes` and of
    :func:`~oold_llm_bench.corpus.quantities.writable`: the price of the mode
    is paid in the pool, where it can be counted, rather than in a ceiling
    that moves per document.

    Measured over the 122 describable classes of the schema.org corpus: 87
    carry a slot that can name them, 62 declare a link whose range is one of
    those 87, and those 62 are the pool. The 524 declared links between them
    yield 397 drawable pairs over 38 distinct targets.

    A class written inside another is not one of them, however many links it
    declares. `HowToSupply` says what a procedure consumes and is never an
    entity a document is about, so a drawn pair sourced from one describes
    nothing: it entered this pool only because refining an inherited property
    makes a class declare it, which is a statement about the vocabulary and
    not about what a document can be.
    """
    return [cls for cls in classes if not cls.written_inside and resolvable_links(cls, classes)]


def value_object_classes(classes: list[SchemaClass], pool: list[SchemaClass] | None = None) -> tuple[str, ...]:
    """The classes this collection only ever writes inside another one.

    The target of at least one embedding and of no link. ``PostalAddress``
    stands in the ``address`` of whoever lives there and no property anywhere
    declares a reference to one, so there is no document in which an address
    is a thing the page points at. That is the collection's own statement
    about the class, which is why it is derived rather than listed: a list
    would be a reading of what the names sound like.

    ``pool`` is the set a catalogue may offer and defaults to ``classes``. The
    ranges are gathered over the whole collection either way, because a class
    is embedded by whoever embeds it and most of those holders are too thin to
    be describable. ``Energy`` and ``UnitPriceSpecification`` are embedded
    only by classes no catalogue offers, and gathering over the pool alone
    would miss both.

    Measured over the 108 describable classes of this collection: 17 are value
    objects, 56 are the target of a link somewhere, and 35 are neither,
    ``Article``, ``Book``, ``Flight`` and ``JobPosting`` among them. That
    third set is why the test asks for an embedding and not for the absence of
    a link: nothing points at an ``Article`` either, and keeping link targets
    alone would drop 35 classes that no other route reaches.

    The two sets do not meet here, no class in the collection being both
    embedded and pointed at. The second half of the test therefore removes
    nothing today, and it is in the test because a class a page can point at
    is reachable as an answer whether or not something also embeds it.
    """
    embedded = {target for cls in classes for item in cls.nested for target in item.ranges}
    pointed_at = {target for cls in classes for link in cls.links for target in link.ranges}
    candidates = classes if pool is None else pool
    return tuple(sorted({cls.name for cls in candidates if cls.name in embedded and cls.name not in pointed_at}))


def implied_classes(
    classes: list[SchemaClass],
    n_slots: int = 3,
    against: list[SchemaClass] | None = None,
) -> list[SchemaClass]:
    """The classes an implied document can be built from.

    ``against`` is the catalogue the answer has to be told apart from, which is
    wider than the pool whenever part of the corpus is held out of the draw. It
    defaults to ``classes``, the case where every offered class is also a
    possible answer.

    Measured over the 122 describable classes of the schema.org corpus: 24
    keep three slots a value can point at, 19 of those also name themselves,
    and at four slots both numbers fall to 5. That is the price of the mode and
    it is a pool statistic rather than a ceiling, which is why the slots it
    drops are dropped here instead of being drawn and forgiven later.
    """
    catalogue = classes if against is None else against
    return [cls for cls in classes if identifying_sets(cls, catalogue, n_slots)]


_RENAME_SALT = "oold-llm-bench/schemaorg"


def opaque_name(name: str, prefix: str, salt: str = _RENAME_SALT) -> str:
    """A stable opaque identifier for one schema.org name.

    Derived from the name and not from the task seed. A per-task renaming
    would give one class a different identifier in every document, so a
    catalogue could not be shared across a task set and each arm would be
    measured against a moving target.

    The shape follows Wikidata's, ``Q`` for a class and ``p`` for a property,
    because that is an opaque vocabulary a community actually uses. Reusing
    its shape keeps the renamed arm looking at something real instead of at an
    obviously artificial scramble.
    """
    digest = hashlib.blake2s(f"{salt}:{name}".encode(), digest_size=5).hexdigest()
    return f"{prefix}{digest}"


def class_identifier(name: str, variant: Variant) -> str:
    return name if variant is Variant.NATIVE else opaque_name(name, "Q")


def property_identifier(name: str, variant: Variant) -> str:
    return name if variant is Variant.NATIVE else opaque_name(name, "p")


def rename_map(names: list[str], prefix: str, salt: str = _RENAME_SALT) -> dict[str, str]:
    """Opaque identifiers for a set of names, refusing a collision.

    Two names folded onto one identifier would silently merge two classes into
    one answer, and the score would look like a class error that never
    happened. Forty bits over a corpus of a few thousand names makes this
    unlikely, which is exactly why it has to be checked rather than assumed.
    """
    mapping: dict[str, str] = {}
    taken: dict[str, str] = {}
    for name in names:
        identifier = opaque_name(name, prefix, salt)
        clash = taken.get(identifier)
        if clash is not None and clash != name:
            raise ValueError(f"opaque identifier {identifier} is claimed by both {clash} and {name}")
        taken[identifier] = name
        mapping[name] = identifier
    return mapping


_GIVEN = (
    "Cal",
    "Ner",
    "Vol",
    "Hes",
    "Mar",
    "Tor",
    "Brin",
    "Sel",
    "Qar",
    "Fen",
    "Oss",
    "Lin",
    "Dav",
    "Rho",
    "Mick",
    "Tav",
)
_ENDING = (
    "der",
    "vin",
    "ast",
    "ric",
    "mon",
    "quel",
    "ton",
    "rith",
    "vale",
    "dros",
    "mer",
    "lin",
    "bec",
    "nor",
    "sen",
    "tay",
)
_LETTERS = "BCDFGHJKLMNPQRSTVWXZ"

_CODE_HINTS = ("isbn", "issn", "ismn", "iswc", "sku", "gtin", "duns", "code", "number", "serial")
"""Property names whose text value is an identifier rather than a name.

Matched on the name because the schema does not say it: ``isbn`` and
``alternateName`` are both ``Text``. Getting one wrong costs nothing that
matters, since the corpus defines its own ground truth, but "the isbn is
Calder Wynn" reads as a generation artefact and invites a model to treat the
whole document as noise.
"""


def _word(rng: random.Random) -> str:
    return rng.choice(_GIVEN) + rng.choice(_ENDING)


def _proper_noun(rng: random.Random) -> str:
    return f"{_word(rng)} {_word(rng)}"


def _code(rng: random.Random) -> str:
    letters = "".join(rng.choice(_LETTERS) for _ in range(2))
    return f"{letters}-{rng.randrange(10000, 99999)}"


def _slug(rng: random.Random) -> str:
    return _word(rng).lower()


def _is_code(slot: Slot) -> bool:
    lowered = slot.name.lower()
    return any(hint in lowered for hint in _CODE_HINTS)


_NAME_TOKENS = frozenset({
    "name",
    "surname",
    "nickname",
    "alias",
    "pseudonym",
    "epithet",
    "honorific",
    "title",
    "headline",
    "label",
    "brand",
    "byline",
    "author",
    "creator",
    "founder",
    "publisher",
    "provider",
    "manufacturer",
    "owner",
    "seller",
    "vendor",
    "sponsor",
})
"""Name tokens, for the text slots whose value really is an appellation.

Matched on a camel-case token and not a substring, because ``width`` contains
"id" and ``surname`` contains "name" and only one of those is intended.
"""


def _tokens(name: str) -> list[str]:
    """``paymentMethodId`` as ``payment method id``, so a hint can be exact."""
    return [token.lower() for token in re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|\d+", name)]


def _is_name(slot: Slot) -> bool:
    return bool(set(_tokens(slot.name)) & _NAME_TOKENS)


def _phrase(rng: random.Random) -> str:
    """A text value that cannot be read as the name of a thing.

    Lower case and hyphenated, so it has the form of a category token. That is
    the whole purpose: a reader can tell it from an appellation at a glance,
    and a model asked which entities a document describes will not offer it as
    one.

    Drawn from the same 65,536 combinations the appellation form uses, so the
    collision arithmetic :func:`_refuse_a_shared_designator` relies on is
    unchanged.
    """
    return f"{_word(rng).lower()}-{_word(rng).lower()}"


def _text_value(slot: Slot, rng: random.Random, *, appellation: bool = False) -> str:
    """Values are invented, not borrowed from the world.

    A value a model can guess from what it already knows does not measure
    reading, which is the same reason the quantity corpus draws its magnitudes
    at random instead of quoting real measurements.

    Two words at most, and never a clause. A value that runs on has no
    boundary a reader can point at inside a sentence, and a task whose gold
    value is arguable measures the annotator.

    Three forms, and which one a slot takes is decided by its name, because the
    schema does not say: ``isbn`` and ``alternateName`` are both ``Text``. A
    code where the name says identifier, an appellation where it says name,
    and a category token everywhere else.

    **The default is the category token and not the appellation.** With the
    appellation as default, ``award`` reads "Rhosen Linlin", ``asin`` reads
    "Davquel Ossder" and ``accessibilityAPI`` reads as a person's name: over
    120 linked tasks, 45 per cent of all literal values come out as two
    capitalised words across 94 distinct slots. A document whose values all
    read as names does not let a reader tell a value from the designator of a
    linked entity, and a detect step duly returns one entity per name-shaped
    value: 46 of 49 extra entities over 30 documents have a literal for their
    mention.

    ``appellation`` overrides the name rule for the one slot a draw designates
    its target by. That value has to read as an appellation whatever the slot
    is called, because the document names the target by it, and it is the only
    text on the page that should.
    """
    if _is_code(slot):
        return _code(rng)
    if appellation or _is_name(slot):
        return _proper_noun(rng)
    return _phrase(rng)


_VALUE_BY_KIND: dict[Kind, Callable[[random.Random], Scalar]] = {
    Kind.BOOLEAN: lambda rng: rng.choice((True, False)),
    Kind.INTEGER: lambda rng: rng.randrange(2, 9999),
    Kind.NUMBER: lambda rng: round(rng.uniform(0.5, 5000.0), 2),
    Kind.DATE: lambda rng: _date(rng),
    Kind.DATETIME: lambda rng: f"{_date(rng)}T{_clock(rng)}Z",
    Kind.TIME: lambda rng: _clock(rng),
    Kind.DURATION: lambda rng: f"PT{rng.randrange(1, 23)}H{rng.randrange(1, 59)}M",
    Kind.URL: lambda rng: f"https://{_slug(rng)}.example.org/{_slug(rng)}",
    Kind.EMAIL: lambda rng: f"{_slug(rng)}@{_slug(rng)}.example.org",
}


def _value_for(slot: Slot, rng: random.Random, *, appellation: bool = False) -> Scalar:
    """One value for one slot.

    A boolean has two values and a small enumeration has a handful, so two
    unrelated documents agree on such a slot now and then and an answer copied
    from the wrong document does not always score exactly zero. Measured over
    900 pairs the floor is zero in 894 and never above 0.25. That is a
    property of the value space and not of the generator, so it is stated
    rather than engineered away: suppressing the closed-vocabulary slots would
    remove the ones the enumeration makes worth asking about.

    :attr:`Labelling.IMPLIED` sits higher, because its pool is 19 classes and
    two thirds of what it draws is an enumeration. Measured over 120 pairs the
    floor is zero in 117, 0.33 in two and 0.67 in one. Same cause, and the
    same reason for leaving it: the mode exists because the enumerations are
    what a schema can still say.
    """
    if slot.kind is Kind.ENUM:
        return rng.choice(slot.choices)
    maker = _VALUE_BY_KIND.get(slot.kind)
    return maker(rng) if maker is not None else _text_value(slot, rng, appellation=appellation)


def _date(rng: random.Random) -> str:
    return f"{rng.randrange(1998, 2025)}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"


def _clock(rng: random.Random) -> str:
    return f"{rng.randrange(0, 24):02d}:{rng.randrange(0, 60):02d}:{rng.randrange(0, 60):02d}"


@dataclass(frozen=True)
class Entity:
    """One instance to be written down, before anything decides how."""

    key: str
    cls: SchemaClass
    values: tuple[tuple[Slot, Scalar], ...]
    edges: tuple[Edge, ...] = ()
    """The links this entity asserts, empty for every unlinked draw."""


def seed_values(
    cls: SchemaClass,
    rng: random.Random,
    n_slots: int,
    must_include: Slot | None = None,
) -> tuple[tuple[Slot, Scalar], ...]:
    """Fill a class's slots with values drawn from one seeded generator.

    Declared slots are taken before inherited ones, and the slots are then
    ordered as the schema declares them so the document reads as a record
    rather than as a shuffle. Two slots whose names fold onto the same graded
    property would be one answer with two values, so the second is dropped.

    ``must_include`` pins one slot into the draw. A linked document names its
    target by a value the target's own record has to show, so which slot that
    value comes from cannot be left to the sample.

    The pool is capped at :data:`CATALOGUE_SLOTS`. That is a choice about
    what a generated document says, not about what a catalogue dumps, which
    truncates nothing unless a caller asks it to. Drawing past the cap put
    expected fields outside the schema the arm was given, so tasks were
    unanswerable under a union before a model saw them and every
    union-against-flat figure was biased against the union. The implied mode
    never had it, because `legible_slots` caps first.
    """
    pool = list(cls.own_slots[:CATALOGUE_SLOTS])
    if len(pool) < n_slots:
        pool += [slot for slot in cls.slots if slot.inherited][: max(0, CATALOGUE_SLOTS - len(pool))]
    if len(pool) < n_slots:
        raise ValueError(f"{cls.name} offers {len(pool)} slots, asked for {n_slots}")

    chosen: list[Slot] = []
    taken: set[str] = set()
    if must_include is not None:
        chosen.append(must_include)
        taken.add(normalise_property(must_include.name))
    for slot in rng.sample(pool, len(pool)):
        graded = normalise_property(slot.name)
        if graded in taken:
            continue
        taken.add(graded)
        chosen.append(slot)
        if len(chosen) == n_slots:
            break
    if len(chosen) < n_slots:
        raise ValueError(f"{cls.name} offers {len(chosen)} distinct slots, asked for {n_slots}")

    order = {slot.name: index for index, slot in enumerate(cls.slots)}
    chosen.sort(key=lambda slot: order.get(slot.name, len(order)))
    naming = must_include.name if must_include is not None else None
    return tuple((slot, _value_for(slot, rng, appellation=slot.name == naming)) for slot in chosen)


def implied_values(
    cls: SchemaClass,
    rng: random.Random,
    n_slots: int,
    against: list[SchemaClass],
) -> tuple[tuple[Slot, Scalar], ...]:
    """Fill a slot set that names this class and no other in ``against``.

    The slots stay in the order they were drawn rather than being sorted into
    the class's declaration order. With no label on a value its position is the
    only other channel there is, and a document that states its values in
    schema order hands back a key this mode exists to withhold.
    """
    usable = identifying_sets(cls, against, n_slots)
    if not usable:
        raise ValueError(f"{cls.name} offers no {n_slots} slots that tell it apart from the rest of the catalogue")
    return tuple((slot, _value_for(slot, rng)) for slot in rng.choice(usable))


def draw(
    classes: list[SchemaClass],
    rng: random.Random,
    n_entities: int,
    n_slots: int,
    labelling: Labelling = Labelling.NAMED,
    against: list[SchemaClass] | None = None,
    linked: bool = False,
    named: bool = False,
) -> list[Entity]:
    """Choose the classes and fill their slots, before any prose exists.

    Split from rendering so one draw can be written down twice. The native and
    the renamed document have to carry identical values, or the contrast
    between them measures the values as well as the vocabulary.

    Under :attr:`Labelling.IMPLIED` the class has to be recoverable from the
    forms alone, so only classes with an identifying slot set are usable and
    ``against`` names the catalogue they have to be told apart from.

    ``linked`` lays the draw out as pairs instead of as independents, and what
    that costs is :func:`draw_linked`.
    """
    if linked:
        return draw_linked(classes, rng, n_entities, n_slots, labelling)

    if labelling is Labelling.IMPLIED:
        catalogue = classes if against is None else against
        usable = implied_classes(classes, n_slots, catalogue)
        if not usable:
            raise ValueError(f"no schema.org class offers {n_slots} slots its values alone identify")
        if n_entities > len(usable):
            raise ValueError(f"asked for {n_entities} entities, corpus offers {len(usable)}")
        return [
            Entity(key=f"e{index}", cls=cls, values=implied_values(cls, rng, n_slots, catalogue))
            for index, cls in enumerate(rng.sample(usable, n_entities), start=1)
        ]

    usable = [cls for cls in classes if len(cls.slots) >= n_slots]
    if not usable:
        raise ValueError(f"no schema.org class offers {n_slots} literal slots")
    if n_entities > len(usable):
        raise ValueError(f"asked for {n_entities} entities, corpus offers {len(usable)}")
    drawn = []
    for index, cls in enumerate(rng.sample(usable, n_entities), start=1):
        # `named` pins a designating slot into every entity, the way a linked
        # draw already pins one into a target. Without it an entity is named
        # only when it happens to draw one, which is about a quarter of them,
        # and the step that answers what an entity was read from has nothing
        # to be right about on the other three.
        naming = None
        if named:
            offered = list(designating_slots(cls))
            naming = rng.choice(offered) if offered else None
        drawn.append(Entity(key=f"e{index}", cls=cls, values=seed_values(cls, rng, n_slots, must_include=naming)))
    return drawn


def draw_linked(
    classes: list[SchemaClass],
    rng: random.Random,
    n_entities: int,
    n_slots: int,
    labelling: Labelling = Labelling.NAMED,
) -> list[Entity]:
    """Lay the draw out as pairs, each one a source and the target it reaches.

    Pairs and not a free graph, so the edge count follows from the entity
    count: one edge at two entities or three, two at four or five. An odd
    entity is drawn unlinked and is there to be told apart from the target.

    :attr:`Labelling.IMPLIED` is refused rather than supported, and the reason
    is the mode's own rule. There a value points at its slot by its form, and
    a designator has the form of the text values the target already carries,
    so nothing on the page separates a value an entry holds from a value that
    names another entry. The link would not be recoverable, and drawing it
    anyway is the ceiling :func:`legible_slots` declines to accept.
    """
    if labelling is Labelling.IMPLIED:
        raise ValueError("a linked document names the property it links on, which the implied mode withholds")
    if n_entities < 2:
        raise ValueError(f"a link needs two entities, asked for {n_entities}")
    sources = linked_classes(classes)
    if not sources:
        raise ValueError("no schema.org class links to a class a document can name")

    entities: list[Entity] = []
    for index in range(1, n_entities - n_entities % 2, 2):
        cls = rng.choice(sources)
        link, target_cls = rng.choice(resolvable_links(cls, classes))
        naming = rng.choice(designating_slots(target_cls))
        target = Entity(
            key=f"e{index + 1}",
            cls=target_cls,
            values=seed_values(target_cls, rng, n_slots, must_include=naming),
        )
        designator = next(spell(value) for slot, value in target.values if slot.name == naming.name)
        entities.append(
            Entity(
                key=f"e{index}",
                cls=cls,
                values=seed_values(cls, rng, n_slots),
                edges=(Edge(link=link, target=target.key, designator=designator),),
            )
        )
        entities.append(target)
    if n_entities % 2:
        spare = [cls for cls in classes if len(cls.slots) >= n_slots]
        if not spare:
            raise ValueError(f"no schema.org class offers {n_slots} literal slots")
        cls = rng.choice(spare)
        entities.append(Entity(key=f"e{n_entities}", cls=cls, values=seed_values(cls, rng, n_slots)))
    _refuse_a_shared_designator(entities)
    return entities


def _refuse_a_shared_designator(entities: list[Entity]) -> None:
    """A name two entries answer to names neither of them.

    The one ambiguity the pool rules cannot rule out, because it is a fact
    about the values a seed happened to draw rather than about the classes.
    Text values come from 65,536 proper nouns, so a clash is unlikely, which
    is exactly why it is checked here rather than assumed, as
    :func:`rename_map` checks its identifiers.
    """
    holders: dict[str, set[str]] = {}
    for entity in entities:
        for _, value in entity.values:
            holders.setdefault(spell(value), set()).add(entity.key)
    for edge in (edge for entity in entities for edge in entity.edges):
        named = holders.get(edge.designator, set())
        if named != {edge.target}:
            raise ValueError(f"the name {edge.designator!r} is carried by {sorted(named)}, not by {edge.target} alone")


_OPENING = (
    "This record is of type {cls}.",
    "The entry below was filed as {cls}.",
    "Filed under {cls}.",
    "What follows was catalogued as {cls}.",
    "One entry of type {cls} was added to the register.",
    "The register lists this under {cls}.",
    "The clerk recorded it as {cls}.",
    "Next in the file, type {cls}.",
    "The sheet covers a single entry of type {cls}.",
    "The record type is {cls}.",
    "Logged as {cls}.",
    "This is the {cls} entry.",
)

_GENERIC = (
    "Its {prop} is {value}.",
    "The {prop} is given as {value}.",
    "{prop}: {value}.",
    "It carries the {prop} {value}.",
    "The {prop} reads {value}.",
    "For {prop}, the entry says {value}.",
    "Under {prop} the sheet has {value}.",
    "The {prop} was noted as {value}.",
    "Recorded {prop}: {value}.",
    "The entry gives {value} for its {prop}.",
    "{value} is what the {prop} field holds.",
    "The clerk entered {value} as the {prop}.",
    "Its {prop} came out as {value}.",
    "The {prop} on file is {value}.",
    "As for the {prop}, it is {value}.",
    "The {prop} column shows {value}.",
)

_TEXTUAL = (
    "It goes by the {prop} {value}.",
    "The {prop} is spelled {value}.",
    "Written on the form under {prop} is {value}.",
    "The {prop} given is {value}.",
    "Someone wrote {value} in the {prop} field.",
    "Its {prop} appears as {value}.",
)

_NUMERIC = (
    "The {prop} counts {value}.",
    "It has {value} for {prop}.",
    "The {prop} came to {value}.",
    "{prop} totals {value}.",
    "The figure under {prop} is {value}.",
    "Counted {value} for {prop}.",
)

_TEMPORAL = (
    "The {prop} falls on {value}.",
    "Its {prop} is dated {value}.",
    "The {prop} is recorded as {value}.",
    "{prop} was {value}.",
    "The date under {prop} is {value}.",
    "It was stamped {value} for {prop}.",
)

_FLAG = (
    "The {prop} flag is {value}.",
    "For {prop} the answer is {value}.",
    "{prop} is marked {value}.",
    "The box for {prop} reads {value}.",
    "Its {prop} is set to {value}.",
    "Under {prop} the form says {value}.",
    "The {prop} entry is {value}.",
    "{prop}: {value}.",
)

_CHOSEN = (
    "The {prop} chosen was {value}.",
    "From the {prop} list, {value}.",
    "It was classified under {prop} as {value}.",
    "The {prop} selected is {value}.",
    "{prop} was set to {value}.",
)

_SEPARATED = (
    "The entry shows {value}. That is its {prop}.",
    "{value} appears near the top. It belongs to the {prop} field.",
    "One line reads {value}. The column it sits in is {prop}.",
    "The form has {value} written on it, and the heading above it is {prop}.",
    "Someone noted {value}. Which field that was is given below as {prop}.",
    "There is {value} on the sheet. The {prop} field is where it goes.",
    "The value {value} was entered. Its label, further down, is {prop}.",
    "Copied across: {value}. The heading for it reads {prop}.",
)
"""Frames that put the value and its label in different sentences.

Difficulty moves distance and nothing else. Harder prose separates the two and
surrounds them with text that carries no answer. It never makes the answer
ambiguous, because a task whose gold value is arguable measures the annotator.
"""

_LINKED = (
    "Its {prop} is the entry filed as {value}.",
    "The {prop} refers to the entry for {value}.",
    "Under {prop} the sheet points at the entry for {value}.",
    "The {prop} names another entry on the same file, {value}.",
    "For {prop} the clerk cross-referenced the entry for {value}.",
    "The {prop} column refers to the record of {value}.",
    "{prop}: see the entry for {value}.",
    "The {prop} was entered as a cross-reference to {value}.",
)
"""Frames that send a reader to another entry rather than stating a value.

Every one of them says so in as many words. A frame reading "its {prop} is
{value}" would be the generic one, and a reader could not tell the link from a
text slot that happens to hold a proper noun, which is the whole of what a
linked document asks.
"""

_FILLER = (
    "Nothing else on the sheet was legible.",
    "The rest of the page was left blank.",
    "A second clerk countersigned the entry without comment.",
    "The file was closed the same afternoon.",
    "No correction was made afterwards.",
    "The entry was copied into the ledger unchanged.",
    "Two earlier drafts of the same record were discarded.",
    "The remaining columns were struck through.",
)

FRAME_COUNT = (
    len(_OPENING)
    + len(_GENERIC)
    + len(_TEXTUAL)
    + len(_NUMERIC)
    + len(_TEMPORAL)
    + len(_FLAG)
    + len(_CHOSEN)
    + len(_SEPARATED)
    + len(_LINKED)
    + len(_FILLER)
)
"""How many sentence frames the corpus writes from.

Recorded because the quantity corpus has sixteen, and sixteen frames over
thousands of documents means an arm can learn the phrasing instead of reading
it. This is the number that has to stay well above that.
"""

_IMPLIED_OPENING = (
    "One entry was added to the register.",
    "The sheet below holds a single record.",
    "What follows was copied from the register unchanged.",
    "The clerk opened a new entry that morning.",
    "Next in the file.",
    "A single record, transcribed as found.",
    "The entry reads as follows.",
    "This page carries one entry and nothing else.",
    "Taken from the register.",
    "The record below was filed complete.",
    "One line in the register was filled in.",
    "The file was opened and the entry begun.",
    "Below is what the register holds.",
    "The page was started the same afternoon.",
    "An entry, copied out in full.",
    "The register was opened at the next free line.",
)
"""Openings that carry no class.

Sixteen and not twelve, because the labelled opening interpolates the class
name and so reaches 79 distinct first sentences over 120 documents and 238 over
a thousand, while this one has nothing to vary on and stops at 16. The count
matters less here than it does there. A labelled frame carries the tie between
a value and a property, and an implied frame carries no part of the answer at
all, so an arm that learns all sixteen has learnt nothing it can answer with.
"""

_IMPLIED_PLAIN = (
    "The entry gives {value}.",
    "One line reads {value}.",
    "The sheet has {value} on it.",
    "Written on it: {value}.",
    "The clerk entered {value}.",
    "Copied across: {value}.",
    "The next line is {value}.",
    "Below that stands {value}.",
    "There is {value} as well.",
    "It carries {value}.",
    "Also entered: {value}.",
    "The following line holds {value}.",
    "Further down, {value}.",
    "The form shows {value}.",
    "Noted on the page: {value}.",
    "A line further on reads {value}.",
    "The column beside it carries {value}.",
    "Set down next was {value}.",
)
"""Frames that say where a value sits and never what it means.

Every one of them is about the page. A frame that reached for the sense of the
value, "it goes by {value}", would point at ``name`` and hand back the label
the mode withholds.
"""

_IMPLIED_FLAG = (
    "One box on the form was marked {value}.",
    "A box further down reads {value}.",
    "The answer given there was {value}.",
    "Against the next line the clerk put {value}.",
    "The box below it says {value}.",
    "On the form, one box stands at {value}.",
)
"""Grammar for a bare ``true`` or ``false``. "The sheet has true on it" reads
as a generation artefact and invites a model to treat the document as noise."""

_IMPLIED_EMBEDDED = (
    "Some way down the page, after two lines that had been struck through, the entry gives {value}.",
    "The clerk paused, checked the previous page, and then wrote {value}.",
    "Between the heading and the countersignature the sheet carries {value}, with nothing beside it.",
    "What was copied in from the earlier draft, once the crossings-out are ignored, is {value}.",
    "Near the foot of the page, in the same hand as the rest, the sheet reads {value}.",
    "The line was begun, abandoned, and begun again, and what it finally reads is {value}.",
    "Once the margin notes are set aside, the entry on that line is {value}.",
    "Further down, past the fold in the paper, the sheet has {value}.",
    "After the countersignature and before the date stamp the clerk added {value}.",
    "The entry was continued on the next line, where it reads {value}.",
)
"""Where difficulty goes when there is no label to move away from.

The labelled corpus makes a document harder by putting the value and its
property in different sentences. Nothing here has a property to separate, so
distance is bought by surrounding the value with text that carries no answer,
the way the quantity corpus does it for a reading with no kind named.
"""

IMPLIED_FRAME_COUNT = (
    len(_IMPLIED_OPENING) + len(_IMPLIED_PLAIN) + len(_IMPLIED_FLAG) + len(_IMPLIED_EMBEDDED) + len(_FILLER)
)
"""How many sentence frames the implied mode writes from, against 83 labelled."""

_POOL_BY_KIND = {
    Kind.TEXT: _TEXTUAL + _GENERIC,
    Kind.URL: _TEXTUAL + _GENERIC,
    Kind.EMAIL: _TEXTUAL + _GENERIC,
    Kind.NUMBER: _NUMERIC + _GENERIC,
    Kind.INTEGER: _NUMERIC + _GENERIC,
    Kind.DATE: _TEMPORAL + _GENERIC,
    Kind.DATETIME: _TEMPORAL + _GENERIC,
    Kind.TIME: _TEMPORAL + _GENERIC,
    Kind.DURATION: _TEMPORAL + _GENERIC,
    Kind.BOOLEAN: _FLAG + _GENERIC,
    Kind.ENUM: _CHOSEN + _GENERIC,
}
"""Each kind draws from its own frames and from the generic ones.

Most schema.org slots are text, so a kind-only pool would put six frames in
front of a model for the great majority of documents and leave the phrasing
easier to learn than the content.
"""


def _pick(pool: tuple[str, ...], rng: random.Random, used: set[str]) -> str:
    """One frame, avoiding a frame this document has already used.

    Bounded retries rather than sampling without replacement, because the
    pools differ per slot and a shared exclusion set would shrink the choice
    for later slots the most, which is the opposite of what is wanted.
    """
    frame = rng.choice(pool)
    for _ in range(3):
        if frame not in used:
            break
        frame = rng.choice(pool)
    used.add(frame)
    return frame


MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
"""The month names a written date is built from.

Authored here and not taken from a vocabulary, unlike the quantity corpus's
unit symbols. Nothing publishes a surface form for a date the way QUDT
publishes one for a unit: CLDR carries the names but the choice of pattern is
still ours, and a committed file claiming CLDR as its source would be
provenance for a decision this module made. What is separable is the judgement,
and that is :data:`DECLINED`.
"""

BOOLEAN_WORDS = {True: "yes", False: "no"}
"""Two words for two values, so the mapping back is a lookup and not a guess.

No enumeration in the corpus admits either word, measured over the 530 distinct
members the describable classes carry, so a value of this form is still a
boolean and not a member of a closed list. That matters only for
:attr:`Labelling.IMPLIED`, where the form of a value is all a reader has.
"""

DECLINED: tuple[tuple[str, str], ...] = (
    ("05/11/2008", "day-first and month-first are both current, so one string is two dates"),
    ("2008-W45-3", "a week date needs a week-numbering rule no prompt states"),
    ("5 Nov 08", "a two-digit year is short by a century"),
    ("13 May 2000, 22:55", "the seconds the answer carries cannot be put back"),
    ("3:18", "hours with minutes and minutes with seconds are the same string"),
    ("76.037,1179", "a decimal comma is a different number under a locale no prompt states"),
    ("76,037.12", "rounding cannot be undone"),
)
"""Forms a document really writes, and the collision that rules each one out.

The counterpart of :data:`~oold_llm_bench.corpus.quantities.UNWRITABLE`, which
lists the published unit symbols no document writes. Nothing rejects these at
run time, because nothing produces them; they are here so that what was
declined stays readable beside what was kept.
"""

_ISO_DURATION = re.compile(
    r"P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?"
)

_DURATION_LABELS = ("y", "mo", "wk", "d", "h", "min", "s")
"""One label per ISO 8601 duration component, in the order the standard writes
them. ``mo`` and ``min`` are the reason the labels exist: the standard spells
both ``M`` and tells them apart by position alone."""

_DURATION_LETTERS = ("Y", "M", "W", "D", "H", "M", "S")


def written_date(value: str) -> str:
    """``2008-11-05`` as ``5 November 2008``."""
    year, month, day = value.split("-")
    return f"{int(day)} {MONTHS[int(month) - 1]} {year}"


def canonical_date(text: str) -> str:
    """The date behind a written one. The inverse of the above."""
    day, month, year = text.split(" ")
    return f"{year}-{MONTHS.index(month) + 1:02d}-{int(day):02d}"


def written_time(value: str) -> str:
    """``22:55:18`` as ``10:55:18 pm``.

    Midnight is ``12:00:00 am`` and noon is ``12:00:00 pm``, which is the one
    place a twelve-hour clock stops being obvious, so it is stated. With that
    fixed the two clocks are in bijection and the seconds are kept, because
    dropping them would leave a third of the answer off the page.
    """
    hour, minute, second = value.split(":")
    count = int(hour)
    return f"{count % 12 or 12}:{minute}:{second} {'am' if count < 12 else 'pm'}"


def canonical_time(text: str) -> str:
    """The time behind a written one. The inverse of the above."""
    clock, meridiem = text.rsplit(" ", 1)
    hour, minute, second = clock.split(":")
    count = int(hour) % 12 + (12 if meridiem == "pm" else 0)
    return f"{count:02d}:{minute}:{second}"


def written_datetime(value: str) -> str:
    """``2000-05-13T22:55:18Z`` as ``13 May 2000 at 10:55:18 pm UTC``.

    The zone is spelled out instead of left to a convention. Every datetime
    this corpus draws is UTC, so a rule could restore the ``Z``, but a rule the
    document does not state is one more thing a reader has to have been told.
    """
    date, clock = value.removesuffix("Z").split("T")
    return f"{written_date(date)} at {written_time(clock)} UTC"


def canonical_datetime(text: str) -> str:
    """The datetime behind a written one. The inverse of the above."""
    date, clock = text.removesuffix(" UTC").split(" at ")
    return f"{canonical_date(date)}T{canonical_time(clock)}Z"


def written_duration(value: str) -> str:
    """``PT3H18M`` as ``3 h 18 min``.

    Only the components the duration states are written, so ``PT45M`` is
    ``45 min`` and not ``0 h 45 min``, and the inverse writes back the
    components it finds. ``3:18`` would be shorter and is declined: it is both
    three hours and eighteen minutes and three minutes and eighteen seconds,
    and it is also how this module writes a time.
    """
    found = _ISO_DURATION.fullmatch(value)
    if found is None or not any(found.groups()):
        raise ValueError(f"no document could write the duration {value}")
    return " ".join(
        f"{count} {label}" for count, label in zip(found.groups(), _DURATION_LABELS, strict=True) if count is not None
    )


def canonical_duration(text: str) -> str:
    """The duration behind a written one. The inverse of the above."""
    parts = text.split(" ")
    counts = dict(zip(parts[1::2], parts[::2], strict=True))
    spelled = [
        (f"{counts[label]}{letter}" if label in counts else "")
        for label, letter in zip(_DURATION_LABELS, _DURATION_LETTERS, strict=True)
    ]
    clock = "".join(spelled[4:])
    return "P" + "".join(spelled[:4]) + (f"T{clock}" if clock else "")


_WRITTEN_BY_KIND: dict[Kind, Callable[[Any], str]] = {
    Kind.BOOLEAN: BOOLEAN_WORDS.__getitem__,
    Kind.NUMBER: written_number,
    Kind.INTEGER: written_number,
    Kind.DATE: written_date,
    Kind.DATETIME: written_datetime,
    Kind.TIME: written_time,
    Kind.DURATION: written_duration,
}
"""How each kind reaches the page when a document writes it out.

A kind that is absent is one a document already writes canonically: text, a
URL and an email address are spelled the same either way, and an enumeration
member has no second spelling to take.
"""

_CANONICAL_BY_KIND: dict[Kind, Callable[[str], Scalar]] = {
    Kind.BOOLEAN: {word: value for value, word in BOOLEAN_WORDS.items()}.__getitem__,
    Kind.NUMBER: canonical_number,
    Kind.INTEGER: lambda text: int(canonical_number(text)),
    Kind.DATE: canonical_date,
    Kind.DATETIME: canonical_datetime,
    Kind.TIME: canonical_time,
    Kind.DURATION: canonical_duration,
}


def written_value(kind: Kind, value: Scalar) -> str:
    """One value as a document writes it rather than as the schema stores it."""
    writer = _WRITTEN_BY_KIND.get(kind)
    return writer(value) if writer is not None else spell(value)


def canonical_value(kind: Kind, text: str) -> Scalar:
    """The value a written form means. The inverse of :func:`written_value`.

    The test the whole mode rests on, because an expected value no rule reaches
    from the page is a task with no correct answer.
    """
    reader = _CANONICAL_BY_KIND.get(kind)
    return reader(text) if reader is not None else text


def spell(value: Scalar, kind: Kind | None = None, notation: Notation = Notation.CANONICAL) -> str:
    """A value as the document writes it.

    Booleans are written ``true`` and ``false`` instead of ``True`` and
    ``False``, so an arm answering in JSON writes back what it read.

    Under :attr:`~oold_llm_bench.corpus.quantities.Notation.WRITTEN` the slot's
    kind decides the form, and a caller that has not supplied one is refused
    rather than given the canonical spelling. A mode that fell back quietly
    would report the fallback.
    """
    if notation is Notation.WRITTEN:
        if kind is None:
            raise ValueError("a written value needs the kind of the slot it fills")
        return written_value(kind, value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def class_phrase(cls: SchemaClass, variant: Variant) -> str:
    """How the document names the class.

    ``PostalAddress`` reads "postal address". Lowercasing it whole gives
    "postaladdress", a token no document contains and one a model could only
    match by guessing the corpus convention.
    """
    return readable_kind(cls.name) if variant is Variant.NATIVE else class_identifier(cls.name, variant)


def property_phrase(slot: Slot | Link, variant: Variant) -> str:
    """How the document names a property, whether it holds a value or a node."""
    return readable_kind(slot.name) if variant is Variant.NATIVE else property_identifier(slot.name, variant)


def render(
    entity: Entity,
    difficulty: Difficulty,
    rng: random.Random,
    variant: Variant = Variant.NATIVE,
    labelling: Labelling = Labelling.NAMED,
    notation: Notation = Notation.CANONICAL,
) -> str:
    """Write one entity down as the prose a model will read.

    The frame is chosen from the slot's kind and the difficulty, never from
    the variant, so the native and the renamed document are the same sentences
    with the vocabulary swapped. Anything else would confound the two things
    the pair exists to separate.

    ``notation`` is chosen the same way and for the same reason: it moves how a
    value is spelled and leaves which frame holds it alone, so a pair of
    documents at one seed differs in the values and in nothing else.

    An implied document ignores the variant altogether, because it spells no
    name of either vocabulary. The pair then differs in the catalogue and in
    the answer and in nothing else, which is a cleaner reading of what
    pretraining exposure is worth than a pair whose documents differ too.

    An entity's links are written after its values, in frames that say they
    are cross-references. The target is named and not described, so this stays
    a one-entity renderer and a linked document is its paragraphs in order.
    """
    if labelling is Labelling.IMPLIED:
        return _render_implied(entity, difficulty, rng, notation)
    used: set[str] = set()
    parts = [_pick(_OPENING, rng, used).format(cls=class_phrase(entity.cls, variant))]
    for index, (slot, value) in enumerate(entity.values):
        separated = difficulty is not Difficulty.EASY and index % 2 == 0
        pool = _SEPARATED if separated else _POOL_BY_KIND.get(slot.kind, _GENERIC)
        written = spell(value, slot.kind, notation)
        parts.append(_pick(pool, rng, used).format(prop=property_phrase(slot, variant), value=written))
        if difficulty is Difficulty.HARD and index % 2 == 1:
            parts.append(_pick(_FILLER, rng, used))
    for edge in entity.edges:
        parts.append(_pick(_LINKED, rng, used).format(prop=property_phrase(edge.link, variant), value=edge.designator))
    return " ".join(parts)


def _render_implied(
    entity: Entity,
    difficulty: Difficulty,
    rng: random.Random,
    notation: Notation = Notation.CANONICAL,
) -> str:
    """The same ladder of difficulty, with nothing on the page named.

    The structure follows the labelled renderer sentence for sentence, so a
    document of one difficulty stays longer than the one below it and the two
    modes can be read against each other.
    """
    used: set[str] = set()
    parts = [_pick(_IMPLIED_OPENING, rng, used)]
    for index, (slot, value) in enumerate(entity.values):
        embedded = difficulty is not Difficulty.EASY and index % 2 == 0
        plain = _IMPLIED_FLAG if slot.kind is Kind.BOOLEAN else _IMPLIED_PLAIN
        pool = _IMPLIED_EMBEDDED if embedded else plain
        parts.append(_pick(pool, rng, used).format(value=spell(value, slot.kind, notation)))
        if difficulty is Difficulty.HARD and index % 2 == 1:
            parts.append(_pick(_FILLER, rng, used))
    return " ".join(parts)


def render_entry(
    entity: Entity,
    variant: Variant = Variant.NATIVE,
    labelling: Labelling = Labelling.NAMED,
    notation: Notation = Notation.CANONICAL,
) -> str:
    """One entity as an entry in a list of several.

    Several records are a list, not a run of paragraphs. The entry names its
    own class, because with more than one subject on the page a reading that
    is not attached to one is unattributable, the failure the quantity
    corpus sidesteps by having no subjects at all.

    An implied entry names nothing and leads with its first value, because a
    bullet reading "an entry" once per record is chrome a generator would write
    and a clerk would not. The grouping is still given, so what it asks is
    which class each bag of values belongs to and not which bag a value is in.
    """
    written = [spell(value, slot.kind, notation) for slot, value in entity.values]
    if labelling is Labelling.IMPLIED:
        first, *rest = written
        return "\n".join([f"- {first}", *(f"  {value}" for value in rest)])
    lines = [f"- {class_phrase(entity.cls, variant)}"]
    lines += [
        f"  {property_phrase(slot, variant)}: {value}" for (slot, _), value in zip(entity.values, written, strict=True)
    ]
    return "\n".join(lines)


def _through_nested(
    cls: SchemaClass,
    by_name: dict[str, SchemaClass],
    names: set[str],
) -> list[tuple[str, tuple[str, ...]]]:
    """The routes that run through an object a class writes inside itself.

    Through the object, not only up to it. A nested class is never offered,
    so `HowTo.supply` reached `HowToSupply` and stopped, and the route that
    actually reaches a product, `HowTo.supply.item`, appeared in no entry at
    all. Asked which class to place an ingredient in, a model reading
    `Product` saw it reached only by other products and placed sixteen
    ingredients nowhere.
    """
    found: list[tuple[str, tuple[str, ...]]] = []
    for item in cls.own_nested:
        for inner in (by_name.get(name) for name in item.ranges):
            if inner is None:
                continue
            for link in inner.links:
                reached = tuple(target for target in link.ranges if target in names)
                if reached:
                    found.append((f"{item.name}.{link.name}", reached))
    return found


def reached_by(
    classes: list[SchemaClass],
    offered: Collection[str] | None = None,
) -> dict[str, tuple[tuple[str, str], ...]]:
    """Which offered properties can point at each class, holder and property.

    The catalogue says what a class points at and never what points at it, so
    a step choosing a class cannot see that one of its candidates can be
    attached to the rest of the document and another cannot. A recipe page had
    its ingredients typed `Product`, which nothing in that catalogue reached,
    and every one of them came out an isolated node.

    Keyed by the class reached, so an entry can say it under the class the
    step is choosing. Both the holder and the property, because knowing a
    class is reachable is not the same as knowing by what: a step reading
    `HowTo.supply` learns which entity would hold it.

    Declared properties, by the rule the entries are written under. An
    inherited relation is held by every class below the one that declared it,
    so counting those repeats one relation once per subclass and buries the
    one a document can state: `ItemList` was reached by
    `accessModeSufficient` from every `CreativeWork` subclass, and
    `Recipe.recipeIngredient` sat somewhere among them. The subclasses hold
    it because `CreativeWork` does, which is what `CreativeWork`'s entry
    says.

    Over the offered classes and no others, so a catalogue is read against
    itself: a relation whose holder is not dumped cannot be stated.
    """
    names = set(offered) if offered is not None else {cls.name for cls in classes}
    by_name = {cls.name: cls for cls in classes}
    found: dict[str, list[tuple[str, str]]] = {}
    for cls in classes:
        if cls.name not in names:
            continue
        holds: list[tuple[str, tuple[str, ...]]] = [
            (link.name, link.ranges) for link in offerable_links(cls, names, declared_only=True)[0]
        ]
        holds += [(item.name, item.ranges) for item in cls.own_nested]
        holds += _through_nested(cls, by_name, names)
        for prop, ranges in holds:
            for target in ranges:
                if target in names:
                    found.setdefault(target, []).append((cls.name, prop))
    return {target: tuple(dict.fromkeys(pairs)) for target, pairs in found.items()}


def render_class(
    cls: SchemaClass,
    variant: Variant,
    max_slots: int | None = None,
    with_links: bool = False,
    offered: Collection[str] | None = None,
    reached_by: Mapping[str, tuple[tuple[str, str], ...]] | None = None,
    targets: Mapping[str, SchemaClass] | None = None,
    describe_slots: bool = False,
    embed_nested: int = 1,
) -> str:
    """One catalogue entry, as the prompt can show it.

    ``describe_slots`` gives every property its own gloss and not only the
    links. Off by default because the entry is re-sent on every call and a
    gloss on every line of every class is a standing charge for text the
    offer list already carries per entity; a parameter rather than a choice,
    because which of those costs more is a question with an answer.

    The renamed entry carries the slot structure and nothing else. Keeping the
    label and the description would hand back in the catalogue exactly the
    vocabulary the rename removed, and the arm would be answering from the
    English gloss rather than from the structure.

    ``with_links`` adds the node-valued properties and the classes they point
    at. Off by default, because every result measured so far was taken against
    an entry that lists the literal slots alone, and a catalogue that moves
    underneath a run makes the runs incomparable.

    What the class declares, and what it extends. JSON Schema composes, so
    an entry that repeats an inherited property says nothing the entry it
    names does not, and a reader resolves the rest by following the bases. A
    property the class redefines is declared and appears here. ``offered``
    drops a relation no dumped class can satisfy, through
    :func:`offerable_links`.
    """
    head = class_identifier(cls.name, variant)
    lines = [f"- {head}"]
    if variant is Variant.NATIVE:
        if cls.description:
            lines.append(f"  {cls.description}")
        if cls.parents:
            lines.append(f"  extends: {', '.join(cls.parents)}")
    for slot in cls.own_slots[:max_slots]:
        said = one_line(slot.description) if describe_slots else ""
        named = property_identifier(slot.name, variant)
        text = f"  {named}: {said} ({slot.kind.value})" if said else f"  {named} ({slot.kind.value})"
        if slot.choices:
            text += " one of: " + ", ".join(slot.choices[:8])
        lines.append(text)
    if with_links:
        held = set(offered or ())
        pool = list((targets or {}).values())
        links = (
            offerable_links(cls, answerable_names(held, pool), declared_only=True)[0]
            if offered is not None
            else list(cls.own_links)
        )
        for link in links:
            reaches = ", ".join(
                class_identifier(name, variant)
                for name in (satisfying(link.ranges, offered, pool) if offered is not None else link.ranges)
            ) or ", ".join(class_identifier(name, variant) for name in link.ranges)
            said = one_line(link.description)
            named = property_identifier(link.name, variant)
            lines.append(f"  {named}: {said} (link: {reaches})" if said else f"  {named} (link: {reaches})")
        for item in cls.own_nested:
            lines += _nested_block(item, variant, offered, targets, describe_slots, embed_nested)
        incoming = (reached_by or {}).get(cls.name) or ()
        if incoming:
            shown = ", ".join(
                f"{class_identifier(holder, variant)}.{property_identifier(prop, variant)}" for holder, prop in incoming
            )
            lines.append(f"  reached by: {shown}")
    return "\n".join(lines)


BUDGET = 320
"""How much of a description an entry may carry.

A budget and not a sentence count. Cut at the first sentence, every
refinement this profile writes was lost: each states the vocabulary's own
meaning first and what the profile means by it second, so `HowTo.supply`
reached the model as "A sub-property of instrument." and the sentence saying
a supply names what it is and how much of it is needed never arrived. Cut at
nothing, schema.org's entry for `value` spends four hundred characters on
Unicode digits and decimal points. Whole sentences while they fit is both.
"""


def one_line(text: str | None) -> str:
    """A property's description, trimmed to what an entry can carry.

    Its own cross-reference markup is resolved and both kinds of line break
    are flattened, because a description reaching an entry with either in it
    is a line that is not a line.
    """
    if not text:
        return ""
    flat = text.replace("\\n", " ").replace("\n", " ")
    held = " ".join(re.sub(r"\[\[([^\]]+)\]\]", lambda found: found.group(1), flat).split())
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s", held):
        if kept and sum(len(one) + 1 for one in kept) + len(sentence) > BUDGET:
            break
        kept.append(sentence)
    return " ".join(kept)


def satisfying(
    ranges: Collection[str],
    offered: Collection[str],
    classes: Collection[SchemaClass],
) -> tuple[str, ...]:
    """The offered classes that can stand where this range is declared.

    A range is a class and not a name: `ListItem.item` ranges over `Thing`, so
    a catalogue offering `Product` and `Substance` can answer it with either.
    Written out as the declared range, the entry said `item (link: Thing)` for
    a catalogue that offers no `Thing`, which names a class the reader cannot
    choose; gated on the declared name, the property was dropped from the
    entry altogether, and the one property that makes a supply a supply was
    the one the catalogue never mentioned.

    In catalogue order, so an entry reads the same way twice.
    """
    admitted = set(ranges)
    by_name = {cls.name: cls for cls in classes}
    found: list[str] = []
    for name in offered:
        seen, queue = set(), [name]
        while queue:
            above = queue.pop()
            if above in seen:
                continue
            seen.add(above)
            if above in admitted:
                found.append(name)
                break
            queue.extend(by_name[above].parents if above in by_name else ())
    return tuple(found)


def _nested_block(
    item: Nested,
    variant: Variant,
    offered: Collection[str] | None,
    targets: Mapping[str, SchemaClass] | None,
    describe_slots: bool = False,
    depth: int = 1,
    indent: str = "    ",
    with_head: bool = True,
) -> list[str]:
    """One nested property, and what the object standing there carries.

    A nested class is never offered as a class of its own, so there is no
    entry of its own to read and the properties come out here. Only the ones
    that have nowhere else to be read: what the target declares, plus what it
    takes from ancestors that are themselves nested. An ancestor the
    catalogue does offer is named instead and the reader follows it, which is
    the rule every entry is written under and the difference between a
    `HowToStep` block of a dozen lines and one of a hundred and forty.
    """
    named = ", ".join(class_identifier(name, variant) for name in item.ranges)
    # The property's own gloss, which had nowhere else to go. A nested class
    # has no entry of its own, so the head line is the only place the
    # vocabulary can say what the property holding the object is for, and it
    # was the one line in the block that said nothing: `supply (nested:
    # HowToSupply)` against `item: The thing this entry is for.` underneath.
    held = one_line(item.description)
    shown = property_identifier(item.name, variant)
    head = f"  {shown}: {held} (nested: {named})" if held else f"  {shown} (nested: {named})"
    opening = [head] if with_head else []
    target = next((targets[name] for name in item.ranges if targets and name in targets), None)
    if target is None or targets is None:
        return list(opening)
    names = set(offered) if offered is not None else set()
    lines, readable, seen = list(opening), [], set()
    queue = [target]
    while queue:
        current = queue.pop(0)
        if current.name in seen:
            continue
        seen.add(current.name)
        lines += _declared_lines(current, variant, names, tuple((targets or {}).values()), describe_slots, indent)
        if depth > 1:
            # As deep as the answer shape goes. Stopping a level short, the
            # entry said how to state a yield's amount and never how to state
            # a supply's, while the offer carried `supply.requiredQuantity.value`
            # two hundred lines below: one prompt, two depths, disagreeing.
            # Body only: the line naming the object is already written above
            # it by :func:`_declared_lines`, with its gloss and its range.
            for inner in current.own_nested:
                lines += _nested_block(
                    inner,
                    variant,
                    offered,
                    targets,
                    describe_slots,
                    depth - 1,
                    indent + "  ",
                    with_head=False,
                )
        for parent in current.parents:
            if parent in names:
                readable.append(parent)
            elif parent in targets:
                queue.append(targets[parent])
    if readable:
        lines.append(f"    extends: {', '.join(dict.fromkeys(readable))}")
    return lines


def _declared_lines(
    cls: SchemaClass,
    variant: Variant,
    names: set[str],
    pool: Collection[SchemaClass] = (),
    describe_slots: bool = False,
    indent: str = "    ",
) -> list[str]:
    """What one class declares, written for the inside of a nested block."""
    lines: list[str] = []
    for slot in cls.own_slots:
        said = one_line(slot.description) if describe_slots else ""
        named = property_identifier(slot.name, variant)
        text = f"{indent}{named}: {said} ({slot.kind.value})" if said else f"{indent}{named} ({slot.kind.value})"
        if slot.choices:
            text += ": " + ", ".join(slot.choices)
        lines.append(text)
    for link in cls.own_links:
        admits = satisfying(link.ranges, names, pool) if names else tuple(link.ranges)
        if link.ranges and names and not admits:
            continue
        reach = ", ".join(class_identifier(name, variant) for name in (admits or link.ranges))
        said = one_line(link.description)
        named = property_identifier(link.name, variant)
        lines.append(f"{indent}{named}: {said} (link: {reach})" if said else f"{indent}{named} (link: {reach})")
    for inner in cls.own_nested:
        held = ", ".join(class_identifier(name, variant) for name in inner.ranges)
        # Always, as for a link. A container is where this profile states what
        # it means by a property, and a line reading `requiredQuantity (nested:
        # QuantitativeValue)` says nothing the three other quantity-shaped
        # properties in the same entry do not say too.
        said = one_line(inner.description)
        named = property_identifier(inner.name, variant)
        lines.append(f"{indent}{named}: {said} (nested: {held})" if said else f"{indent}{named} (nested: {held})")
    return lines


def expected_for(entity: Entity, variant: Variant) -> ExpectedInstance:
    """What one entity's record should yield, values and edges together.

    A link becomes a :class:`~oold_llm_bench.grading.triples.Reference` to the
    key of the entity it reaches, so it is graded by where it points and not
    by what either side called the target.
    """
    fields: dict[str, Any] = {property_identifier(slot.name, variant): value for slot, value in entity.values}
    for edge in entity.edges:
        fields[property_identifier(edge.link.name, variant)] = Reference(key=edge.target)
    return ExpectedInstance(
        key=entity.key,
        class_path=class_identifier(entity.cls.name, variant),
        fields=fields,
        mentions=mentions_for(entity),
    )


def mentions_for(entity: Entity) -> tuple[str, ...]:
    """The words this entity's record can be referred to by.

    Its designating slots' values, spelled as the document spells them.
    :func:`designating_slots` already decides which of a class's slots read as
    an appellation rather than as a record number or a filing date, and a
    linked document already relies on that: the designator a link points with
    is drawn from exactly this set.

    Every entity gets them, not only the ones something links to. The step
    that identifies an entity answers the words it read it from, and an entity
    nothing points at is referred to by its own name just the same.

    Renaming does not touch these. A variant rewrites identifiers, and a
    designator is a value, so it reaches the page unchanged either way.
    """
    naming = {slot.name for slot in designating_slots(entity.cls)}
    return tuple(spell(value) for slot, value in entity.values if slot.name in naming)


def generate_task(
    classes: list[SchemaClass],
    *,
    task_id: str,
    seed: int,
    variant: Variant = Variant.NATIVE,
    difficulty: Difficulty = Difficulty.EASY,
    n_entities: int = 1,
    n_slots: int = 4,
    split: Split = Split.DEV,
    catalogue: tuple[str, ...] | None = None,
    describe_catalogue: bool = False,
    draw_from: list[SchemaClass] | None = None,
    labelling: Labelling = Labelling.NAMED,
    notation: Notation = Notation.CANONICAL,
    linked: bool = False,
) -> TaskRecord:
    """One task: an entity written down as prose, and what it was.

    The seed is the whole of the randomness, so a task id and a seed reproduce
    the document byte for byte, and the same seed under the other variant
    reproduces the same facts under a different vocabulary.

    ``draw_from`` narrows which classes the answer may be, while ``classes``
    still supplies the catalogue and the hierarchy. The two differ whenever
    part of the corpus is held out of something: the offered list has to keep
    both halves, or a held-out class has no way to be chosen and the contrast
    cannot be measured.

    ``notation`` defaults to
    :attr:`~oold_llm_bench.corpus.quantities.Notation.CANONICAL`, because every
    measured result was taken under it and a corpus that moves underneath a run
    makes the runs incomparable.

    ``linked`` asks for a document whose entities point at one another, and
    defaults off for the same reason.
    """
    _refuse_a_silent_catalogue(labelling, catalogue, describe_catalogue, notation)
    entities = draw(draw_from or classes, random.Random(seed), n_entities, n_slots, labelling, classes, linked)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
    return _task_from(
        entities,
        classes,
        task_id=task_id,
        seed=seed,
        variant=variant,
        difficulty=difficulty,
        split=split,
        catalogue=catalogue,
        describe_catalogue=describe_catalogue,
        labelling=labelling,
        notation=notation,
    )


def _refuse_a_silent_catalogue(
    labelling: Labelling,
    catalogue: tuple[str, ...] | None,
    describe_catalogue: bool,
    notation: Notation = Notation.CANONICAL,
) -> None:
    """An implied or a written task needs a catalogue that states its kinds.

    :func:`slot_schema` writes every string-valued kind as ``string``, so a URL
    slot and a duration slot and a text slot are one shape in the branches and
    in the answer schema. The kind reaches the model through the catalogue
    entry and nowhere else, and without it a document that names nothing is
    unanswerable rather than hard.

    A written document has the same need for a different reason. It states
    ``5 November 2008`` where the answer is ``2008-11-05``, so the form the
    answer takes is no longer on the page and the slot's kind is what is left
    to infer it from.
    """
    if not catalogue or describe_catalogue:
        return
    if labelling is Labelling.IMPLIED:
        raise ValueError("an implied task needs describe_catalogue, or no arm ever sees the kind of a slot")
    if notation is Notation.WRITTEN:
        raise ValueError("a written task needs describe_catalogue, or no arm ever sees what form an answer takes")


def generate_pair(
    classes: list[SchemaClass],
    *,
    task_id: str,
    seed: int,
    difficulty: Difficulty = Difficulty.EASY,
    n_entities: int = 1,
    n_slots: int = 4,
    split: Split = Split.DEV,
    catalogue: tuple[str, ...] | None = None,
    describe_catalogue: bool = False,
    draw_from: list[SchemaClass] | None = None,
    labelling: Labelling = Labelling.NAMED,
    notation: Notation = Notation.CANONICAL,
    linked: bool = False,
) -> tuple[TaskRecord, TaskRecord]:
    """The same facts as a native task and as a renamed one.

    Emitted together rather than generated twice from the same seed, because a
    pair that drifted would look like a vocabulary effect and be one only by
    accident.

    ``draw_from`` narrows which classes the answer may be, as in
    :func:`generate_task`.
    """
    _refuse_a_silent_catalogue(labelling, catalogue, describe_catalogue, notation)
    entities = draw(draw_from or classes, random.Random(seed), n_entities, n_slots, labelling, classes, linked)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one

    def under(variant: Variant) -> TaskRecord:
        return _task_from(
            entities,
            classes,
            task_id=f"{task_id}-{variant.value}",
            seed=seed,
            variant=variant,
            difficulty=difficulty,
            split=split,
            catalogue=_catalogue_in(catalogue, classes, variant),
            describe_catalogue=describe_catalogue,
            labelling=labelling,
            notation=notation,
        )

    return under(Variant.NATIVE), under(Variant.RENAMED)


_JSON_TYPE: dict[str, str] = {
    "TEXT": "string",
    "URL": "string",
    "EMAIL": "string",
    "DATE": "string",
    "DATETIME": "string",
    "TIME": "string",
    "DURATION": "string",
    "ENUM": "string",
    "NUMBER": "number",
    "INTEGER": "integer",
    "BOOLEAN": "boolean",
}


_LEXICAL_PATTERN: dict[Kind, str] = {
    Kind.DATE: r"^\d{4}-\d{2}-\d{2}$",
    Kind.DATETIME: r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?(\.\d+)?(Z|[+-]\d{2}:\d{2})?$",
    Kind.TIME: r"^\d{2}:\d{2}(:\d{2})?$",
    Kind.DURATION: r"^P(\d+Y)?(\d+M)?(\d+W)?(\d+D)?(T(\d+H)?(\d+M)?(\d+S)?)?$",
}
"""The written form a lexical kind has to take, as a grammar can enforce it.

No lookaround. The duration pattern used to carry `(?!$)` twice, to refuse a
bare `P`, and vLLM's grammar backend cannot compile a lookahead: every
schema.org cell with a duration property was refused outright with `Grammar
error: regex parse error`, which is 33 property branches and every recipe.
Dropping it admits `P` and `PT`, which the pattern was never the last defence
against: what it is here for is the notation, so a model answers `PT30M`
rather than "half an hour".

The schemas carry ``format`` and nothing else, and ``format`` is an annotation
JSON Schema does not require anyone to check, so no structured-output decoder
enforces it. A date slot is then an unconstrained string: the corpus expects
``1898-11-03`` and the document says "3 November 1898", and the model is free
to answer either.

Measured over the generated schema.org module, 250 property branches resolve
to a leaf carrying only a ``format``: 101 datetime, 89 date, 33 duration, 27
time. On the Wikidata leads the notation accounts for the most common wrong
value there is.

A pattern says the same thing where a grammar can act on it. It is a
condition on the answer and not a fix to the grader, which is why both exist:
:func:`~oold_llm_bench.grading.compare.same_value` still reads both notations
as one value, so an arm whose grammar is advisory is not marked wrong for
obeying the document instead of the pattern.

No pattern for a number or a boolean, whose JSON type already says it, and
none for text, which has no form to require.
"""


def slot_schema(slot: Slot, variant: Variant) -> dict[str, Any]:
    """One property as JSON Schema, with its enumeration when it has one.

    A schema.org enumeration is a closed list the same way a unit list is, so
    it is the part a constrained arm can actually enforce. Members keep their
    UI spelling, since that is what the document says and what the answer is
    graded against.

    Always an array, because a schema.org property takes one value or several
    and the documents do. Declared scalar-only, the slot forbids the true
    answer wherever the document names two: 38.5% of the harvested tasks hold
    at least one such slot, `actor` holds a list in 83% of the tasks that use
    it, and an arm then has to join the names into one string and is scored as
    having invented one value and missed two. A grammar that cannot express
    the answer is not a stricter grammar.

    An array and not ``anyOf`` of scalar and array, which was measured and
    reverted. Under the union claude-sonnet-5 fell from 0.304 to 0.000,
    answering ``{"entities": "<json string>"}`` with every value wrapped as
    ``{"value": ...}``. A union is only free where a grammar enforces it, and
    this corpus is also run against arms whose schema is advisory. One shape
    for every slot is the instruction those arms can follow.

    A one-element array costs nothing at scoring time: the grader flattens a
    list into one triple per value, so ``["X"]`` and ``"X"`` score alike.
    Uniform across slots and not narrowed per task, since telling one slot it
    may hold two values would say how many to find, which is the question.
    """
    one: dict[str, Any] = {"type": _JSON_TYPE.get(slot.kind.name, "string")}
    if slot.kind is Kind.ENUM and slot.choices:
        one["enum"] = list(slot.choices)
    pattern = _LEXICAL_PATTERN.get(slot.kind)
    if pattern:
        one["pattern"] = pattern
    # A functional property says so by its type. Left an array, a quantity's
    # `value` and `unitText` accepted a second entry, and a package's content
    # was filed as the second element of the supply's amount:
    # `{"unitText": ["bag", "g"], "value": [1, 750]}`, one node doing the work
    # of two and the second node never written.
    return one if slot.single else {"type": "array", "items": one}


def link_schema(link: Link | None = None, *, single: bool = False) -> dict[str, Any]:
    """One node-valued property as JSON Schema.

    The id of the entity it points at, as a string, with the classes it may
    point at named on the slot. An id is what a link is written as everywhere
    else here: the plan hands ids out, `_pin_references` narrows this slot to
    the planned ids whose class fits, and the extractor resolves the value
    back to the entity that claimed it.

    Never a bare object. That shape accepts anything and says nothing: no
    title, no description, no properties, no range. Offered one, a model has
    no correct answer available, and both readings of that were measured on
    one recipe page, qwen3.5-9b writing `{}` into every such slot and
    claude-haiku-4-5 writing a bare local key into them.

    The range is carried on the slot as well as in the catalogue text, because
    a slot a plan could not pin stays as it is written here, and then this is
    the only place the model is told what belongs in it.

    No ``format``. What a model writes here is a key the plan handed out, so
    ``iri-reference`` describes neither the pinned slot, where
    `_pin_references` has already put an enum of `e1`, `e2`, `e3` in its
    place, nor the unpinned one, where the answer is still a local key. It
    was only ever read by the provider, which rejects the whole request for a
    format it does not implement: every link slot carried it, so no
    schema.org cell could run under a decode constraint at all.
    """
    item: dict[str, Any] = {"type": "string"}
    if link is not None:
        item["description"] = link.description or f"The id of the {' or '.join(link.ranges)} this points at."
        if link.ranges:
            item["x-oold-range"] = list(link.ranges)
    # A slot that takes one value says so by its type, not by a cap on an
    # array of one. `maxItems` is advisory on at least one provider: a model
    # sent `maxItems: 1` returned two objects anyway, and a constraint a
    # grammar does not enforce is a comment. A string cannot hold two.
    return item if single else {"type": "array", "items": item}


def nested_schema(
    item: Nested,
    targets: list[SchemaClass],
    variant: Variant,
    max_slots: int | None = None,
    depth: int = 1,
    offered: Collection[str] | None = None,
) -> dict[str, Any]:
    """One embedded object as JSON Schema: an id, a type and the target's slots.

    What :func:`link_schema` deliberately leaves out. A link reaches an entity
    the answer writes down somewhere else, so a bare object is enough to carry
    the edge and the target's own branch states the rest. An embedding has no
    somewhere else: the entity stands where the property stands, and a
    property declared ``{"type": "object"}`` gives a model no key to write the
    street into. Observed on a document naming two people and two street
    addresses: a detect step plans two ``PostalAddress`` entities, the answer
    shape holds no slot either of them fits, and both arrive with nothing
    pointing at them.

    ``id`` is in it, and it says nothing about identity. An embedded entity is
    a top-level entity written differently, which is the reading
    :mod:`~oold_llm_bench.extract.json_answer` already takes of the answer: the
    object may still point at others and be pointed at. The id is what a
    segmented arm pins and what a later edge names, so leaving it out would
    make the one shape that holds a whole entity the one shape nothing can
    reach.

    *Several ranges, one shape.* ``baseSalary`` embeds a ``MonetaryAmount`` or
    a ``PriceSpecification`` and the property has to admit either. The ranges
    are unioned into one object carrying the properties of all of them, rather
    than written as an ``anyOf`` of one object per range, and
    :func:`slot_schema`'s docstring is the argument: a union there was measured
    and reverted, claude-sonnet-5 falling from 0.304 to 0.000 and
    double-encoding the whole answer, because a union is only free where a
    grammar enforces it and this corpus is also run against arms whose schema
    is advisory. One shape per property is the instruction those arms can
    follow, and 20 of the 159 embeddings the describable classes declare offer
    more than one range.

    The cost is the one :func:`answer_schema` already names for the flat union
    over classes: the object admits a ``MonetaryAmount``'s currency on a
    ``PriceSpecification``. It costs no information, because ``type`` inside
    the object says which range the answer took and that is what the embedded
    entity's class is graded against.

    Declared slots only, as :func:`_implied_schema` takes them. ``Thing`` gives
    every class ``name``, ``alternateName`` and ``url``, and repeating those
    inside every embedding would add three keys per property that say nothing
    about the class the property points at. ``max_slots`` caps it where a
    caller asks for a cap, so an embedded property is one the
    catalogue entry for that class also shows.

    ``depth`` is how many levels of object this emits, and it terminates on
    that counter and on nothing else. The embedding graph has cycles,
    ``PriceSpecification.eligibleTransactionVolume`` and
    ``ShippingRateSettings.shippingRate`` pointing at their own class, so a
    walk that stopped at a class it had already seen would stop for a reason
    that depends on which class it started from. At the default of 1 the
    embedded object carries slots and no further embeddings; each level below
    is one more hop of a chain that runs to 7 in this collection, and the
    measured cost of the second level is in :func:`answer_schema`.

    An array, for the reason :func:`slot_schema` gives: a schema.org property
    takes one value or several, a page annotating two addresses states two,
    and a slot that forbids the true answer is not a stricter slot.

    *The object's links go in too.* An embedded object is where an entity is
    written, and an entity written in place still points at entities stated
    elsewhere: a ``HowToSupply`` states how much of something a step needs and
    names the product it needs that much of. With the slots alone that second
    half exists nowhere in the schema, so the product comes out with nothing
    pointing at it.

    *The objects it holds go in too, at the level below.* Resolved and not
    declared, for the reason the links are: ``HowToSupply`` declares only
    ``estimatedCost`` and takes ``requiredQuantity`` from ``HowToItem``, so
    declared-only leaves a supply unable to say how much of something a step
    needs, which is half of what a supply is.

    Resolved and not declared, for both. ``HowToSupply`` declares no link at
    all and takes ``item`` from ``ListItem``, so declared-only would leave the
    object no way to name anything. The same argument runs for the scalars and
    was missed: ``PropertyValue`` takes ``name`` from ``Thing``, and an
    embedded object is not a class in a catalogue where repeating ``name``
    would be noise, it is the only place its own literals can go. Without it a
    recipe's twenty ingredients came back as
    ``{"unitText": ["oz Chorizo sausage"], "value": [4]}``, the name of the
    thing packed into the unit because no slot held it.

    ``offered`` gates them, the way :func:`offerable_links` gates a class's
    own. A link whose range no offered class can satisfy cannot be answered,
    so emitting it would give the object a relation nothing on the page can
    fill. ``None`` means no caller has said what is on offer, and a link that
    cannot be gated is not emitted at all: the ids it would point at are the
    plan's, and nothing here knows whether the plan can hold one.

    *There is no id.* Nothing points at an embedded object by key, so it never
    needed one, and the slot was the only place on the object that accepted an
    entity key. Told in words that it was not a reference, the step used it as
    one anyway: four supplies came back carrying the right amounts and no
    `item`, each one named after the ingredient it was for. The pairing was
    known and written in the one field that could not express it. Removing the
    slot leaves the link as the only way to say it.

    Entity ids are not minted here either, and never were: the plan issues
    them at the step that chooses classes and the fill step is given them.
    Where an embedded object does have to be pointed at, which nothing needs
    yet, the id to give it is derived rather than invented, as
    ``<entity>-<property>-<index>``.

    *The class slot is pinned.* An embedded object's class is settled by the
    slot it stands in, so leaving the slot an open string lets the answer
    rename it: objects declared `nested: PropertyValue` came back typed
    `Thing` and one declared `nested: ItemList` came back `HowTo`. A const
    where the slot admits one class, an enum where it admits several.
    """
    by_name = {cls.name: cls for cls in targets}
    names = set(offered or ())
    admitted = [name for name in item.ranges if name in by_name] or list(item.ranges)
    # What the object cannot be itself without, from the class rather than
    # from the step: a supply with no item is an amount with no word for
    # what it measures.
    needed = tuple(
        dict.fromkeys(prop for name in admitted for prop in getattr(by_name.get(name), "required", ()) or ())
    )
    properties: dict[str, Any] = {
        "type": (
            {"type": "string", "const": admitted[0], "description": "The class this object is an instance of."}
            if len(admitted) == 1
            else {"type": "string", "enum": admitted, "description": "The class this object is an instance of."}
        ),
    }
    for name in item.ranges:
        target = by_name.get(name)
        if target is None:
            continue
        for slot in target.slots[:max_slots]:
            properties.setdefault(property_identifier(slot.name, variant), slot_schema(slot, variant))
        if offered is not None:
            for link in offerable_links(target, answerable_names(names, targets))[0]:
                properties.setdefault(
                    property_identifier(link.name, variant),
                    link_schema(link, single=not link.many),
                )
        if depth > 1:
            for inner in target.nested:
                properties.setdefault(
                    property_identifier(inner.name, variant),
                    nested_schema(inner, targets, variant, max_slots, depth - 1, offered),
                )
    demanded = ["type", *(name for name in needed if name in properties)]
    held: dict[str, Any] = {"type": "object", "properties": properties, "required": demanded}
    # One object and not an array of one, for the reason :func:`link_schema`
    # gives: an amount arrived split across two objects, one carrying the
    # number and the other the unit, under a cap that permitted only one.
    return held if item.single else {"type": "array", "items": held}


def embedded_for(
    classes: list[SchemaClass],
    variant: Variant,
    max_slots: int | None = None,
    depth: int = 1,
    targets: list[SchemaClass] | None = None,
) -> dict[str, dict[str, Any]]:
    """The embedded objects each class declares, keyed as the catalogue keys it.

    The difference between an answer shape that admits an embedding and one
    that does not, on its own, so a task generated without it can be offered it
    later without being generated again. :func:`branches_for` and
    :func:`answer_schema` fold it in; the runner adds it per condition.

    ``targets`` is the collection an embedded range is resolved against and
    defaults to ``classes``. It is usually wider: the commonest ranges are
    ``QuantitativeValue`` and ``PostalAddress``, neither of which a catalogue
    offers as an answer, so resolving against the offered classes alone would
    emit an object with an id, a type and no slots.

    Declared embeddings only, by :attr:`SchemaClass.own_nested`, for the
    reason that attribute gives: inheritance turns 159 declarations into 309,
    and a class described by the addresses an ancestor admits is described by
    its ancestor.

    The links inside those objects are gated against ``classes`` and not
    against ``targets``, which is the gate :func:`branches_for` applies to a
    class's own links: ``targets`` is the collection a range is read from, and
    ``classes`` is what an answer may actually be.
    """
    collection = classes if targets is None else targets
    offered = [cls.name for cls in classes]
    return {
        class_identifier(cls.name, variant): {
            property_identifier(item.name, variant): nested_schema(item, collection, variant, max_slots, depth, offered)
            for item in cls.own_nested
        }
        for cls in classes
        if cls.own_nested
    }


def answerable_names(offered: Collection[str], classes: Collection[SchemaClass]) -> frozenset[str]:
    """The offered classes and every class they specialise.

    A link is gated on whether anything offered can satisfy its range, and
    the range is a class, not a name: `ListItem.item` ranges over `Thing`, so
    a catalogue offering `Product` can answer it. Compared by name alone the
    link was dropped, and the one property that says what a supply is for was
    absent from a corpus built to measure exactly that.
    """
    by_name = {cls.name: cls for cls in classes}
    found: set[str] = set()
    queue = list(offered)
    while queue:
        name = queue.pop()
        if name in found:
            continue
        found.add(name)
        queue.extend(by_name[name].parents if name in by_name else ())
    return frozenset(found)


def offerable_links(
    cls: SchemaClass,
    offered: Collection[str],
    *,
    declared_only: bool = False,
) -> tuple[list[Link], list[Link]]:
    """The links worth offering this class, and the ones with nowhere to point.

    Everything the class holds by default, which is what it declares and
    everything every class in its ``allOf`` declares, resolved by
    :func:`_effective`. That is the set a branch has to carry: a schema that
    leaves out what ``HowToSection`` takes from ``CreativeWork`` can type a
    step correctly and has no property to attach it with, so the entities
    come out right and isolated.

    ``declared_only`` is the catalogue's reading of the same class. JSON
    Schema composes, so an entry repeating what the entry it extends already
    states says nothing: the class names its bases and a reader follows them.
    A property the class redefines counts as declared, because
    :func:`_effective` lets a name a class states itself win over the one it
    would inherit.

    Gated on the range either way. A link whose target nobody offers cannot be
    answered, so offering it would describe the class by a relation it can
    never state. Those come back as the second list, so a caller can say which
    relations the catalogue has made unanswerable rather than leaving the
    class quietly unable to express them.
    """
    names = set(offered)
    candidates = list(cls.own_links if declared_only else cls.links)
    kept = [link for link in candidates if not link.ranges or set(link.ranges) & names]
    dropped = [link for link in candidates if link.ranges and not set(link.ranges) & names]
    return kept, dropped


def parents_of(classes: list[SchemaClass]) -> dict[str, tuple[SchemaClass, ...]]:
    """Each class to the classes it specialises, nearest first."""
    by_name = {cls.name: cls for cls in classes}
    return {cls.name: tuple(by_name[p] for p in cls.parents if p in by_name) for cls in classes}


def catalogue_closure(classes: list[SchemaClass], leaves: Collection[str], link_depth: int = 0) -> tuple[str, ...]:
    """A catalogue named by the classes to keep, closed upwards.

    Every class named, every class it extends, and so on to the root. A
    catalogue is read by following what an entry extends, so a class dumped
    without one of its bases is a chain that stops: built by link closure
    alone, most of a thematic catalogue had an ancestor nowhere in it, and
    `ContactPoint` named a `StructuredValue` that was not there to read.

    All of ``allOf`` and not the first of it. A class may declare two bases
    or three, and `LocalBusiness` is an `Organization` and a `Place`: keeping
    one half makes the other half unreadable.

    ``link_depth`` also pulls in what the kept classes point at, a round at a
    time, because a relation whose range is absent cannot be answered. The
    classes those bring in are closed upwards too.
    """
    by_name = {cls.name: cls for cls in classes}
    # Never a class of its own. A nested class reaches a document inside the
    # property that holds it, so offering it to the step that chooses classes
    # would plan an entity with nowhere to live.
    standalone = {name for name, cls in by_name.items() if not cls.written_inside}
    by_name = {name: cls for name, cls in by_name.items() if name in standalone}
    kept = {name for name in leaves if name in by_name}
    for _ in range(link_depth):
        reached = {
            target
            for name in kept
            for item in (*by_name[name].links, *by_name[name].nested)
            for target in item.ranges
            if target in by_name
        }
        if reached <= kept:
            break
        kept |= reached
    frontier = set(kept)
    while frontier:
        above = {base for name in frontier for base in by_name[name].parents if base in by_name}
        frontier = above - kept
        kept |= frontier
    return tuple(sorted(kept))


def warn_unreachable_links(classes: list[SchemaClass], offered: Collection[str]) -> list[str]:
    """Say which relations the offered catalogue leaves unanswerable.

    One line per class that declares a link no offered class can satisfy. A
    catalogue is a choice about what may be answered, and a relation silently
    unanswerable reads afterwards as a model that never asserts an edge.
    """
    notes: list[str] = []
    for cls in classes:
        _, dropped = offerable_links(cls, offered, declared_only=True)
        missing = [link for link in dropped if link.ranges]
        if missing:
            shown = ", ".join(f"{link.name} -> {'/'.join(link.ranges)}" for link in missing[:6])
            notes.append(f"{cls.name}: {len(missing)} link(s) point at no offered class: {shown}")
    return notes


def branches_for(
    classes: list[SchemaClass],
    variant: Variant,
    max_slots: int | None = None,
    with_links: bool = False,
    embed_nested: int = 0,
    targets: list[SchemaClass] | None = None,
) -> dict[str, dict[str, Any]]:
    """What each class narrows, keyed by the identifier the catalogue uses.

    schema.org differs from a quantity corpus here. There a subclass
    narrows one enumeration and every class carries the same five properties.
    Here the class decides which properties exist at all, so a branch is the
    whole difference between one class and another.

    ``with_links`` is off for the same reason it is off in
    :func:`render_class`.

    ``embed_nested`` is the depth :func:`nested_schema` renders to, and zero
    for not at all. Off by default, so a branch set is what it was before an
    embedding could be expressed and the results taken against it stay
    comparable.
    """
    embedded = embedded_for(classes, variant, max_slots, embed_nested, targets) if embed_nested else {}
    offered_names = [cls.name for cls in classes]
    # Resolved, not declared. A branch is a grammar a decoder binds and has to
    # be read without following anything, which is the opposite of what the
    # catalogue entries are written for.
    return {
        class_identifier(cls.name, variant): {
            property_identifier(slot.name, variant): slot_schema(slot, variant) for slot in cls.slots[:max_slots]
        }
        | (
            {
                property_identifier(link.name, variant): link_schema(link)
                for link in offerable_links(cls, offered_names)[0]
            }
            if with_links
            else {}
        )
        | embedded.get(class_identifier(cls.name, variant), {})
        for cls in classes
    }


def answer_schema(
    classes: list[SchemaClass],
    variant: Variant,
    max_slots: int | None = None,
    with_links: bool = False,
    embed_nested: int = 0,
    targets: list[SchemaClass] | None = None,
) -> dict[str, Any]:
    """The shape an answer takes for this corpus.

    Every property any offered class defines, so an unconstrained arm has
    somewhere to put its answer. That is exactly the flat union the
    orchestration exists to avoid: it admits `alumniOf` on an `Organization`,
    and nothing in it says which class allows which property.

    ``embed_nested`` is what it costs to let an answer carry an entity in
    place, and it is off by default so no measured result moves underneath a
    run. Measured over the 108 describable classes of this collection: flat,
    the union is 497 keys and the whole schema holds 498 property entries. One
    level of embedding takes the union to 600 and the schema to 1,247, because
    an embedded object states its target's slots inline and most of the growth
    is below the top level rather than in it. A second level leaves the union
    at 600 and takes the schema to 2,320, which is the price of a shape nobody
    has asked a model for yet.
    """
    properties: dict[str, Any] = {
        "type": {
            "type": "string",
            "description": "The class this entity is an instance of.",
        }
    }
    collection = classes if targets is None else targets
    offered = [cls.name for cls in classes]
    for cls in classes:
        for slot in cls.slots[:max_slots]:
            properties.setdefault(property_identifier(slot.name, variant), slot_schema(slot, variant))
        if with_links:
            for link in cls.own_links:
                properties.setdefault(property_identifier(link.name, variant), link_schema(link))
        if embed_nested:
            for item in cls.own_nested:
                properties.setdefault(
                    property_identifier(item.name, variant),
                    nested_schema(item, collection, variant, max_slots, embed_nested, offered),
                )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Entities",
        "description": "Every entity the document describes.",
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {"type": "object", "properties": properties, "required": ["type"]},
            }
        },
        "required": ["entities"],
    }


def _implied_schema(
    offered: list[SchemaClass],
    variant: Variant,
) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]] | None, None]:
    """The answer surface of an implied task: what each class declares, no more.

    ``Thing`` gives every class ``name``, ``alternateName`` and ``url``, and a
    slot that takes any text or any URL makes every text and URL value
    ambiguous on every class at once. A mode whose only signal is the form of
    the value cannot also offer them, so an implied class is exactly the
    properties it declares, which is the set :func:`render_class` already puts
    in the catalogue entry.

    No lineage follows, because a branch that states everything the class
    admits has nothing left for an ancestor to contribute.
    """
    if not offered:
        return None, None, None
    declared = [replace(cls, slots=cls.own_slots) for cls in offered]
    return answer_schema(declared, variant), branches_for(declared, variant), None


def _ancestors_of(name: str, classes: list[SchemaClass]) -> set[str]:
    """Every class this one inherits from, over a resolved collection."""
    return _ancestry(name, {cls.name: cls.parents for cls in classes})


def _catalogue_in(
    catalogue: tuple[str, ...] | None,
    classes: list[SchemaClass],
    variant: Variant,
) -> tuple[str, ...] | None:
    """The same classes, named as this variant names them.

    A caller builds one catalogue and gets both variants back, so the renamed
    task would otherwise be offered native names while its answer is an opaque
    one, and the answer would not be in its own catalogue. Order is kept, so
    the pair differs in the names and in nothing else.
    """
    if not catalogue:
        return catalogue
    by_native = {cls.name: cls for cls in classes}
    by_any = {class_identifier(cls.name, v): cls for cls in classes for v in Variant}
    renamed = []
    for identifier in catalogue:
        found = by_native.get(identifier) or by_any.get(identifier)
        renamed.append(class_identifier(found.name, variant) if found else identifier)
    return tuple(renamed)


def _task_from(
    entities: list[Entity],
    classes: list[SchemaClass],
    *,
    task_id: str,
    seed: int,
    variant: Variant,
    difficulty: Difficulty,
    split: Split,
    catalogue: tuple[str, ...] | None,
    describe_catalogue: bool,
    labelling: Labelling = Labelling.NAMED,
    notation: Notation = Notation.CANONICAL,
) -> TaskRecord:
    """Write one draw down under one vocabulary.

    The rendering generator is seeded afresh here rather than carried over
    from the draw, so both variants pick the same frames and the pair differs
    only in the names.
    """
    rng = random.Random(seed)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
    linked = any(entity.edges for entity in entities)
    if linked:
        # One paragraph per record. A link sentence says "its" of the subject
        # the paragraph opened with, and a list entry has no subject to say it
        # of, so the prose form is the one that can carry an edge.
        document = "\n\n".join(render(entity, difficulty, rng, variant, labelling, notation) for entity in entities)
    elif len(entities) == 1:
        document = render(entities[0], difficulty, rng, variant, labelling, notation)
    else:
        document = "Records:\n" + "\n".join(render_entry(entity, variant, labelling, notation) for entity in entities)

    chosen = {class_identifier(cls.name, variant) for cls in classes} & set(catalogue or ())
    by_identifier = {class_identifier(cls.name, variant): cls for cls in classes}
    offered = [by_identifier[name] for name in chosen]
    embedded: dict[str, dict[str, Any]] | None = None
    if labelling is Labelling.IMPLIED:
        shape, narrowed, lineage = _implied_schema(offered, variant)
    else:
        shape = answer_schema(offered, variant, with_links=linked) if offered else None

        # Ancestors go in too. A union states a property where it is declared,
        # so a class that is offered needs every class it inherits from
        # present, even when that ancestor is not itself an answer.
        needed: set[str] = set()
        for cls in offered:
            needed.add(cls.name)
            needed |= _ancestors_of(cls.name, classes)
        family = [cls for cls in classes if cls.name in needed]
        narrowed = branches_for(family, variant, with_links=linked) if family else None
        # Worked out whether or not anything will ask for it, because the
        # ranges resolve against the whole collection and the runner holds
        # one task, not the corpus it came from. Left out under
        # `Labelling.IMPLIED`, which refuses a link for the same reason: there
        # a value points at its slot by its form alone, and an object has no
        # form on the page at all.
        embedded = embedded_for(family, variant, targets=classes) if family else None
        lineage = (
            {
                class_identifier(cls.name, variant): [class_identifier(p, variant) for p in cls.parents if p in needed]
                for cls in family
            }
            if family
            else None
        )

    described: dict[str, str] | None = None
    if catalogue and describe_catalogue:
        by_identifier = {class_identifier(cls.name, variant): cls for cls in classes}
        # The same links the branch carries, so the entry describes the class
        # the schema actually offers rather than the one it declares.
        # Which offered properties can point at each class, so a step choosing
        # between two defensible classes can see which of them the rest of the
        # document could be attached to.
        incoming = reached_by(classes, catalogue) if linked else None
        described = {
            identifier: render_class(
                by_identifier[identifier],
                variant,
                with_links=linked,
                offered=catalogue,
                reached_by=incoming,
                targets={cls.name: cls for cls in classes},
            )
            for identifier in catalogue
            if identifier in by_identifier
        }

    return TaskRecord(
        id=task_id,
        document=document,
        expected=[expected_for(entity, variant) for entity in entities],
        corpus=CorpusRef(
            name="schemaorg",
            source=Source.SYNTHETIC,
            document_id=task_id,
            content_hash=hashlib.sha256(document.encode("utf-8")).hexdigest(),
        ),
        split=split,
        variant=variant,
        difficulty=difficulty,
        notes=f"variant={variant.value},classes="
        + "|".join(entity.cls.name for entity in entities)
        + (f",notation={notation.value}" if notation is not Notation.CANONICAL else ""),
        catalogue=list(catalogue) if catalogue else None,
        catalogue_text=described,
        answer_schema=shape,
        branches=narrowed,
        embedded_branches=embedded,
        embedded_ranges=embedded_ranges_of(offered) or None,
        value_objects=_value_objects_in(catalogue, classes, variant),
        class_parents=lineage,
        property_ranges=ranges_of(offered, classes) or None,
    )


def _value_objects_in(
    catalogue: tuple[str, ...] | None,
    classes: list[SchemaClass],
    variant: Variant,
) -> list[str] | None:
    """Which of the offered classes are value objects, named as the task names them.

    Resolved against the whole collection, the way :func:`value_object_classes`
    asks to be called: the catalogue is the candidates, and what embeds them
    is most often a class the catalogue does not hold.
    """
    if not catalogue:
        return None
    names = set(value_object_classes(classes))
    by_identifier = {class_identifier(cls.name, variant): cls.name for cls in classes}
    return [identifier for identifier in catalogue if by_identifier.get(identifier) in names]


def ranges_of(offered: list[SchemaClass], targets: list[SchemaClass] | None = None) -> dict[str, list[str]]:
    """Which classes each link property may point at, over the offered set.

    Ranges outside the offered classes are kept. A plan cannot contain an
    entity of a class nobody offered, so such a range simply pins nothing, and
    dropping it here would make an absent target and an unoffered one the same
    silence.

    The links an embedded object carries are in here too, resolved through
    ``targets`` and taken the way :func:`nested_schema` takes them. The class
    standing in ``supply`` is never offered as an answer, so the offered set
    alone leaves the slot naming its product as a free string and that product
    outside the plan. A condition that offers no object has no such slot, and
    a range for a property the schema does not carry pins nothing.
    """
    collection = {cls.name: cls for cls in (offered if targets is None else targets)}
    ranges: dict[str, set[str]] = {}

    def add(items: Iterable[Link]) -> None:
        for link in items:
            if link.ranges:
                ranges.setdefault(link.name, set()).update(link.ranges)

    for cls in offered:
        add(cls.own_links)
        for item in cls.own_nested:
            for name in item.ranges:
                inside = collection.get(name)
                if inside is not None:
                    add(inside.links)
    return {name: sorted(values) for name, values in sorted(ranges.items())}


def described_properties(offered: list[SchemaClass], classes: list[SchemaClass]) -> dict[str, str]:
    """Each property's own description, over the classes a task offers.

    Taken from the offered classes and the objects they write, because a
    nested property is chosen by the same step and on the same evidence as a
    top-level one.

    Here rather than in one corpus, because what a task tells the property
    step a name means is not a property of the corpus that drew it: a pasted
    document offered the same classes has to be told the same things, and a
    second copy of this walk drifted from the first the moment either moved.
    """
    by_name = {cls.name: cls for cls in classes}
    found: dict[str, str] = {}

    def walk(name: str, under: str, seen: frozenset[str]) -> None:
        held = by_name.get(name)
        if held is None or name in seen:
            return
        for item in (*held.slots, *held.links, *held.nested):
            path = f"{under}.{item.name}" if under else item.name
            if item.description:
                # Keyed by path as well as by name. One class's wording for a
                # property is not another's: `ListItem.item` means an entry in
                # a list and `HowToSupply.item` means the thing a procedure
                # consumes, and a map keyed by name alone kept whichever was
                # walked last. The bare name stays as the fallback for a path
                # nothing describes.
                found.setdefault(path, item.description)
                found.setdefault(item.name, item.description)
        for item in held.nested:
            for inner in item.ranges:
                walk(inner, f"{under}.{item.name}" if under else item.name, seen | {name})

    for cls in offered:
        walk(cls.name, "", frozenset())
    return found


def embedded_ranges_of(offered: list[SchemaClass]) -> dict[str, list[str]]:
    """Which classes each object-valued property may hold, over the offered set.

    What :func:`ranges_of` says for a link, said for an embedding. The two
    are kept apart because they are only both true under the condition that
    offers the object: with no object slot in the schema, ``address`` is a
    text slot, and a range declared for it would have the agent rewrite it
    into an enum of planned ids and lose the text the document states.

    A planned entity is absorbed by the property that can hold it, and that
    is the same test a link uses to decide what it may point at, so the
    answer has to be available in the same shape.
    """
    ranges: dict[str, set[str]] = {}
    for cls in offered:
        for item in cls.own_nested:
            if item.ranges:
                ranges.setdefault(item.name, set()).update(item.ranges)
    return {name: sorted(values) for name, values in sorted(ranges.items())}


def top_level_sets(classes: list[SchemaClass], pool: list[SchemaClass] | None = None) -> dict[str, tuple[str, ...]]:
    """The describable classes grouped under the branch of Thing they descend from.

    A catalogue is a choice about what the model is asked to choose between,
    and a count is the wrong way to make it. Twenty-five of 122 leaves the
    answer in or out by accident: a pasted "Andrea works at ExampleCorp" was once
    offered 25 classes holding neither Person nor Organization, so the only
    fitting class was Thing, which declares no links, and the edge had nowhere
    to go.

    The grouping is the ontology's own. Every class reaches Thing, and the
    child of Thing it passes through names the set. Measured over the 122
    describable classes: Intangible 60, CreativeWork 31, MedicalEntity 8,
    Organization 5, Product 4, Place 3, and nine smaller branches.

    Multiple parents take the first, as ``class_parents`` records them. A class
    reachable through two branches is rare here and naming it twice would make
    the sets overlap, which is not what a chooser wants.
    """
    by_name = {cls.name: cls for cls in classes}

    def branch(name: str, seen: frozenset[str] = frozenset()) -> str:
        cls = by_name.get(name)
        if cls is None or not cls.parents or name in seen:
            return name
        if "Thing" in cls.parents:
            return name
        return branch(cls.parents[0], seen | {name})

    grouped: dict[str, list[str]] = {}
    for cls in pool if pool is not None else describable_classes(classes):
        grouped.setdefault(branch(cls.name), []).append(cls.name)
    return {name: tuple(sorted(members)) for name, members in sorted(grouped.items())}
