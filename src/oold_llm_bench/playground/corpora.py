"""The class collection the playground extracts against, and the tasks it loads.

schema.org is the default and the one the graph view is designed around: it
has a class hierarchy and object-valued properties, so a document can carry an
edge and a picture of the answer is worth drawing. The quantity corpus has
neither, and is offered beside it because it costs nothing to offer.

Three more sources read real or semi-real documents rather than a generation:
``wikidata-schemaorg`` is an encyclopaedia lead with Wikidata's claims as its
ground truth, ``linked-articles`` is the same lead with a mention it makes of
another entity in the same corpus, and ``sequence`` is a generated entity's
own facts split across several documents, so the graph grows one real fold at
a time instead of starting over on every task. All three are read-only here:
they load a corpus built and cached elsewhere
(:mod:`oold_llm_bench.corpus.wikidata_schemaorg`,
:mod:`oold_llm_bench.corpus.linked_articles`,
:mod:`oold_llm_bench.corpus.sequence`) and never write to it.

The schema.org module is a generated artefact held outside this repository, so
a fresh clone does not have it. Every entry point here therefore names the
directory it wanted and what to set, rather than failing on a missing file
several frames down. :func:`~oold_llm_bench.corpus.provenance.corpus_digest`
is reported with it, because a directory that half arrived still loads.

Nothing here decides what a run looks like. It produces task records, which is
the only thing the runner and the grader accept.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from oold_llm_bench.corpus import schemaorg as so
from oold_llm_bench.corpus.provenance import CorpusDigest, corpus_digest
from oold_llm_bench.corpus.quantities import QuantityKind
from oold_llm_bench.corpus.wiki_measurements import load_examples, read_corpus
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
    "ALL_CLASSES",
    "CORPORA",
    "DEMO_CLASSES",
    "NAME_SLOT",
    "SCHEMAS_ENV",
    "MissingSchemas",
    "SchemaCorpus",
    "TaskLibrary",
    "catalogue_sets",
    "declared_properties",
    "is_scoreable",
    "linked_articles_tasks",
    "load_schemaorg",
    "paste_task",
    "schemaorg_tasks",
    "schemas_directory",
    "sequence_tasks",
    "wiki_tasks",
    "wikidata_schemaorg_tasks",
]

SCHEMAS_ENV = "OOLD_BENCH_SCHEMAS"
"""Where the generated schema.org module sits.

Named the way the rest of this package names what it reads from the
environment, and required rather than guessed: a default path that happens to
exist on one machine is how two people compare answers measured against two
different generations of a corpus.
"""

ALL_CLASSES = "all"
"""The set offering every describable class, and the default for a paste."""

DEMO_CLASSES = "demo"
"""A hand-picked set, small enough to describe and wide enough to answer with.

The branch sets are the ontology's own, which is what makes them honest and
also what makes them coarse: CreativeWork is 175 classes and Organization 154,
so a demonstration asking for both and capping the result to twenty-five gets
twenty-five in alphabetical order and not one of the classes it needed. That
is the failure :func:`catalogue_sets` warns about, arrived at from the other
direction.

So this one is named rather than derived, and the names are the questions a
demonstration asks: who someone works for, where they live, what a procedure
consumes and how much of it.
"""

_DEMO_MEMBERS = (
    "Person",
    "Organization",
    "Place",
    "HowTo",
    "Product",
    "Substance",
    "Event",
    "Occupation",
    "Offer",
)
"""What :data:`DEMO_CLASSES` offers, filtered to what a collection holds.

Filtered rather than asserted, because a caller may have loaded a subset and
a set naming a class that is not there would refuse to build at all.

`HowTo` and not `Recipe`, though a recipe is what the documents are.
:func:`~oold_llm_bench.corpus.schemaorg.embedded_for` renders declared
embeddings only, by `own_nested`, because inheritance turns 159 declarations
into 309 and a class described by the addresses an ancestor admits is
described by its ancestor. `supply` is declared on `HowTo`, so `Recipe`
inherits it and its branch carries no such property: offered both, a model
picks `Recipe`, which reads better, and the relation it then needs is not
there. The supply corpus draws `HowTo` for the same reason.

`CreativeWork` is left out on the same argument from the other end. It is the
ancestor that declares none of this and fits everything, and offered beside
`HowTo` it took the procedure: a recipe came back typed `CreativeWork` with
four entities and no edges, because nothing it declares could hold one. A set
offering a relation and the relation-less class above it is offering the
model a way to decline the relation.
"""

CORPORA = ("schemaorg", "wiki-measurements", "wikidata-schemaorg", "linked-articles", "sequence")
"""The task sources the playground offers, default first."""

SEQUENCE_DOCUMENTS = 3
"""Documents per drawn sequence, the module's own default.

Named here rather than only passed along, because :func:`sequence_tasks`
turns a count of *documents* in the task selector into a count of *sequences*
to draw, and the two would drift apart silently if this were repeated as a
literal at both call sites.
"""

MIN_OWN_SLOTS = 0
"""How many properties of its own a class needs to be offered.

None. A class declaring nothing of its own still has its own description, and
may narrow an inherited property's description or range, which is a difference
the answer turns on. It is also what lets a link be pinned at all: `ItemList`
and `HowToSupply` declare nothing and are what `recipeIngredient` and `supply`
range over, so a filter on declared slots leaves those links pointing at
classes no plan can contain.

Generation is the one caller that needs more, and it narrows for itself: see
:func:`_deep_enough`.
"""


def _deep_enough(pool: list[so.SchemaClass], n_slots: int) -> list[so.SchemaClass]:
    """The classes that can supply a draw of this many properties.

    Narrowed here and not by lowering ``n_slots`` to what a class happens to
    have. A document drawn from fewer properties than asked is a different
    document, and a corpus that quietly shortened some of them would report a
    model as answering a four-slot task it was never given.
    """
    return [cls for cls in pool if len(cls.own_slots) >= n_slots]


class MissingSchemas(RuntimeError):
    """The schema collection is not where it was expected.

    Its own type so a caller can say what to do about it, which is a different
    message from a corpus that is present and unreadable.
    """


@dataclass(frozen=True)
class SchemaCorpus:
    """The schema.org module, read once and reported with its digest."""

    directory: Path
    digest: CorpusDigest
    classes: list[so.SchemaClass]
    """Everything the module declares, which is what supplies the hierarchy."""
    describable: list[so.SchemaClass]
    """Those with enough properties of their own to write a document about."""
    linked: list[so.SchemaClass]
    """Those that can carry an edge, which is the pool a linked draw uses."""

    @property
    def catalogue(self) -> tuple[str, ...]:
        return tuple(sorted(cls.name for cls in self.describable))

    def describe(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "digest": str(self.digest),
            "files": self.digest.files,
            "classes": len(self.classes),
            "describable": len(self.describable),
            "linked": len(self.linked),
        }


def schemas_directory(explicit: str | Path | None = None) -> Path:
    """The schema collection's directory, or a message saying how to set it."""
    raw = explicit or os.environ.get(SCHEMAS_ENV)
    if not raw:
        raise MissingSchemas(
            f"no schema collection: pass a directory or set {SCHEMAS_ENV} to the generated "
            f"schema.org module, the one holding *.schema.json"
        )
    directory = Path(raw).expanduser()
    if not directory.is_dir():
        raise MissingSchemas(f"{directory} is not a directory, so there is no schema collection to read")
    if not any(directory.glob("*.schema.json")):
        raise MissingSchemas(f"{directory} holds no *.schema.json, so it is not a generated schema module")
    return directory


def load_schemaorg(directory: str | Path | None = None) -> SchemaCorpus:
    """Read the schema.org module and the three pools a draw needs."""
    path = schemas_directory(directory)
    classes = so.load_classes(path)
    if not classes:
        raise MissingSchemas(f"{path} parsed to no classes, so the module is not the one this expects")
    describable = so.describable_classes(classes, min_own_slots=MIN_OWN_SLOTS)
    return SchemaCorpus(
        directory=path,
        digest=corpus_digest(path, "*.schema.json"),
        classes=classes,
        describable=describable,
        linked=so.linked_classes(describable),
    )


def schemaorg_tasks(
    corpus: SchemaCorpus,
    *,
    count: int = 12,
    seed: int = 1,
    linked: bool = True,
    n_entities: int = 2,
    n_slots: int = 4,
    split: Split = Split.DEV,
) -> list[TaskRecord]:
    """Generated schema.org documents, linked by default.

    Linked because the edge is what this view was built to show. A flat draw
    expects one entity per document and asserts no edge, which makes the graph
    a list with extra steps.

    The seed is the whole of the randomness, so a task id here names the same
    document as a task id in a grid run with the same seed.
    """
    pool = _deep_enough(corpus.linked if linked else corpus.describable, n_slots)
    if not pool:
        raise MissingSchemas(
            f"no class in the schema collection declares the {n_slots} properties a document is drawn from"
        )
    catalogue = corpus.catalogue
    return [
        so.generate_task(
            corpus.classes,
            task_id=f"pg-schemaorg-{seed + index}",
            seed=seed + index,
            n_entities=n_entities if linked else 1,
            n_slots=n_slots,
            linked=linked,
            draw_from=pool,
            catalogue=catalogue,
            describe_catalogue=True,
            split=split,
            difficulty=Difficulty.MEDIUM,
        )
        for index in range(count)
    ]


def wiki_tasks(*, count: int = 12, split: Split = Split.DEV) -> list[TaskRecord]:
    """Real Wikipedia sentences, with the reading their annotation marks.

    The quantity kinds are read off the corpus itself rather than off the QUDT
    module, so this option needs no second directory. Every unit a kind admits
    here is a unit some example states, which is narrower than the QUDT
    enumeration and is stated so nobody reads the catalogue as the full one.
    """
    corpus = read_corpus()
    units: dict[str, set[str]] = {}
    for example in corpus.examples:
        units.setdefault(example.kind, set()).add(example.unit)
    kinds = [QuantityKind(name=name, units=tuple(sorted(seen))) for name, seen in sorted(units.items())]
    tasks = load_examples(kinds, split=split)
    return tasks[:count]


def wikidata_schemaorg_tasks(*, count: int = 12, split: Split = Split.DEV) -> list[TaskRecord]:
    """Encyclopaedia leads, with Wikidata's claims as the ground truth.

    The catalogue and the grounded facts are committed
    (:mod:`oold_llm_bench.corpus.wikidata_schemaorg`); the leads themselves are
    CC BY-SA 4.0 and are not, so they come from whichever of a local harvest or
    the published Hub dataset :func:`~oold_llm_bench.experiments.corpora.documents_for`
    finds first. Its own exception already names the two ways to obtain them,
    so nothing here repeats that message.

    Returned in the file's own order rather than balanced across classes the
    way a grid run would: a playground task is picked by a person reading the
    list, not drawn for a mean, and the first ``count`` is the simplest order
    to explain.
    """
    from oold_llm_bench.corpus.wikidata_schemaorg import load_entities
    from oold_llm_bench.experiments.corpora import documents_for

    return load_entities(documents_for(), split=split)[:count]


def linked_articles_tasks(*, count: int = 12, split: Split = Split.DEV) -> list[TaskRecord]:
    """One source lead per task, with a link its text makes to another entity.

    Reads the same leads :func:`wikidata_schemaorg_tasks` does, plus the
    harvested wikilinks :mod:`oold_llm_bench.corpus.linked_articles` grounds
    against them; both are checked against the catalogue's own hashes there,
    not here. A source document carries no facts about its target beyond the
    name the harvest kept, so the interesting read-out is whether the graph
    draws the edge at all and not what it drew at the far end.
    """
    from oold_llm_bench.corpus.linked_articles import load_linked_articles
    from oold_llm_bench.experiments.corpora import documents_for

    return load_linked_articles(documents_for(), split=split)[:count]


def sequence_tasks(
    corpus: SchemaCorpus,
    *,
    count: int = 4,
    seed: int = 1,
    n_slots: int = 6,
    n_documents: int = SEQUENCE_DOCUMENTS,
    overlap: int = 1,
    conflict_rate: float = 0.5,
) -> list[TaskRecord]:
    """One entity's facts, split across ``n_documents`` steps, ``count`` times.

    Loading these in the order returned and submitting each is the corpus's
    own natural use: :mod:`oold_llm_bench.corpus.sequence`'s module docstring
    calls dedup and merge the two capabilities a single-document corpus has no
    ground truth for, and a growing playground graph is exactly where both are
    exercised one document at a time instead of inside a grader. ``conflict_rate``
    defaults away from the generator's own ``0.0`` so a step through the
    default offering has a contradiction to fold and not only an addition.

    Drawn only from classes that declare a slot a sentence can name the entity
    by (:func:`~oold_llm_bench.corpus.schemaorg.designating_slots`): without
    one, nothing in a later document would read as being about the entity the
    first one introduced, and :func:`~oold_llm_bench.corpus.sequence.draw_sequence`
    refuses to draw such a class. A third of this corpus's describable classes
    have no such slot, so the pool here is narrower than :attr:`SchemaCorpus.describable`.
    """
    from oold_llm_bench.corpus.sequence import generate_sequence, tasks_of

    pool = _deep_enough([cls for cls in corpus.describable if so.designating_slots(cls)], n_slots)
    if not pool:
        raise MissingSchemas(
            "no describable class in this schema collection names its entries by a text slot and "
            f"declares the {n_slots} properties a sequence is drawn from"
        )
    tasks: list[TaskRecord] = []
    for index in range(count):
        item = generate_sequence(
            pool,
            seed=seed + index,
            n_slots=n_slots,
            n_documents=n_documents,
            overlap=overlap,
            conflict_rate=conflict_rate,
        )
        tasks += tasks_of(item, task_id=f"pg-sequence-{seed + index}")
    return tasks


PASTE_SHAPES = 3
"""Catalogue shapes a library keeps before it drops the one built first.

Keeping every combination a long session ticked through would be a leak in
the one place that holds the most per entry: the shape over all 906 classes
measured 35 MB held, against 2 MB for the demonstration set. Three, because
what a reader has in play at once is the set they opened on and the one or
two they are comparing it with, not every set they have ever selected.
"""


def _drawn(corpus: SchemaCorpus, choice: str, count: int) -> list[TaskRecord]:
    """The documents one named corpus offers a selector."""
    if choice == "wiki-measurements":
        return wiki_tasks(count=count)
    if choice == "wikidata-schemaorg":
        return wikidata_schemaorg_tasks(count=count)
    if choice == "linked-articles":
        return linked_articles_tasks(count=count)
    if choice == "sequence":
        # A count of documents in the selector, not of sequences: the control
        # a caller is given is one number of documents per corpus, and a
        # second number meaning something else would need its own widget to
        # explain it.
        return sequence_tasks(corpus, count=max(1, count // SEQUENCE_DOCUMENTS))
    return schemaorg_tasks(corpus, count=count)


class TaskLibrary:
    """The documents a selector offers, drawn once and read by every session.

    Generation is the whole of the cost. Twelve schema.org documents measured
    38 seconds against 1 second for :func:`load_schemaorg` beside them, and a
    Panel server builds one session object per browser tab, so every tab and
    every reload drew the same twelve again: three consecutive requests for
    the first page measured 42.2, 41.4 and 42.7 seconds.

    Shared because a :class:`~oold_llm_bench.tasks.models.TaskRecord` is
    frozen and a draw is a function of the collection and the seed, so two
    sessions reading one list cannot see each other through it. What a session
    keeps of its own is which task it loaded and the graph it folded, and
    neither is in here.

    Drawn under a lock, so the second tab to ask for a corpus nobody has
    selected yet waits on the first one's draw rather than spending the same
    half minute beside it.
    """

    def __init__(self, corpus: SchemaCorpus, *, count: int = 12) -> None:
        self.corpus = corpus
        self.count = count
        self._held: dict[str, tuple[TaskRecord, ...]] = {}
        self._shapes: dict[tuple[tuple[str, ...], str], TaskRecord] = {}
        self._lock = Lock()

    def tasks(self, choice: str) -> list[TaskRecord]:
        """What one corpus offers, drawn on the first ask and kept after it.

        A fresh list over the kept records every time. The records are frozen
        and the list holding them is not, so a caller that sorted or trimmed
        the returned list in place would be editing what every other session
        reads.
        """
        with self._lock:
            held = self._held.get(choice)
            if held is None:
                held = tuple(_drawn(self.corpus, choice, self.count))
                self._held[choice] = held
        return list(held)

    def paste(
        self,
        document: str,
        *,
        catalogue_set: str | Sequence[str] = ALL_CLASSES,
        task_id: str = "pg-pasted",
    ) -> TaskRecord:
        """A pasted document on a catalogue shape built at most once.

        The shape is what costs: 6.1 seconds for `all`, against nothing for
        the document. It is read out of the box on every control change as
        well as at session start, so a session that had to build its own paid
        it again each time a widget moved.

        A server warms the sets it was started with. It cannot warm the rest:
        a session picks its own, from its widgets and from what its URL asked
        for, so the first one to name a set builds that shape and every
        session after it reads the same one.
        """
        key = (_set_names(catalogue_set), task_id)
        with self._lock:
            shape = self._shapes.get(key)
            if shape is None:
                shape = _paste_shape(self.corpus, catalogue_set, task_id)
                self._shapes[key] = shape
                while len(self._shapes) > PASTE_SHAPES:
                    self._shapes.pop(next(iter(self._shapes)))
        return _with_document(shape, document, task_id)

    def warm(self, *choices: str) -> TaskLibrary:
        """Draw the named corpora now, so that no session waits for them.

        Called before a server accepts connections, with the corpus the
        selector opens on. The other four are left to whichever session first
        selects one: three of them read a harvest obtained outside this
        repository, and drawing them here would turn a download nobody made
        into a server that refuses to start.
        """
        for choice in choices or (CORPORA[0],):
            self.tasks(choice)
        return self


NAME_SLOT = "name"
"""The property a pasted document names its entities by.

Withheld by the generated corpus on purpose: ``name`` is Thing's, every class
inherits it, and a document built from it would describe most classes with the
same four properties, so the choice of class would stop mattering. The slot cap
then cuts the inherited slots off entirely and no offered class carries it.

A pasted sentence is not a generated one. It says "Andrea works at ExampleCorp",
and a catalogue with nowhere to put "Andrea" pushed the model into
``additionalName`` on one run and ``address`` on the next. The label the graph
draws and the value two turns are compared on both come from here, so the slot
is added back for a paste and for nothing else.

It is also the field the placeholder expectation carries. A task record refuses
an expectation with no values, and a pasted document has no ground truth to put
there, so the placeholder holds this slot empty and nothing scores it.
"""


def paste_task(
    corpus: SchemaCorpus,
    document: str,
    *,
    catalogue_set: str | Sequence[str] = ALL_CLASSES,
    task_id: str = "pg-pasted",
) -> TaskRecord:
    """A pasted document, offered the named class sets and no ground truth.

    The catalogue is chosen by name and never by count. A condition trims
    around the classes an expectation names, which is right where the answer
    is known and impossible where the expectation is a placeholder. Trimming
    here on a fixed shuffle instead makes the offered list arbitrary: "Andrea
    works at ExampleCorp" is shown 25 classes holding neither Person nor
    Organization, the plan picks Thing, which declares no links, so the edge
    cannot be expressed and the answer carries none.

    Several sets may be named and the catalogue is their union, because the
    sets are branches of Thing and a sentence rarely stays inside one.
    "Andrea works at ExampleCorp" needs Person and Organization, which are two
    branches, and `all` is the only single set holding both: 122 classes whose
    property union is an answer schema of several hundred slots that a small
    model fills with nulls.

    The reference draw is linked, so the answer schema carries the link
    properties of the offered classes and the ranges that pin them. Without
    that an edge has no slot to be written in, which is how a pasted document
    came back with its relation flattened into a text field.

    The record carries no usable expectation, so nothing scores it. That is
    why the playground shows the score panel only for a corpus task.

    Built in two halves, because only one of them costs anything. The shape
    over the offered classes measured 6.1 seconds for `all`; swapping the
    document into it measured nothing at all. :class:`TaskLibrary` keeps the
    first half and repeats the second, which is why they are separable here.
    """
    return _with_document(_paste_shape(corpus, catalogue_set, task_id), document, task_id)


def _paste_shape(corpus: SchemaCorpus, catalogue_set: str | Sequence[str], task_id: str) -> TaskRecord:
    """Everything a pasted document's record holds except the document.

    The answer shape, the branches, the ranges and the described catalogue,
    all of them functions of the offered classes and none of them of the text
    in the box.
    """
    catalogue = _catalogue_for(corpus, catalogue_set)
    offered = set(catalogue)
    # Drawn from the offered classes only. A draw from the whole pool can land
    # on a class the set left out, and a task record refuses a catalogue that
    # omits a class its expectation names.
    describable = [cls for cls in corpus.describable if cls.name in offered]
    linkable = [cls for cls in corpus.linked if cls.name in offered]
    linked = len(linkable) >= 2
    reference = so.generate_task(
        corpus.classes,
        task_id=task_id,
        seed=0,
        n_entities=2 if linked else 1,
        linked=linked,
        draw_from=linkable if linked else describable,
        catalogue=catalogue,
        describe_catalogue=True,
    )
    return reference.model_copy(
        update={
            "expected": [ExpectedInstance(key="pasted", class_path=catalogue[0], fields={NAME_SLOT: ""})],
            "notes": "pasted into the playground; the expectation is a placeholder and is never scored",
            **_naming(_over_the_catalogue(corpus, catalogue), reference, catalogue),
        }
    )


def _with_document(shape: TaskRecord, document: str, task_id: str) -> TaskRecord:
    """One catalogue shape as the record for the text that was pasted into it.

    A shallow copy, so the shape's schema and branches are shared rather than
    rebuilt. They are read and never written: the runner deep-copies the
    answer schema before it trims one.
    """
    return shape.model_copy(
        update={
            "document": document,
            "corpus": CorpusRef(source=Source.MANUAL, document_id=task_id, content_hash=_hash(document)),
        }
    )


def _over_the_catalogue(corpus: SchemaCorpus, catalogue: tuple[str, ...]) -> dict[str, Any]:
    """The answer shape built for every offered class, not for a drawn pair.

    What a reference draw produces is the shape *that draw* needed: literal
    slots for the classes it visited, links only between the two entities it
    linked, and no embedded object at all. The document is then swapped in
    underneath it. For a pasted recipe that meant `supply` appeared nowhere in
    a 56,000-character schema, so no arm could express the relation and the
    graph came back as entities with no edges, whichever arm was chosen.

    So the shape is built from the offered classes directly, the way a corpus
    that measures a relation builds it: links on, objects embedded two deep,
    and the ranges and parents that let a link be pinned to the plan. The
    draw is still what names the catalogue and writes its prose.
    """
    offered = [cls for cls in corpus.classes if cls.name in set(catalogue)]
    if not offered:
        return {}
    return {
        "answer_schema": so.answer_schema(
            offered, Variant.NATIVE, with_links=True, embed_nested=2, targets=corpus.classes
        ),
        "branches": so.branches_for(offered, Variant.NATIVE, with_links=True, embed_nested=2, targets=corpus.classes),
        "property_ranges": so.ranges_of(offered, corpus.classes) or None,
        "class_parents": {cls.name: list(cls.parents) for cls in corpus.classes},
        "property_text": so.described_properties(offered, corpus.classes) or None,
    }


def _naming(wide: dict[str, Any], reference: TaskRecord, catalogue: tuple[str, ...]) -> dict[str, Any]:
    """The task fields that carry :data:`NAME_SLOT` into every offered class.

    ``wide`` is the shape built over the whole catalogue by
    :func:`_over_the_catalogue`, and it is what gets the slot. Applied to the
    reference draw's shape instead, as it was, the wide one was computed and
    then written over by the narrow one in the same update, so the work was
    done and discarded: `supply` was built and did not survive the merge.
    """
    slot = {"type": "string", "description": "The name the document gives this entity."}
    shape = wide.get("answer_schema") or reference.answer_schema
    if shape is not None:
        shape = copy.deepcopy(shape)
        shape["properties"]["entities"]["items"]["properties"].setdefault(NAME_SLOT, slot)
    held = wide.get("branches") or reference.branches
    branches = None
    if held is not None:
        branches = {name: {NAME_SLOT: dict(slot), **copy.deepcopy(props)} for name, props in held.items()}
    described = reference.catalogue_text
    if described:
        described = {name: _named_entry(text) for name, text in described.items() if name in set(catalogue)}
    return {**wide, "answer_schema": shape, "branches": branches, "catalogue_text": described}


def _named_entry(text: str) -> str:
    """One catalogue entry with the name slot listed among its properties."""
    lines = text.splitlines()
    line = f"  {NAME_SLOT} (text)"
    if line in lines:
        return text
    after = next((i for i, one in enumerate(lines) if one.startswith("  parent:")), 0)
    return "\n".join([*lines[: after + 1], line, *lines[after + 1 :]])


def is_scoreable(task: TaskRecord) -> bool:
    """Whether this task carries ground truth worth showing a score against."""
    return not (len(task.expected) == 1 and task.expected[0].fields == {NAME_SLOT: ""})


def _hash(document: str) -> str:
    import hashlib

    return hashlib.sha256(document.encode("utf-8")).hexdigest()


def declared_properties(classes: Sequence[so.SchemaClass]) -> dict[str, str]:
    """The spelling schema.org declares for a property, by its normalised form.

    Everything downstream of the grader keys a property the way
    :func:`~oold_llm_bench.grading.triples.normalise_property` does, folding
    case and separators, so ``requiredQuantity`` reaches the graph as
    ``required_quantity``. That is the right key for comparing two answers and
    the wrong name for a vocabulary: ``https://schema.org/required_quantity``
    does not exist, and a query written against schema.org's own spelling
    matched nothing and said nothing about why.

    Read by the projection a question is put to and by the picture beside it,
    from this one map. Both ask the same thing of it, and a second mapping
    kept for the picture alone would be somewhere for the two to drift apart:
    a reader would be asking about ``requiredQuantity`` and reading an edge
    drawn under whatever the other list happened to hold.

    Read off the loaded classes rather than a list kept here, because the
    collection is what the extraction was offered and a second list is a
    second thing to keep in step with it. The classes and not the
    :class:`SchemaCorpus` holding them, because the three pools a draw needs
    are not part of this question.

    A form two declared names share is left out, and the projection then keeps
    the normalised spelling: one of the two would be wrong on every row of the
    other, and a name nothing declares is at least a name no query will have
    been written against by mistake. Measured on schema.org, no pair of the
    1,438 declared properties collides.
    """
    from oold_llm_bench.grading.triples import normalise_property

    seen: dict[str, set[str]] = {}
    for cls in classes:
        for prop in (*cls.slots, *cls.links, *cls.nested):
            seen.setdefault(normalise_property(prop.name), set()).add(prop.name)
    return {key: next(iter(names)) for key, names in seen.items() if len(names) == 1}


def catalogue_sets(corpus: SchemaCorpus) -> dict[str, tuple[str, ...]]:
    """The named class sets a paste may be offered, largest first.

    A count is the wrong way to choose a catalogue. Twenty-five of 122 leaves
    the answer in or out by accident, and "Andrea works at ExampleCorp" was once
    shown 25 classes holding neither Person nor Organization, so the plan
    picked Thing, which declares no links, and the edge had nowhere to go.

    The names are the ontology's own: the child of Thing each class descends
    through. A reader choosing "Organization" knows what they are asking for in
    a way that "25" cannot express.

    The sets do not overlap and a document does not respect them, so they are
    meant to be combined: Person holds one class and Organization five, and the
    two together are the six a sentence about employment needs.
    """
    sets = {ALL_CLASSES: tuple(corpus.catalogue)}
    held = set(corpus.catalogue)
    demo = tuple(name for name in _DEMO_MEMBERS if name in held)
    if demo:
        sets[DEMO_CLASSES] = demo
    grouped = so.top_level_sets(corpus.classes, corpus.describable)
    for name, members in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        sets[name] = members
    return sets


def _set_names(chosen: str | Sequence[str]) -> tuple[str, ...]:
    """A choice of sets as one key, however it was spelled.

    Sorted and deduplicated for the same reason :func:`_catalogue_for` sorts
    the members it unions: naming two sets in either order is one choice, so
    it is one entry in whatever is holding what that choice built.
    """
    names = (chosen,) if isinstance(chosen, str) else tuple(chosen)
    return tuple(sorted(set(names))) or (ALL_CLASSES,)


def _catalogue_for(corpus: SchemaCorpus, chosen: str | Sequence[str]) -> tuple[str, ...]:
    """The classes the named sets offer between them, in corpus order.

    Sorted rather than concatenated, so naming two sets in either order gives
    the same catalogue and two runs of one choice are the same run.
    """
    names = [chosen] if isinstance(chosen, str) else list(chosen)
    if not names:
        names = [ALL_CLASSES]
    sets = catalogue_sets(corpus)
    unknown = [name for name in names if name not in sets]
    if unknown:
        raise KeyError(f"unknown class set {unknown[0]!r}, expected one of {sorted(sets)}")
    return tuple(sorted({member for name in names for member in sets[name]}))
