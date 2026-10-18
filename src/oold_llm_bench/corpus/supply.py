"""Documents whose true graph is a reified relation.

Every corpus here states its facts as properties of one entity, or as a link
from one entity to another. Neither shape can say how much of something a
procedure uses, which is the shape this project is trying to produce: the
amount belongs neither to the procedure nor to the ingredient but to the pair,
and schema.org reifies it as a `HowToSupply` carrying `item` and
`requiredQuantity`.

There was no ground truth for it. Of 359 expected instances harvested from
real pages, none uses `supply`; the five that mention ingredients at all use
`recipeIngredient` with literal strings, because that is what page authors
write. So every judgement about whether a run produced the wanted graph was a
reading of a trace, and a reading cannot be swept over documents or repeats.

Here the graph is true by construction. A procedure is drawn, ingredients are
drawn, an amount is drawn per ingredient, and the document states each one as
a line in a list. What the document says and what the task expects come from
one draw, so the expected supply is the supply, and the pairing between an
ingredient and its amount is recorded rather than inferred from word order.

The expected instances are reified, which is what
:mod:`~oold_llm_bench.extract.json_answer` already does to a produced answer:
the supply is an instance with a key, the holder points at it, and it points
at the ingredient. A flat reading would score a run that gives three cups of
chorizo and four ounces of flour exactly as a correct one.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

from oold_llm_bench.corpus.schemaorg import (
    SchemaClass,
    Variant,
    _ranges_of,
    answer_schema,
    branches_for,
    class_identifier,
    render_class,
)
from oold_llm_bench.grading.triples import Reference, reify
from oold_llm_bench.tasks.models import (
    CorpusRef,
    Difficulty,
    ExpectedInstance,
    Source,
    Split,
    TaskRecord,
)

HOLDER = "HowTo"
"""The class that carries the supplies.

`HowTo` and not `Recipe`, because `supply` is declared on `HowTo` and a
corpus that drew the subclass would be measuring whether a model reaches an
inherited property as well as whether it reaches a nested one. `Recipe` is
what the real pages are, and the two are compared in a condition rather than
confounded in the corpus.
"""

ITEM = "Product"
"""What a packaged supply points at.

A product is a thing offered for sale: a pair of shoes, a concert ticket, a
one kilogram package of sugar. "1 can (400 g) tomatoes" names one, and the
can's own contents are a fact about the can.
"""

MATERIAL = "Substance"
"""What a bulk supply points at.

"200 g flour" names no product. Flour has no weight, no size and no price;
the only weight in the sentence is how much of it this procedure needs. The
class carries fifteen properties and not one of them takes a quantity, so the
amount has nowhere to go but the relation, which is the structural form of
the argument the descriptions were making in words.

Under `MedicalEntity`, which is where schema.org puts matter of defined
composition, so a recipe catalogue built on it carries a medical branch. That
is schema.org's shape and not a claim of this corpus.
"""

SUPPLY = "HowToSupply"
AMOUNT = "QuantitativeValue"
PACKAGE_UNITS = {
    "dry": ("packet", "box", "sachet", "bag"),
    "wet": ("bottle", "can", "jar"),
    "whole": ("bag", "box", "punnet"),
}
"""What a packaged supply is counted in, as against what it contains."""

_UNITS = {
    "dry": ("g", "cups", "tbsp", "tsp", "oz"),
    "wet": ("ml", "cups", "tbsp", "tsp"),
    "whole": ("cloves", "slices", "pieces"),
}
"""What a material is measured in, by what kind of thing it is.

A page does not print "0.25 slices of flour", and a corpus whose documents
do not read like pages measures a model against prose no page contains.
"""

_INGREDIENTS = (
    ("chorizo sausage", "dry"),
    ("olive oil", "wet"),
    ("ancho chili powder", "dry"),
    ("ricotta cheese", "dry"),
    ("cilantro", "dry"),
    ("all-purpose flour", "dry"),
    ("garlic powder", "dry"),
    ("cracked black pepper", "dry"),
    ("cayenne pepper", "dry"),
    ("paprika", "dry"),
    ("baking soda", "dry"),
    ("dark beer", "wet"),
    ("blue corn meal", "dry"),
    ("anaheim chiles", "whole"),
    ("white onion", "whole"),
    ("coriander seed", "dry"),
)
"""Each material and the kind of measure it takes."""

_PROCEDURES = (
    "Chorizo Filling",
    "Cheese Filling",
    "Beer Batter",
    "Standardised Breading",
    "Roasted Pepper Base",
    "Ranchero Sauce",
)


@dataclass(frozen=True)
class Used:
    """One thing a procedure uses, and how much of it.

    ``contains`` is what one package holds, set only where the thing is a
    package. It is a second fact and not a second way of saying the first: a
    recipe needing one can of tomatoes needs one can, and the can holds four
    hundred grams whether or not any recipe opens it. A material has no such
    fact, because flour has no weight of its own and the only weight in the
    sentence is how much of it this procedure needs.
    """

    key: str
    name: str
    amount: float
    unit: str
    packaged: bool = False
    contains: tuple[float, str] | None = None

    @property
    def cls(self) -> str:
        return ITEM if self.packaged else MATERIAL

    @property
    def counted(self) -> str:
        """The unit as the line prints it, which is what the task expects.

        A page writes "2 bags", not "2 bag". Expecting the singular while
        printing the plural scored a model that copied the page as wrong
        twice, once for missing "bag" and once for inventing "bags": 47 of
        each over thirty documents, the largest defect in the run and none of
        it the model's.
        """
        return self.unit if self.amount == 1 or self.contains is None else f"{self.unit}s"

    @property
    def line(self) -> str:
        if self.contains is None:
            return f"{_spell(self.amount)} {self.unit} {self.name}"
        held, unit = self.contains
        return f"{_spell(self.amount)} {self.counted} ({_spell(held)} {unit}) {self.name}"


@dataclass(frozen=True)
class Supplied:
    """One procedure, what it uses, and how much of each."""

    key: str
    name: str
    items: tuple[Used, ...]

    @property
    def document(self) -> str:
        return "\n".join([self.name, "", "Ingredients", *(used.line for used in self.items)])


def _spell(amount: float) -> str:
    """An amount as a page would print it, so the document reads as a page.

    A whole number keeps no decimal point. The corpus states the amount in one
    notation and the task expects the number, so a model that reads `2` where
    the page says `2` is right and nothing has to normalise.
    """
    return str(int(amount)) if amount == int(amount) else str(amount)


def draw_supplied(rng: random.Random, n_items: int, packaged: float = 0.5) -> Supplied:
    """One procedure using ``n_items`` things, each with an amount.

    ``packaged`` is how often a thing is drawn as a package rather than as a
    material, because the two are the distinction the corpus exists to put a
    number on. A material states one quantity and it belongs to the relation.
    A package states two, one of them the relation's and the other the
    package's own, and a graph that collapses them has lost a fact rather
    than tidied one away.
    """
    if not 1 <= n_items <= len(_INGREDIENTS):
        raise ValueError(f"asked for {n_items} ingredients, the corpus names {len(_INGREDIENTS)}")
    drawn = rng.sample(_INGREDIENTS, n_items)
    items: list[Used] = []
    for index, (name, kind) in enumerate(drawn):
        if rng.random() < packaged:
            items.append(
                Used(
                    key=f"e{index + 2}",
                    name=name,
                    amount=rng.choice((1, 2, 3)),
                    unit=rng.choice(PACKAGE_UNITS[kind]),
                    packaged=True,
                    contains=(rng.choice((200, 250, 400, 500, 750)), "ml" if kind == "wet" else "g"),
                )
            )
        else:
            items.append(
                Used(
                    key=f"e{index + 2}",
                    name=name,
                    amount=rng.choice((0.25, 0.5, 1, 2, 3, 4, 8, 12)),
                    unit=rng.choice(_UNITS[kind]),
                )
            )
    return Supplied(key="e1", name=rng.choice(_PROCEDURES), items=tuple(items))


def expected_of(drawn: Supplied) -> list[ExpectedInstance]:
    """What the document says, as instances a scorer can read.

    The supply and the amount are instances of their own rather than values
    written inside the procedure, for the reason the module docstring gives
    and the reason :func:`~oold_llm_bench.grading.triples.reify` gives: a
    relation that carries a qualifier is not a property of either end.
    """
    held: list[ExpectedInstance] = []
    supplies: list[Reference] = []
    for index, used in enumerate(drawn.items, start=1):
        reference, parts = reify(
            f"{drawn.key}-supply{index}",
            SUPPLY,
            {
                "item": Reference(key=used.key),
                "requiredQuantity": {
                    "class_path": AMOUNT,
                    "fields": {"value": used.amount, "unitText": used.counted},
                },
            },
        )
        supplies.append(reference)
        held += [ExpectedInstance(key=k, class_path=c, fields=f, written_inside=True) for k, c, f in parts]
        fields: dict[str, Any] = {"name": used.name}
        if used.contains is not None:
            # What the package holds, which is the package's fact and not the
            # recipe's: the can weighs four hundred grams whether or not any
            # recipe opens it.
            value, unit = used.contains
            weight, inside = reify(
                f"{used.key}-weight",
                AMOUNT,
                {"value": value, "unitText": unit},
            )
            fields["weight"] = weight
            held += [ExpectedInstance(key=k, class_path=c, fields=f, written_inside=True) for k, c, f in inside]
        held.append(ExpectedInstance(key=used.key, class_path=used.cls, fields=fields, mentions=(used.name,)))
    return [
        ExpectedInstance(
            key=drawn.key,
            class_path=HOLDER,
            fields={"name": drawn.name, "supply": supplies},
            mentions=(drawn.name,),
        ),
        *held,
    ]


def _described(offered: list[SchemaClass], classes: list[SchemaClass]) -> dict[str, str]:
    """Each property's own description, over the classes a task offers.

    Taken from the offered classes and the objects they write, because a
    nested property is chosen by the same step and on the same evidence as a
    top-level one.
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


def task_of(
    drawn: Supplied,
    classes: list[SchemaClass],
    *,
    task_id: str,
    split: Split = Split.DEV,
    difficulty: Difficulty = Difficulty.EASY,
    describe_slots: bool = False,
) -> TaskRecord:
    """One drawn procedure as a task, scoreable like every other task here."""
    by_name = {cls.name: cls for cls in classes}
    wanted = (HOLDER, ITEM, MATERIAL)
    offered = [by_name[name] for name in wanted if name in by_name]
    if len(offered) != len(wanted):
        raise ValueError(f"the schema collection is missing one of {wanted}")
    names = [class_identifier(cls.name, Variant.NATIVE) for cls in offered]
    document = drawn.document
    return TaskRecord(
        id=task_id,
        document=document,
        expected=expected_of(drawn),
        corpus=CorpusRef(
            name="supply",
            source=Source.SYNTHETIC,
            document_id=task_id,
            content_hash=hashlib.sha256(document.encode("utf-8")).hexdigest(),
        ),
        split=split,
        difficulty=difficulty,
        catalogue=names,
        catalogue_text={
            cls.name: render_class(
                cls,
                Variant.NATIVE,
                with_links=True,
                offered=names,
                targets=by_name,
                describe_slots=describe_slots,
                # The depth the answer shape uses, so the entry describes
                # every path the offer can carry.
                embed_nested=2,
            )
            for cls in offered
        },
        answer_schema=answer_schema(offered, Variant.NATIVE, with_links=True, embed_nested=2, targets=classes),
        branches=branches_for(offered, Variant.NATIVE, with_links=True, embed_nested=2, targets=classes),
        # What each link may point at. Without it the step is told a link
        # takes a string: `supply.item (string)` beside `material (string)`,
        # with nothing to say one reaches the ingredients and the other does
        # too, and the fill grammar pins neither to a planned key. The corpus
        # built to measure a link did not say what the link ranges over.
        property_ranges=_ranges_of(offered, classes) or None,
        # And the hierarchy the ranges are read against. `item` ranges over
        # `Thing`, the ingredients are `Product`, and without the chain the
        # link reads `points at nothing in this plan` on the one page where
        # everything it could reach is standing.
        class_parents={cls.name: list(cls.parents) for cls in classes},
        # What each property means, which is the only place the profile's
        # refinements reach the step that chooses between names. Without it
        # the offer reads `size (nested: QuantitativeValue)` beside
        # `supply.requiredQuantity.value (number)`, and every word written to
        # tell the two apart is invisible.
        property_text=_described(offered, classes) or None,
        notes=f"corpus=supply,items={len(drawn.items)}",
    )


def generate(
    classes: list[SchemaClass],
    *,
    count: int,
    seed: int = 0,
    n_items: int = 4,
    split: Split = Split.DEV,
    describe_slots: bool = False,
) -> list[TaskRecord]:
    """``count`` tasks, reproducible from the seed alone."""
    rng = random.Random(seed)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
    return [
        task_of(
            draw_supplied(rng, n_items),
            classes,
            task_id=f"supply-{seed}-{index}",
            split=split,
            describe_slots=describe_slots,
        )
        for index in range(count)
    ]
