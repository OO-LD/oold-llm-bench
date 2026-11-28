"""Documents whose true graph is a reified relation.

The corpus exists so that "did the run produce the wanted graph" is a number
rather than a reading of a trace. The test that matters is the last one here:
an answer that pairs the right amounts with the wrong ingredients has to score
below one, or the corpus is measuring presence and calling it structure.
"""

import random

import pytest

from oold_llm_bench.corpus.schemaorg import load_classes
from oold_llm_bench.corpus.supply import (
    AMOUNT,
    HOLDER,
    ITEM,
    MATERIAL,
    SUPPLY,
    _spell,
    draw_supplied,
    expected_of,
    generate,
)
from oold_llm_bench.grading.triples import Dimension, Reference


@pytest.fixture(scope="module")
def classes():
    """The real collection, because the shape under test is schema.org's own:
    `HowTo.supply` holds a `HowToSupply`, which takes `item` from `ListItem`
    and `requiredQuantity` from `HowToItem`. A hand-built corpus would be
    asserting the fixture rather than the schema."""
    from oold_llm_bench.playground.corpora import MissingSchemas, schemas_directory

    try:
        return load_classes(schemas_directory(), strict_readings=True)
    except MissingSchemas as absent:
        pytest.skip(str(absent))


class TestWhatIsDrawn:
    def test_every_ingredient_gets_an_amount_and_a_unit(self):
        drawn = draw_supplied(random.Random(1), 5)  # noqa: S311
        assert len(drawn.items) == 5
        for used in drawn.items:
            assert used.name and used.unit and used.amount > 0

    def test_the_document_states_each_one_as_a_line(self):
        drawn = draw_supplied(random.Random(2), 3)  # noqa: S311
        lines = drawn.document.splitlines()
        for used in drawn.items:
            assert any(used.name in line and used.unit in line for line in lines), used.name

    def test_a_whole_amount_is_written_without_a_decimal_point(self):
        drawn = draw_supplied(random.Random(3), 8)  # noqa: S311
        whole = [used.amount for used in drawn.items if used.amount == int(used.amount)]
        assert whole, "this seed drew no whole amounts"
        assert ".0 " not in drawn.document

    def test_the_seed_is_the_whole_of_the_randomness(self):
        assert draw_supplied(random.Random(7), 4) == draw_supplied(random.Random(7), 4)  # noqa: S311

    def test_more_ingredients_than_the_corpus_names_is_refused(self):
        with pytest.raises(ValueError, match="the corpus names"):
            draw_supplied(random.Random(1), 999)  # noqa: S311


class TestTheExpectedGraph:
    def test_the_holder_points_at_a_supply_per_ingredient(self):
        drawn = draw_supplied(random.Random(4), 3)  # noqa: S311
        holder = expected_of(drawn)[0]
        assert holder.class_path == HOLDER
        assert len(holder.fields["supply"]) == 3
        assert all(isinstance(one, Reference) for one in holder.fields["supply"])

    def test_each_supply_names_one_item_and_one_amount(self):
        held = {one.key: one for one in expected_of(draw_supplied(random.Random(5), 3))}  # noqa: S311
        supplies = [one for one in held.values() if one.class_path == SUPPLY]
        assert len(supplies) == 3
        for supply in supplies:
            assert isinstance(supply.fields["item"], Reference)
            amount = held[supply.fields["requiredQuantity"].key]
            assert amount.class_path == AMOUNT
            assert set(amount.fields) == {"value", "unitText"}

    def test_the_pairing_is_recorded_and_not_left_to_word_order(self):
        """Which amount belongs to which ingredient is the one thing a flat
        reading loses, so it is the one thing the corpus has to state."""
        drawn = draw_supplied(random.Random(6), 4)  # noqa: S311
        held = {one.key: one for one in expected_of(drawn)}
        for used in drawn.items:
            supply = next(
                one for one in held.values() if one.class_path == SUPPLY and one.fields["item"].key == used.key
            )
            quantity = held[supply.fields["requiredQuantity"].key]
            assert held[used.key].fields["name"] == used.name
            assert quantity.fields == {"value": used.amount, "unitText": used.counted}

    def test_the_reified_instances_are_marked_as_written_inside(self):
        """They are never named by the document and never chosen from the
        catalogue, which is what exempts them from covering it."""
        held = expected_of(draw_supplied(random.Random(8), 2))  # noqa: S311
        inside = {one.class_path for one in held if one.written_inside}
        outside = {one.class_path for one in held if not one.written_inside}
        assert inside <= {SUPPLY, AMOUNT}
        assert outside <= {HOLDER, ITEM, MATERIAL}


class TestTheTask:
    def test_the_catalogue_offers_only_what_identify_may_choose(self, classes):
        task = generate(classes, count=1, n_items=2)[0]
        assert set(task.catalogue or ()) == {HOLDER, ITEM, MATERIAL}

    def test_the_answer_shape_reaches_the_supply(self, classes):
        task = generate(classes, count=1, n_items=2)[0]
        assert "supply" in str(task.answer_schema)
        assert "requiredQuantity" in str(task.answer_schema)

    def test_every_reference_reaches_an_expected_instance(self, classes):
        """The TaskRecord validator says so; this says the corpus relies on
        it rather than on the validator being remembered."""
        task = generate(classes, count=3, n_items=4)[0]
        keys = {one.key for one in task.expected}
        for one in task.expected:
            for value in one.fields.values():
                for item in value if isinstance(value, list) else [value]:
                    if isinstance(item, Reference):
                        assert item.key in keys

    def test_the_seed_reproduces_the_document(self, classes):
        first = generate(classes, count=2, seed=11, n_items=3)
        second = generate(classes, count=2, seed=11, n_items=3)
        assert [one.document for one in first] == [one.document for one in second]


class TestTheScoreRewardsTheStructure:
    """An answer that states every ingredient and every amount, paired the
    wrong way round, is a different graph and has to score as one.
    """

    def _produced(self, drawn, swap=False):
        from oold_llm_bench.grading.triples import Triple, TripleSet, normalise_property

        amounts = [(used.amount, used.counted) for used in drawn.items]
        if swap:
            amounts = amounts[1:] + amounts[:1]
        triples, classes = set(), {}
        classes["p1"] = HOLDER
        triples.add(Triple(entity="p1", prop="name", value=drawn.name))
        for index, (used, (amount, unit)) in enumerate(zip(drawn.items, amounts, strict=True)):
            item, supply, quantity = f"i{index}", f"s{index}", f"q{index}"
            classes[item], classes[supply], classes[quantity] = used.cls, SUPPLY, AMOUNT
            triples.add(Triple(entity="p1", prop="supply", value=Reference(key=supply)))
            triples.add(Triple(entity=item, prop="name", value=used.name))
            triples.add(Triple(entity=supply, prop="item", value=Reference(key=item)))
            triples.add(
                Triple(entity=supply, prop=normalise_property("requiredQuantity"), value=Reference(key=quantity))
            )
            triples.add(Triple(entity=quantity, prop="value", value=amount))
            triples.add(Triple(entity=quantity, prop=normalise_property("unitText"), value=unit))
            if used.contains is not None:
                # What the package holds is the package's own fact, stated
                # beside how many packages the procedure needs.
                held, inside = used.contains
                weight = f"w{index}"
                classes[weight] = AMOUNT
                triples.add(Triple(entity=item, prop="weight", value=Reference(key=weight)))
                triples.add(Triple(entity=weight, prop="value", value=held))
                triples.add(Triple(entity=weight, prop=normalise_property("unitText"), value=inside))
        return TripleSet(triples=frozenset(triples), classes=classes, provenance={})

    def _score(self, classes, swap):
        from oold_llm_bench.grading.score import score_task

        task = generate(classes, count=1, seed=21, n_items=4)[0]
        drawn = draw_supplied(random.Random(21), 4)  # noqa: S311
        return score_task(task, self._produced(drawn, swap=swap))

    def test_the_correct_pairing_scores_every_value(self, classes):
        result = self._score(classes, swap=False)
        value = result.dimensions.get(Dimension.VALUE)
        assert value is not None and value.false_negatives == 0, result.dimensions

    def test_a_swapped_pairing_scores_worse(self, classes):
        right = self._score(classes, swap=False).dimensions[Dimension.VALUE]
        wrong = self._score(classes, swap=True).dimensions[Dimension.VALUE]
        assert wrong.true_positives < right.true_positives


class TestAMaterialAndAPackageAreDifferentThings:
    """A product is a thing offered for sale and a material is not. "1 can
    (400 g) tomatoes" states two quantities and they mean different things:
    how many cans this recipe needs, and what one can holds. A graph that
    collapses them has lost a fact rather than tidied one away.
    """

    def _drawn(self, seed, packaged):
        return draw_supplied(random.Random(seed), 6, packaged=packaged)  # noqa: S311

    def test_a_material_is_not_a_product(self):
        for used in self._drawn(3, 0.0).items:
            assert used.cls == MATERIAL
            assert used.contains is None

    def test_a_package_is_a_product_and_says_what_it_holds(self):
        for used in self._drawn(3, 1.0).items:
            assert used.cls == ITEM
            assert used.contains is not None

    def test_the_two_quantities_are_separate_instances(self):
        drawn = self._drawn(4, 1.0)
        held = {one.key: one for one in expected_of(drawn)}
        for used in drawn.items:
            supply = next(
                one for one in held.values() if one.class_path == SUPPLY and one.fields["item"].key == used.key
            )
            needed = held[supply.fields["requiredQuantity"].key].fields
            holds = held[held[used.key].fields["weight"].key].fields
            assert needed == {"value": used.amount, "unitText": used.counted}
            assert holds == {"value": used.contains[0], "unitText": used.contains[1]}
            assert needed != holds

    def test_a_material_carries_no_weight_of_its_own(self):
        """Flour has no weight; the only weight in the sentence is how much
        of it this procedure needs."""
        drawn = self._drawn(5, 0.0)
        held = {one.key: one for one in expected_of(drawn)}
        for used in drawn.items:
            assert "weight" not in held[used.key].fields

    def test_the_document_states_both_quantities_once(self):
        drawn = self._drawn(6, 1.0)
        for used in drawn.items:
            line = next(one for one in drawn.document.splitlines() if used.name in one)
            assert f"({_spell(used.contains[0])} {used.contains[1]})" in line

    def test_a_page_writes_the_plural(self):
        drawn = self._drawn(7, 1.0)
        for used in drawn.items:
            line = next(one for one in drawn.document.splitlines() if used.name in one)
            assert (f"{used.unit}s" in line) is (used.amount != 1)

    def test_the_task_expects_the_unit_the_page_prints(self):
        """Expecting the singular while printing the plural scored a model
        that copied the page as wrong twice, once for missing the unit and
        once for inventing it."""
        drawn = self._drawn(7, 1.0)
        held = {one.key: one for one in expected_of(drawn)}
        for used in drawn.items:
            supply = next(
                one for one in held.values() if one.class_path == SUPPLY and one.fields["item"].key == used.key
            )
            quantity = held[supply.fields["requiredQuantity"].key].fields
            line = next(one for one in drawn.document.splitlines() if used.name in one)
            assert f"{_spell(used.amount)} {quantity['unitText']} " in line, (line, quantity)
