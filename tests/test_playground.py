"""The playground, without a provider and without an interface.

Everything here runs offline. What the playground shows a person is a
conversion from an answer to a picture, four read-outs computed from the
result, and an orchestration switch, and none of those needs a model. The one
test that does need a model is the end-to-end one in
``tests/test_playground_ui.py``, which is opt-in.

The agent package is optional, so the tests that build a real agent skip
without it rather than testing a stand-in against the shape the stand-in
assumes.
"""

from __future__ import annotations

import asyncio
import html
import json
import math
import os
import re
from pathlib import Path
from typing import ClassVar, Never

import pytest

from oold_llm_bench.corpus.linked_articles import LINKS_CACHE
from oold_llm_bench.corpus.schemaorg import value_object_classes
from oold_llm_bench.experiments.corpora import DOCUMENTS_CACHE
from oold_llm_bench.extract import extract_json
from oold_llm_bench.grading.triples import Quantity, Reference, TripleSet, make_triple, normalise_property
from oold_llm_bench.playground import (
    ALL_CLASSES,
    CLOSE_MATCH,
    CORPORA,
    DEFER,
    DIFFERENT,
    EXACT_MATCH,
    MERGE,
    NO_ACTION,
    ORCHESTRATIONS,
    SCHEMAS_ENV,
    Comparable,
    Decision,
    GraphState,
    MissingSchemas,
    Options,
    Outcome,
    ReplayClient,
    action_for,
    build_cell,
    build_graph,
    catalogue_sets,
    cost_rows,
    cost_total,
    coverage,
    decide,
    degradation_rows,
    linked_articles_tasks,
    load_schemaorg,
    paste_task,
    run_once,
    schema_rows,
    schemaorg_tasks,
    schemas_directory,
    score_rows,
    sequence_tasks,
    validation_rows,
    wiki_tasks,
    wikidata_schemaorg_tasks,
)
from oold_llm_bench.playground.app import STATE_STYLE, state_html
from oold_llm_bench.playground.ask import CLIENT_FAILED, UNREADABLE
from oold_llm_bench.playground.corpora import DEMO_CLASSES, NAME_SLOT, is_scoreable
from oold_llm_bench.playground.graph import (
    CLOSE_MATCH_COLOUR,
    LABEL_RENDERERS,
    NESTED_COLOUR,
    PARALLEL_ROUNDNESS,
    SELF_ANGLE,
    Diff,
)
from oold_llm_bench.playground.panels import PLAIN_NOTHING, plain_identity, plain_summary
from oold_llm_bench.playground.replay import _ids_in
from oold_llm_bench.runner import offered_catalogue
from oold_llm_bench.tasks.models import (
    CorpusRef,
    Difficulty,
    ExpectedInstance,
    Source,
    Split,
    TaskRecord,
)

oold_agent = pytest.importorskip("oold.agent.extraction")


class FakeLink:
    """One edge, in the shape the agent records it and nothing more."""

    def __init__(self, source: str, prop: str, target: str) -> None:
        self.source = source
        self.prop = prop
        self.target = target


def answer_schema(properties: int) -> dict:
    """An answer schema carrying a given number of entity properties."""
    shape = {name: {"type": "string"} for name in (f"p{index}" for index in range(properties))}
    return {"properties": {"entities": {"items": {"properties": shape}}}}


def drawn(outcome) -> dict:
    """The graph one outcome drew, refusing an outcome that drew none."""
    assert outcome.graph is not None, f"nothing was drawn: {outcome.error}"
    return outcome.graph.describe()


def triples(*items) -> TripleSet:
    return TripleSet(
        triples=frozenset(make_triple(entity, prop, value) for entity, prop, value in items),
        classes={},
        provenance={},
    )


def linked_answer() -> TripleSet:
    """Two entities and an edge, the shape a linked task expects."""
    return TripleSet(
        triples=frozenset({
            make_triple("e1", "abstract", "Mickdros Calnor"),
            make_triple("e1", "publisherImprint", Reference(key="e2")),
            make_triple("e2", "address", "Rhoder Mickvale"),
        }),
        classes={"e1": "CreativeWork", "e2": "Organization"},
        provenance={},
    )


def quantity_task(task_id: str = "t1") -> TaskRecord:
    return TaskRecord(
        id=task_id,
        document="The sample was 1.75 m long.",
        expected=[
            ExpectedInstance(key="q1", class_path="Length", fields={"value": Quantity(magnitude=1.75, unit="meter")})
        ],
        corpus=CorpusRef(source=Source.SYNTHETIC, document_id=task_id, content_hash="0" * 64),
        split=Split.DEV,
        difficulty=Difficulty.EASY,
        catalogue=["Length", "Mass", "Duration"],
        unit_catalogue={"Length": ["meter"], "Mass": ["gram"], "Duration": ["second"]},
    )


def linked_task(task_id: str = "t-link") -> TaskRecord:
    """Two entities and one edge, written by hand so no corpus is needed."""
    return TaskRecord(
        id=task_id,
        document="Filed under creative work, published by the imprint recorded as Rhoder Mickvale.",
        expected=[
            ExpectedInstance(
                key="e1",
                class_path="CreativeWork",
                fields={"abstract": "Mickdros Calnor", "publisherImprint": Reference(key="e2")},
            ),
            ExpectedInstance(key="e2", class_path="Organization", fields={"address": "Rhoder Mickvale"}),
        ],
        corpus=CorpusRef(source=Source.SYNTHETIC, document_id=task_id, content_hash="1" * 64),
        split=Split.DEV,
        catalogue=["CreativeWork", "Organization", "Person"],
        property_ranges={"publisherImprint": ["Organization"]},
    )


def named_answer(*rows: tuple[str, str | None, str], link: tuple[str, str, str] | None = None) -> TripleSet:
    """Entities with a name and, where the answer stated one, a class."""
    triples = {make_triple(key, "name", name) for key, _, name in rows}
    if link is not None:
        source, prop, target = link
        triples.add(make_triple(source, prop, Reference(key=target)))
    return TripleSet(
        triples=frozenset(triples),
        classes={key: class_path for key, class_path, _ in rows if class_path is not None},
        provenance={},
    )


class TestAValueObjectIsNeverAskedAboutItsIdentity:
    """Two amounts are two amounts, however alike they read.

    One pancake recipe put three `closeMatch` edges between the supplies of a
    single procedure and one between two masses holding a number and "g".
    Each cost a call and each put a question on screen that has no answer: a
    person cannot decide whether 150 ml is 200 g.
    """

    VALUES = frozenset({"HowToSupply", "QuantitativeValue", "Mass"})

    def _two_turns(self, left, right, **kwargs):
        """Two answers folded into one graph, with no judge configured.

        No judge on purpose: what a reader sees is the picture, and the
        cheaper tiers settle an identical pair without a call. A value object
        that is never compared cannot merge and cannot be deferred, so the
        node count and the `closeMatch` edges say it without a stub standing
        in for the model.
        """
        state = GraphState(**kwargs)
        state.update(build_graph(named_answer(left)))
        state.update(build_graph(named_answer(right)))
        return state

    def _held(self, state, class_path):
        return [node for node in state.nodes.values() if node.class_path == class_path]

    def _unclear(self, state):
        return [edge for edge in state.edges.values() if edge.kind == "closeMatch"]

    def test_two_identical_supplies_stay_two_nodes(self):
        state = self._two_turns(
            ("s1", "HowToSupply", "supply"),
            ("s2", "HowToSupply", "supply"),
            value_classes=self.VALUES,
        )
        assert len(self._held(state, "HowToSupply")) == 2

    def test_two_identical_amounts_stay_two_nodes(self):
        state = self._two_turns(
            ("q1", "QuantitativeValue", "150"),
            ("q2", "QuantitativeValue", "150"),
            value_classes=self.VALUES,
        )
        assert len(self._held(state, "QuantitativeValue")) == 2

    def test_no_question_is_put_on_screen_about_them(self):
        """A `closeMatch` asks a person to decide, and between two amounts
        there is nothing to decide."""
        state = self._two_turns(
            ("s1", "HowToSupply", "supply one"),
            ("s2", "HowToSupply", "supply two"),
            value_classes=self.VALUES,
        )
        assert self._unclear(state) == []

    def test_a_real_entity_still_merges(self):
        """The rule is the class and not where it was written: one product
        reported twice is still one product."""
        state = self._two_turns(
            ("p1", "Product", "flour"),
            ("p2", "Product", "flour"),
            value_classes=self.VALUES,
        )
        assert len(self._held(state, "Product")) == 1

    def test_a_graph_with_no_profile_folds_them_as_before(self):
        """The default is empty, so a caller that never says which classes
        are written inside is unaffected."""
        state = self._two_turns(
            ("s1", "HowToSupply", "supply"),
            ("s2", "HowToSupply", "supply"),
        )
        assert len(self._held(state, "HowToSupply")) == 1


class TestWhatAThingWrittenInsideAnotherIsCalled:
    """A supply and an amount, neither of which any answer ever names.

    One pancake recipe drew `HowToSupply f9a88de3` beside `QuantitativeValue
    de8b10d1`. The reader was shown a graph id where the content should be,
    and the content was a tooltip away or on the far side of an edge.
    """

    def recipe(self, *, item: object = Reference(key="i1"), value: str | None = "150", unit: str | None = "ml"):
        """A procedure, the supply of one ingredient, and how much of it.

        The shape a recipe comes back in: the supply holds no value of its own
        and the amount holds nothing but two.
        """
        rows = {
            make_triple("p1", "name", "Pancakes"),
            make_triple("p1", "supply", Reference(key="s1")),
            make_triple("s1", "requiredQuantity", Reference(key="q1")),
        }
        classes = {"p1": "HowTo", "s1": "HowToSupply", "q1": "QuantitativeValue"}
        if item is not None:
            rows.add(make_triple("s1", "item", item))
        if isinstance(item, Reference):
            rows.add(make_triple(item.key, "name", "Flour"))
            classes[item.key] = "Product"
        if value is not None:
            rows.add(make_triple("q1", "value", value))
        if unit is not None:
            rows.add(make_triple("q1", "unitText", unit))
        return TripleSet(triples=frozenset(rows), classes=classes, provenance={})

    def folded(self, **kwargs) -> GraphState:
        state = GraphState()
        state.update(build_graph(self.recipe(**kwargs)))
        return state

    def label(self, state: GraphState, class_path: str) -> str:
        """The one node of this class, refusing to guess between two."""
        held = [node.label for node in state.nodes.values() if node.class_path == class_path]
        assert len(held) == 1, f"{class_path} is drawn {len(held)} times: {held}"
        return held[0]

    def test_a_supply_reads_as_the_thing_it_supplies(self):
        assert self.label(self.folded(), "HowToSupply") == "Supply: Flour"

    def test_an_amount_reads_as_its_number_and_its_unit(self):
        assert self.label(self.folded(), "QuantitativeValue") == "150 ml"

    def test_an_amount_with_no_unit_is_still_its_number(self):
        assert self.label(self.folded(value="200", unit=None), "QuantitativeValue") == "200"

    def test_an_amount_that_states_no_number_keeps_the_stand_in(self):
        """A unit on its own names nothing, so the id is the better label."""
        label = self.label(self.folded(value=None, unit="g"), "QuantitativeValue")
        assert label.startswith("QuantitativeValue ")

    def test_an_item_written_as_a_string_is_read_the_same_way(self):
        """An answer may write the item as a value rather than as a link, and
        a supply of "flour" is as readable either way."""
        assert self.label(self.folded(item="flour"), "HowToSupply") == "Supply: flour"

    def test_a_supply_with_no_item_at_all_keeps_the_stand_in(self):
        """Nothing to read and two supplies to tell apart, which is what the
        id is for."""
        assert self.label(self.folded(item=None), "HowToSupply").startswith("HowToSupply ")

    def test_an_item_nothing_reported_is_named_by_the_id_that_links_to_it(self):
        state = GraphState()
        state.update(
            build_graph(
                self.recipe(item=None),
                links=[FakeLink("s1", "item", "ghost")],
                dangling=[FakeLink("s1", "item", "ghost")],
            )
        )
        assert self.label(state, "HowToSupply") == "Supply: ghost"

    def test_an_item_reported_a_turn_later_relabels_the_supply(self):
        """The healing a placeholder already does, followed by the label that
        reads off it."""
        state = GraphState()
        state.update(
            build_graph(
                self.recipe(item=None),
                links=[FakeLink("s1", "item", "ghost")],
                dangling=[FakeLink("s1", "item", "ghost")],
            )
        )
        diff = state.update(build_graph(named_answer(("ghost", "Product", "Eggs"))))
        assert self.label(state, "HowToSupply") == "Supply: Eggs"
        # One action and not an addition corrected: the supply was drawn a
        # turn ago and what the second turn changed is the word on it.
        supply = next(node.id for node in state.nodes.values() if node.class_path == "HowToSupply")
        assert diff.updated_nodes.count(supply) == 1
        assert [(a["action"], a["label"]) for a in diff.actions if a.get("id") == supply] == [
            ("updateNode", "Supply: Eggs")
        ]

    def test_a_class_with_no_renderer_keeps_the_stand_in(self):
        """Every other class is as it was: the registry is the whole of the
        change and the fallback was not touched."""
        answer = TripleSet(
            triples=frozenset({make_triple("e1", "sku", "4711")}), classes={"e1": "Product"}, provenance={}
        )
        state = GraphState()
        state.update(build_graph(answer))
        assert self.label(state, "Product").startswith("Product ")

    def test_a_supply_the_answer_named_keeps_the_name_it_was_given(self):
        """A rendered label stands in for a name. A name the document states
        is the thing itself, and it wins as it does everywhere else."""
        answer = self.recipe()
        named = TripleSet(
            triples=answer.triples | {make_triple("s1", "name", "the dry half")},
            classes=answer.classes,
            provenance={},
        )
        state = GraphState()
        state.update(build_graph(named))
        assert self.label(state, "HowToSupply") == "the dry half"

    def test_a_rendered_label_is_never_offered_as_a_designator(self):
        """Two supplies of flour read alike and are two supplies, so the
        resolver must not be handed either label to agree on."""
        state = self.folded()
        supply = next(node for node in state.nodes.values() if node.class_path == "HowToSupply")
        assert supply.label == "Supply: Flour"
        assert supply.named is False

    def test_the_picture_and_the_state_read_out_say_the_same_thing(self):
        state = GraphState()
        diff = state.update(build_graph(self.recipe()))
        drawn = {a["id"]: a["label"] for a in diff.actions if a["action"] in ("addNode", "updateNode")}
        assert drawn == state.describe()["labels"]
        assert sorted(drawn.values()) == ["150 ml", "Flour", "Pancakes", "Supply: Flour"]

    def test_the_next_class_is_an_entry_and_not_another_branch(self, monkeypatch):
        """What the registry is for. `Mass`, `MonetaryAmount`, `HowToTool` and
        `PropertyValue` are the same shape and are not registered here."""
        monkeypatch.setitem(LABEL_RENDERERS, "Mass", lambda node, reached: f"{node.data.get('value')} kg")
        answer = TripleSet(triples=frozenset({make_triple("m1", "value", "2")}), classes={"m1": "Mass"}, provenance={})
        state = GraphState()
        state.update(build_graph(answer))
        assert self.label(state, "Mass") == "2 kg"


class TestAnEdgeIsDrawnUnderSchemaOrgsOwnName:
    """The graph keys a property the way the grader does and draws it the way
    schema.org spells it.

    `requiredQuantity` reaches the graph as `required_quantity`, which is the
    right key for comparing two answers and a name the vocabulary does not
    have. Drawn on the edge it is a property a reader cannot look up.
    """

    VOCABULARY: ClassVar[dict[str, str]] = {
        "required_quantity": "requiredQuantity",
        "works_for": "worksFor",
        "unit_text": "unitText",
    }
    """What `declared_properties` reads off a collection, for these terms.

    Written out rather than loaded, so what is tested is the drawing and not
    whether a generated schema module is on disk.
    """

    def answer(self) -> TripleSet:
        return TripleSet(
            triples=frozenset({
                make_triple("s1", "requiredQuantity", Reference(key="q1")),
                make_triple("s1", "estimatedCost", Reference(key="c1")),
                make_triple("q1", "value", "150"),
            }),
            classes={"s1": "HowToSupply", "q1": "QuantitativeValue", "c1": "MonetaryAmount"},
            provenance={},
        )

    def folded(self, **kwargs) -> tuple[GraphState, Diff]:
        state = GraphState(**kwargs)
        return state, state.update(build_graph(self.answer()))

    def drawn(self, diff: Diff) -> list[str]:
        return sorted(a["label"] for a in diff.actions if a["action"] == "addEdge")

    def test_the_edge_is_drawn_under_the_name_the_collection_declares(self):
        _, diff = self.folded(vocabulary=self.VOCABULARY)
        assert "requiredQuantity" in self.drawn(diff)

    def test_a_property_the_collection_does_not_declare_keeps_the_key(self):
        """An answer may write a property no class has, and a camel-case name
        composed for it would be the view guessing where the model did not."""
        _, diff = self.folded(vocabulary=self.VOCABULARY)
        assert "estimated_cost" in self.drawn(diff)

    def test_a_graph_with_no_vocabulary_draws_what_it_always_drew(self):
        _, diff = self.folded()
        assert self.drawn(diff) == ["estimated_cost", "required_quantity"]

    def test_the_stored_edge_keeps_the_key_the_grader_folds_to(self):
        """The picture is the whole of the change. Everything the score is
        counted over is keyed the way it was."""
        state, _ = self.folded(vocabulary=self.VOCABULARY)
        assert sorted(edge.label for edge in state.edges.values()) == ["estimated_cost", "required_quantity"]

    def test_the_state_read_out_is_the_stored_graph_and_not_the_picture(self):
        """The one read-out that deliberately differs from the edge on screen.
        It is the graph as data, and a test asserting on a link asserts on the
        key the triples carry."""
        state, _ = self.folded(vocabulary=self.VOCABULARY)
        assert sorted(link.split("|")[-1] for link in state.describe()["links"]) == [
            "estimated_cost",
            "required_quantity",
        ]

    def test_the_documents_read_out_keeps_the_key_as_well(self):
        state, _ = self.folded(vocabulary=self.VOCABULARY)
        supply = next(d for d in state.documents() if d.get("type") == "HowToSupply")
        assert "required_quantity" in supply
        assert "requiredQuantity" not in supply

    def predicates(self, state: GraphState) -> list[str]:
        from oold_llm_bench.playground.ask import project

        return sorted(str(predicate) for _, predicate, _ in project(state, self.VOCABULARY))

    def test_the_projection_a_question_is_put_to_is_untouched(self):
        """The vocabulary reaches the projection by its own route, and a graph
        that draws the declared name projects exactly as one that does not.

        The subjects differ, because a node id is handed out per graph. What
        a query binds on is the predicate, and that is the same list."""
        with_names, _ = self.folded(vocabulary=self.VOCABULARY)
        without, _ = self.folded()
        assert self.predicates(with_names) == self.predicates(without)
        assert "https://schema.org/requiredQuantity" in self.predicates(with_names)
        assert "https://schema.org/required_quantity" not in self.predicates(with_names)


class TestGraph:
    def test_an_entity_becomes_a_node_the_document_named(self):
        graph = build_graph(named_answer(("e1", "Person", "Alice")))
        assert graph.nodes["e1"].label == "Alice"
        assert graph.nodes["e1"].class_path == "Person"
        assert graph.nodes["e1"].kind == "entity"

    def test_an_entity_the_answer_did_not_name_falls_back_to_its_key(self):
        """The key and not the class: two unnamed entities of one class
        would otherwise share a label and read as one node, which is the
        same confusion :func:`test_two_entities_of_one_class_are_two_nodes_reading_differently`
        already fixed once for two *named* entities of one class."""
        graph = build_graph(linked_answer())
        assert sorted(graph.nodes) == ["e1", "e2"]
        assert graph.nodes["e1"].label == "e1"
        assert graph.nodes["e1"].class_path == "CreativeWork"
        assert graph.nodes["e1"].kind == "entity"

    def test_two_unnamed_entities_of_one_class_are_still_two_nodes_reading_differently(self):
        answer = TripleSet(
            triples=frozenset({
                make_triple("e1", "address", "Rhoder Mickvale"),
                make_triple("e2", "address", "Calder Wynn"),
            }),
            classes={"e1": "Organization", "e2": "Organization"},
            provenance={},
        )
        graph = build_graph(answer)
        assert sorted(node.label for node in graph.of_kind("entity")) == ["e1", "e2"]

    def test_a_split_name_is_composed_for_the_label(self):
        """Found live: a Person recorded as `givenName`/`familyName` and no
        bare `name` fell back to the key, the same as an entity the answer
        never named at all, even though this one the answer did name."""
        answer = TripleSet(
            triples=frozenset({
                make_triple("e1", "givenName", "Indira"),
                make_triple("e1", "familyName", "Gandhi"),
            }),
            classes={"e1": "Person"},
            provenance={},
        )
        graph = build_graph(answer)
        assert graph.nodes["e1"].label == "Indira Gandhi"

    def test_a_bare_name_still_wins_over_a_split_one(self):
        answer = TripleSet(
            triples=frozenset({
                make_triple("e1", "name", "Indira Gandhi"),
                make_triple("e1", "givenName", "Indira"),
                make_triple("e1", "familyName", "Gandhi"),
            }),
            classes={"e1": "Person"},
            provenance={},
        )
        graph = build_graph(answer)
        assert graph.nodes["e1"].label == "Indira Gandhi"

    def test_two_entities_of_one_class_are_two_nodes_reading_differently(self):
        """The label was the class, so an edge between two people read
        ``Person -> Person`` and looked like a self-loop that was not one."""
        graph = build_graph(
            named_answer(("e1", "Person", "Alice"), ("e2", "Person", "Bob"), link=("e1", "knows", "e2"))
        )
        assert sorted(node.label for node in graph.of_kind("entity")) == ["Alice", "Bob"]
        edge = graph.edges_of_kind("link")[0]
        assert (graph.nodes[edge.source].label, graph.nodes[edge.target].label) == ("Alice", "Bob")

    def test_a_class_node_does_not_read_as_a_loop_on_its_own_instance(self):
        graph = build_graph(named_answer(("e1", "Person", "Alice")), show_classes=True)
        edge = graph.edges_of_kind("type")[0]
        assert graph.nodes[edge.source].label == "Alice"
        assert graph.nodes[edge.target].label == "Person"

    def test_a_reference_becomes_an_edge_and_not_a_value(self):
        graph = build_graph(linked_answer())
        edges = graph.edges_of_kind("link")
        assert [(e.source, e.target) for e in edges] == [("e1", "e2")]
        assert edges[0].label == "publisher_imprint"

    def test_values_live_in_the_tooltip_and_not_in_the_picture(self):
        graph = build_graph(linked_answer())
        assert graph.nodes["e1"].data["abstract"] == "Mickdros Calnor"
        assert "publisher_imprint" not in graph.nodes["e1"].data
        assert graph.describe()["nodes"] == 2

    def test_a_quantity_reads_as_a_magnitude_and_a_unit(self):
        graph = build_graph(triples(("q1", "value", Quantity(magnitude=1.75, unit="meter"))))
        assert graph.nodes["q1"].data["value"] == "1.75 meter"

    def test_a_class_node_is_off_by_default_and_available(self):
        assert build_graph(linked_answer()).of_kind("class") == []
        with_classes = build_graph(linked_answer(), show_classes=True)
        assert sorted(node.label for node in with_classes.of_kind("class")) == ["CreativeWork", "Organization"]
        assert [e.kind for e in with_classes.edges_of_kind("type")] == ["type", "type"]

    def test_a_literal_node_is_off_by_default_and_available(self):
        assert build_graph(linked_answer()).of_kind("literal") == []
        with_literals = build_graph(linked_answer(), show_literals=True)
        assert len(with_literals.of_kind("literal")) == 2


class TestDanglingEdges:
    """A link reaching nothing is the failure this view exists to show."""

    def test_a_link_whose_target_was_never_emitted_is_dangling(self):
        answer = triples(("e1", "abstract", "Mickdros Calnor"))
        graph = build_graph(
            answer,
            links=[FakeLink("e1", "publisherImprint", "e2")],
            dangling=[FakeLink("e1", "publisherImprint", "e2")],
        )
        assert len(graph.dangling) == 1
        assert graph.edges_of_kind("link") == []

    def test_the_missing_target_still_gets_a_node(self):
        graph = build_graph(
            triples(("e1", "abstract", "x")),
            links=[FakeLink("e1", "publisherImprint", "e2")],
            dangling=[FakeLink("e1", "publisherImprint", "e2")],
        )
        assert [node.id for node in graph.of_kind("missing")] == ["e2"]

    def test_a_dangling_edge_is_drawn_differently_from_a_resolved_one(self):
        broken = build_graph(
            triples(("e1", "abstract", "x")),
            links=[FakeLink("e1", "publisherImprint", "e2")],
            dangling=[FakeLink("e1", "publisherImprint", "e2")],
        )
        resolved = build_graph(linked_answer())
        assert broken.dangling[0].action()["dashed"] is True
        assert resolved.edges_of_kind("link")[0].action()["dashed"] is False
        assert broken.of_kind("missing")[0].overlay() is not None
        assert resolved.nodes["e2"].overlay() is None

    def test_a_later_turn_heals_the_placeholder_under_the_same_node(self):
        """Found live: giving every fresh node a UUID on sight also gave a
        `missing` placeholder one, so a later turn naming the same local key
        could no longer find it under that key in `self.nodes`. The
        placeholder was left stranded and the real entity drawn as a third,
        unrelated node instead of healing the one already there."""
        state = GraphState()
        state.update(
            build_graph(
                triples(("e1", "abstract", "x")),
                links=[FakeLink("e1", "publisherImprint", "e2")],
                dangling=[FakeLink("e1", "publisherImprint", "e2")],
            )
        )
        assert [n.id for n in state.nodes.values() if n.kind == "missing"] == ["e2"]

        diff = state.update(build_graph(named_answer(("e2", "Organization", "Example Corp"))))
        assert diff.resolved_placeholders == ["e2"]
        # "e1" draws its own fresh id here, same as any other real entity;
        # what this test is about is that "e2" healed in place rather than
        # leaving the placeholder stranded and drawing a third, unrelated node.
        assert len(state.nodes) == 2
        assert state.nodes["e2"].kind == "entity"
        assert state.nodes["e2"].label == "Example Corp"

    def test_a_link_the_agent_reports_does_not_double_the_edge(self):
        """The agent names the property as written, the extractor as normalised."""
        graph = build_graph(linked_answer(), links=[FakeLink("e1", "publisherImprint", "e2")])
        assert len(graph.edges) == 1

    def test_a_link_whose_source_was_never_emitted_is_dangling_too(self):
        """The far end is not the only one an answer can leave out.

        An edge starting at an entity nothing reported is the same failure as
        one ending at it, and used to be drawn as an ordinary link from a node
        that was not there.
        """
        graph = build_graph(
            named_answer(("e2", "Organization", "ExampleCorp")),
            links=[FakeLink("e1", "worksFor", "e2")],
        )
        assert [node.id for node in graph.of_kind("missing")] == ["e1"]
        assert [edge.id for edge in graph.dangling] == ["e1|e2|works_for"]
        assert graph.edges_of_kind("link") == []
        assert graph.describe()["missing"] == 1

    def test_an_edge_with_one_end_unreported_can_still_be_folded_in(self):
        """The crash this reproduces: the fold places an edge under the ids it
        resolved, and an end with no node of its own had none to be placed."""
        state = GraphState()
        diff = state.update(
            build_graph(
                named_answer(("e2", "Organization", "ExampleCorp")),
                links=[FakeLink("e1", "worksFor", "e2")],
            )
        )
        missing = next(n.id for n in state.nodes.values() if n.kind == "missing")
        siemens = next(n.id for n in state.nodes.values() if n.kind == "entity")
        assert sorted(diff.created_nodes) == sorted([missing, siemens])
        assert state.describe()["dangling"] == [f"{missing}|{siemens}|works_for"]
        assert [overlay["id"] for overlay in state.overlays()] == [missing]

    def test_an_entity_typed_and_left_empty_is_drawn_and_not_invented_as_missing(self):
        """The other half of the same crash, read through the extractor.

        A triple carries a value, so an entity that stated a class and no
        values leaves none, and ``multi_step`` arrives there by design. That
        entity was dropped from the picture, which left its class edge with no
        source and anything pointing at it looking like a link into nothing.
        """
        payload = {
            "entities": [
                {"id": "e1", "type": "Person", "name": None},
                {"id": "e2", "type": "Organization", "name": "ExampleCorp", "employee": "e1"},
            ]
        }
        graph = build_graph(extract_json(payload), links=[FakeLink("e2", "employee", "e1")], show_classes=True)
        state = GraphState()
        state.update(graph)
        described = state.describe()
        person = next(n.id for n in state.nodes.values() if n.class_path == "Person")
        siemens = next(n.id for n in state.nodes.values() if n.label == "ExampleCorp")
        # Nothing named the person, so the label stands in: the class plus
        # the graph's own node id, which is what tells one unnamed Person
        # from the next.
        assert described["labels"] == {person: f"Person {person}", siemens: "ExampleCorp"}
        assert described["links"] == [f"{siemens}|{person}|employee"]
        assert described["dangling"] == []
        assert described["n_missing"] == 0

    def test_a_class_edge_of_an_empty_entity_has_a_node_to_start_from(self):
        """With no link to it, nothing else would have drawn that node."""
        payload = {"entities": [{"id": "e1", "type": "Person", "name": None}]}
        state = GraphState()
        state.update(build_graph(extract_json(payload), show_classes=True))
        person = next(n.id for n in state.nodes.values() if n.kind == "entity")
        assert state.describe()["entities"] == [person]
        assert state.describe()["classes"] == ["Person"]


NESTED_PAYLOAD = {
    "entities": [
        {
            "type": "Person",
            "id": "e1",
            "name": "Andrea",
            "address": {
                "type": "PostalAddress",
                "streetAddress": "Hauptstrasse 1",
                "addressLocality": "Berlin",
            },
        }
    ]
}
"""One entity holding another where a value goes, the shape schema.org
declares for ``address`` and the benchmark could not read."""


class TestNestedEntities:
    """An object written where a value goes is an entity reached differently.

    It carries a class, holds literals and may point at further entities, so
    everything the graph does with a root entity it does with this one. The
    one thing that differs is a claim about identity, and that is what the
    picture has to show.
    """

    def test_the_nested_object_is_an_entity_the_field_points_at(self):
        produced = extract_json(NESTED_PAYLOAD)
        graph = build_graph(produced)
        person = next(n for n in graph.nodes.values() if n.class_path == "Person")
        address = next(n for n in graph.nodes.values() if n.class_path == "PostalAddress")
        assert [(e.source, e.label, e.target, e.kind) for e in graph.edges.values()] == [
            (person.id, "address", address.id, "link")
        ]
        assert graph.isolated == []

    def test_only_the_nested_one_is_marked(self):
        produced = extract_json(NESTED_PAYLOAD)
        graph = build_graph(produced)
        marked = {node.class_path for node in graph.nodes.values() if node.nested}
        assert marked == {"PostalAddress"}
        assert graph.describe()["nested"] == 1

    def test_it_keeps_its_literals_and_is_drawn_as_an_instance(self):
        """Same type as a root entity, so it is laid out and hovered the same."""
        graph = build_graph(extract_json(NESTED_PAYLOAD))
        address = next(n for n in graph.nodes.values() if n.nested)
        assert address.data["street_address"] == "Hauptstrasse 1"
        assert address.action()["type"] == "instance"
        assert address.overlay() == {"id": address.id, "color": NESTED_COLOUR, "shape": "square"}

    def test_a_root_entity_carries_no_overlay(self):
        graph = build_graph(extract_json(NESTED_PAYLOAD))
        person = next(n for n in graph.nodes.values() if not n.nested)
        assert person.overlay() is None

    def test_a_later_turn_reporting_it_in_its_own_right_settles_it(self):
        """The answer that nested it could not say whether anything else
        refers to it; the answer that gave it a place of its own did."""
        state = GraphState()
        state.update(build_graph(extract_json(NESTED_PAYLOAD)))
        state.update(
            build_graph(
                extract_json({
                    "entities": [
                        {
                            "type": "PostalAddress",
                            "id": "a1",
                            "streetAddress": "Hauptstrasse 1",
                            "addressLocality": "Berlin",
                        }
                    ]
                })
            )
        )
        assert state.describe()["nested"] == []


class TestIsolatedEntities:
    """An entity the plan named and nothing turned out to be about.

    The opposite failure from a dangling edge, and invisible without its own
    count: the node is drawn, it carries a class and often a mention, and it
    reads as a successful extraction until someone notices nothing reaches it.
    """

    def test_an_entity_no_edge_touches_is_counted(self):
        payload = {
            "entities": [
                {"id": "e1", "type": "Person", "name": "Andrea", "homeLocation": "e2"},
                {"id": "e2", "type": "Place", "name": "Berlin"},
                {"id": "e3", "type": "PostalAddress", "streetAddress": "Hauptstrasse 1"},
            ]
        }
        graph = build_graph(extract_json(payload))
        assert graph.isolated == ["e3"]
        assert graph.describe()["isolated"] == 1

    def test_a_self_loop_does_not_keep_an_entity_off_the_list(self):
        """It connects the entity to nothing, which is what isolation means."""
        payload = {"entities": [{"id": "e1", "type": "Person", "knows": "e1"}]}
        graph = build_graph(extract_json(payload), links=[FakeLink("e1", "knows", "e1")])
        assert graph.describe()["self_loops"] == 1
        assert graph.isolated == ["e1"]

    def test_a_dangling_edge_connects_the_entity_that_asserted_it(self):
        """The edge reaches nothing; the source still stated something."""
        payload = {"entities": [{"id": "e1", "type": "Person", "worksFor": "e2"}]}
        graph = build_graph(extract_json(payload), links=[FakeLink("e1", "worksFor", "e2")])
        assert graph.describe()["dangling"] == 1
        assert graph.isolated == []

    def test_the_state_names_them_and_the_summary_counts_them(self):
        payload = {
            "entities": [
                {"id": "e1", "type": "Person", "name": "Andrea", "homeLocation": "e2"},
                {"id": "e2", "type": "Place", "name": "Berlin"},
                {"id": "e3", "type": "PostalAddress", "streetAddress": "Hauptstrasse 1"},
            ]
        }
        graph = build_graph(extract_json(payload))
        state = GraphState()
        state.update(graph)
        alone = next(node.id for node in state.nodes.values() if node.class_path == "PostalAddress")
        assert state.describe()["isolated"] == [alone]
        assert "1 isolated" in Outcome(cell=None, graph=graph).summary()


class TestSelfLoops:
    """An entity pointing at itself asserts nothing and is not a link.

    A segmented run offers the plan's ids as an enum, and gpt-5-nano answered
    ``worksFor`` with the organisation's own id on five of the seven links it
    asserted about one document.
    """

    def test_an_edge_from_an_entity_to_itself_is_not_counted_as_a_link(self):
        graph = build_graph(
            named_answer(("e2", "Organization", "ExampleCorp")), links=[FakeLink("e2", "worksFor", "e2")]
        )
        assert graph.edges_of_kind("link") == []
        assert [e.label for e in graph.edges_of_kind("self")] == ["works_for"]
        assert graph.describe()["self_loops"] == 1

    def test_a_self_loop_does_not_invent_a_missing_node(self):
        graph = build_graph(
            named_answer(("e2", "Organization", "ExampleCorp")), links=[FakeLink("e2", "worksFor", "e2")]
        )
        assert graph.of_kind("missing") == []

    def test_a_self_loop_is_drawn_apart_from_a_resolved_link(self):
        graph = build_graph(
            named_answer(("e2", "Organization", "ExampleCorp")), links=[FakeLink("e2", "worksFor", "e2")]
        )
        assert graph.edges_of_kind("self")[0].action()["dashed"] is True


class TestParallelEdges:
    """Two edges between one pair of nodes have to be two lines on screen.

    ``multi_step`` states the relation both ways round, so "Andrea works at
    ExampleCorp" comes back as ``worksFor`` one way and ``employee`` the other.
    Drawn on the renderer's default path those are one line carrying two
    labels on top of each other.

    The curve is read off :meth:`GraphState.edge_overlays`, because that is
    what the interface sends: the flat action format the edges arrive in
    carries a label and a dash and nothing that bends a line.
    """

    def folded(self, *links: FakeLink) -> GraphState:
        state = GraphState()
        state.update(
            build_graph(
                named_answer(("e1", "Person", "Andrea"), ("e2", "Organization", "ExampleCorp")),
                links=list(links),
            )
        )
        return state

    def curves(self, state: GraphState) -> dict[str, dict]:
        return {overlay["id"]: overlay["smooth"] for overlay in state.edge_overlays() if "smooth" in overlay}

    def test_an_edge_alone_between_its_nodes_keeps_the_straight_path(self):
        """Nothing is bent that nothing would cover, so one answer in one
        direction draws exactly what it drew before."""
        state = self.folded(FakeLink("e1", "worksFor", "e2"))
        assert state.edge_overlays() == []

    def test_an_edge_and_its_inverse_are_bent_to_either_side(self):
        """Both are turned the same way and they end up apart.

        The renderer turns a curve relative to the direction of the edge, so
        one handedness applied to two opposite directions is two opposite
        sides of the same straight line.
        """
        state = self.folded(FakeLink("e1", "worksFor", "e2"), FakeLink("e2", "employee", "e1"))
        andrea = next(n.id for n in state.nodes.values() if n.label == "Andrea")
        siemens = next(n.id for n in state.nodes.values() if n.label == "ExampleCorp")
        curves = self.curves(state)
        assert sorted(curves) == sorted([f"{andrea}|{siemens}|works_for", f"{siemens}|{andrea}|employee"])
        assert {curve["type"] for curve in curves.values()} == {"curvedCW"}
        assert {curve["roundness"] for curve in curves.values()} == {PARALLEL_ROUNDNESS}

    def test_two_edges_the_same_way_round_are_turned_against_each_other(self):
        """Here the directions agree, so the handedness has to differ instead."""
        state = self.folded(FakeLink("e1", "worksFor", "e2"), FakeLink("e1", "memberOf", "e2"))
        andrea = next(n.id for n in state.nodes.values() if n.label == "Andrea")
        siemens = next(n.id for n in state.nodes.values() if n.label == "ExampleCorp")
        curves = self.curves(state)
        assert sorted(curves) == sorted([f"{andrea}|{siemens}|member_of", f"{andrea}|{siemens}|works_for"])
        assert {curve["type"] for curve in curves.values()} == {"curvedCW", "curvedCCW"}

    def test_a_third_edge_between_one_pair_is_bent_further_out(self):
        curves = self.curves(
            self.folded(
                FakeLink("e1", "worksFor", "e2"),
                FakeLink("e1", "memberOf", "e2"),
                FakeLink("e2", "employee", "e1"),
            )
        )
        assert sorted(curve["roundness"] for curve in curves.values()) == [
            PARALLEL_ROUNDNESS,
            PARALLEL_ROUNDNESS,
            PARALLEL_ROUNDNESS * 2,
        ]

    def test_two_loops_on_one_node_are_turned_apart_rather_than_bent(self):
        """A loop is not a curve between two points, so roundness does nothing
        to it and the renderer's own angle is what separates two."""
        state = self.folded(FakeLink("e2", "worksFor", "e2"), FakeLink("e2", "employee", "e2"))
        siemens = next(n.id for n in state.nodes.values() if n.label == "ExampleCorp")
        angles = {overlay["id"]: overlay["selfReference"]["angle"] for overlay in state.edge_overlays()}
        assert sorted(angles) == sorted([f"{siemens}|{siemens}|employee", f"{siemens}|{siemens}|works_for"])
        assert len(set(angles.values())) == 2
        assert set(angles.values()) == {math.pi / 4, math.pi / 4 + SELF_ANGLE}

    def test_every_curve_names_the_edge_it_bends(self):
        """The overlay goes out as an edge update, matched by id and not by
        position, so it has to name an edge that was drawn."""
        state = self.folded(FakeLink("e1", "worksFor", "e2"), FakeLink("e2", "employee", "e1"))
        drawn = {edge.id: edge for edge in state.edges.values()}
        for overlay in state.edge_overlays():
            edge = drawn[overlay["id"]]
            assert (overlay["from"], overlay["to"]) == (edge.source, edge.target)


class TestGraphState:
    def test_the_first_answer_is_all_additions(self):
        state = GraphState()
        diff = state.update(build_graph(linked_answer()))
        assert sorted(diff.created_nodes) == sorted(state.nodes)
        assert len(diff.created_nodes) == 2
        assert len(diff.created_edges) == 1
        assert [a["action"] for a in diff.actions].count("addNode") == 2

    def test_an_unchanged_node_is_stored_rather_than_re_added(self):
        state = GraphState()
        state.update(build_graph(linked_answer()))
        ids = sorted(state.nodes)
        diff = state.update(build_graph(linked_answer()))
        assert diff.created_nodes == []
        assert diff.updated_nodes == []
        assert sorted(diff.stored_nodes) == ids

    def test_a_second_answer_adds_to_the_first(self):
        state = GraphState()
        state.update(build_graph(triples(("e1", "abstract", "x"))))
        first_id = next(iter(state.nodes))
        diff = state.update(build_graph(triples(("e3", "name", "y"))))
        assert len(diff.created_nodes) == 1
        assert state.describe()["entities"] == sorted([first_id, diff.created_nodes[0]])

    def test_the_state_read_out_names_the_entities_and_the_edges(self):
        state = GraphState()
        state.update(build_graph(linked_answer()))
        described = state.describe()
        creative_work = next(n.id for n in state.nodes.values() if n.class_path == "CreativeWork")
        organization = next(n.id for n in state.nodes.values() if n.class_path == "Organization")
        assert described["entities"] == sorted([creative_work, organization])
        assert described["links"] == [f"{creative_work}|{organization}|publisher_imprint"]
        assert described["dangling"] == []

    def test_a_missing_node_carries_an_overlay_the_flat_format_cannot(self):
        state = GraphState()
        state.update(
            build_graph(
                triples(("e1", "abstract", "x")),
                links=[FakeLink("e1", "p", "ghost")],
                dangling=[FakeLink("e1", "p", "ghost")],
            )
        )
        missing = next(n.id for n in state.nodes.values() if n.kind == "missing")
        assert [o["id"] for o in state.overlays()] == [missing]


class TestTheStateReadOut:
    """The graph published as data, which is also what a reader sees.

    It is the one read-out that is not a table, and it was written as a single
    line of JSON. An empty graph is already 450 characters of it, and a
    ``code`` element does not break a line nobody put a space in, so it ran
    off the side of the panel before anything had been extracted at all.
    """

    def folded(self) -> GraphState:
        state = GraphState()
        state.update(build_graph(linked_answer()))
        return state

    def read(self, state: GraphState) -> str:
        """The text the browser shows, which is what the test there reads."""
        found = re.search(r"<code[^>]*>(.*)</code>", state_html(state), flags=re.S)
        assert found is not None
        return html.unescape(found.group(1))

    def test_the_payload_still_reads_back_as_the_state(self):
        """What the end-to-end test does with it, and the reason the JSON
        stays inside the element rather than moving to a widget."""
        state = self.folded()
        payload = json.loads(self.read(state))
        creative_work = next(n.id for n in state.nodes.values() if n.class_path == "CreativeWork")
        organization = next(n.id for n in state.nodes.values() if n.class_path == "Organization")
        assert payload["entities"] == sorted([creative_work, organization])
        assert payload["links"] == [f"{creative_work}|{organization}|publisher_imprint"]

    def test_the_payload_is_indented_rather_than_one_line(self):
        body = self.read(GraphState())
        assert body.count("\n") > 10
        assert "\n  " in body

    def test_the_read_out_is_bounded_and_scrolls_instead_of_growing(self):
        assert f'<code style="{STATE_STYLE}">' in state_html(GraphState())
        assert "max-height" in STATE_STYLE
        assert "overflow:auto" in STATE_STYLE

    def test_the_hooks_the_end_to_end_test_waits_on_are_still_there(self):
        markup = state_html(self.folded())
        assert 'data-testid="graph-state"' in markup
        assert 'data-nodes="2"' in markup
        assert 'data-edges="1"' in markup
        assert 'data-turns="1"' in markup


class StubJudge:
    """A judge that answers from a table, so a test spends no call."""

    def __init__(self, answers: dict[tuple[str, str], str], name: str = "stub") -> None:
        self.answers = answers
        self.name = name
        self.asked: list[tuple[str, str]] = []

    def decide(self, left, right) -> tuple[str, str]:
        pair = (left.values.get("name", left.key), right.values.get("name", right.key))
        self.asked.append(pair)
        return self.answers.get(pair, DIFFERENT), "stubbed"


class TestIdentityDecision:
    """Whether two entities are one, and which route decided it."""

    def entity(self, key: str, class_path: str | None, **values: str) -> Comparable:
        return Comparable(key=key, class_path=class_path, values=values)

    def test_exact_agreement_merges_without_spending_a_call(self):
        """Same properties, same values. A restatement, not a judgement."""
        judge = StubJudge({}, name="unused")
        decision = decide(
            self.entity("a", "Organization", name="Example Corp"),
            self.entity("b", "Organization", name="Example Corp"),
            judge,
        )
        assert (decision.outcome, decision.route, decision.judge) == (EXACT_MATCH, "agreement", None)
        assert judge.asked == []

    def test_one_side_carrying_more_merges_free_on_a_name_resolver_trusts(self):
        """`Resolver`'s name-similarity tier settles this without a call.

        A superset used to be asked about unconditionally: a merge cannot be
        undone from the interface, so the playground's own agreement rule
        required every property to agree, not only the shared ones. Unified
        onto `Resolver`, an identical, informative name is enough on its own,
        the same trust it extends to two Wikidata items carrying different
        statement counts; a disagreeing property no longer holds that back
        (see `test_a_disagreement_goes_to_the_judge_and_names_the_conflict`
        for where it still does: a name similar but not identical does not
        reach this tier). A reader who wants the old caution back for an
        `exactMatch` has `action_for`'s `auto_merge_exact_match` for it.
        """
        judge = StubJudge({}, name="unused")
        decision = decide(
            self.entity("a", "Organization", name="Example Corp"),
            self.entity("b", "Organization", name="Example Corp", address="Berlin"),
            judge,
        )
        assert (decision.outcome, decision.route) == (EXACT_MATCH, "agreement")
        assert judge.asked == []

    def test_one_agreeing_property_no_longer_merges_two_people(self):
        """The case the old rule got wrong, kept as the reason for the new one.

        Agreement used to mean every *shared* value, so two people who had
        only a job title in common were merged with no call and no prompt.
        """
        judge = StubJudge({}, name="asked")
        decision = decide(
            self.entity("a", "Person", name="Alice Smith", jobTitle="Engineer"),
            self.entity("b", "Person", jobTitle="Engineer", email="bob@example.com"),
            judge,
        )
        assert decision.outcome != EXACT_MATCH or decision.route == "judge"
        assert judge.asked

    def test_agreement_is_case_insensitive_but_still_deterministic(self):
        decision = decide(
            self.entity("a", "Organization", name="example corp"),
            self.entity("b", "Organization", name="Example Corp"),
            StubJudge({}),
        )
        assert decision.outcome == EXACT_MATCH

    def test_an_entity_that_states_no_class_contradicts_none(self):
        """A nested object written into a link slot arrives with no class.

        Reading that absence as a class of its own drew "Example Corp" twice:
        once as the organisation and once as the object in ``worksFor``.
        """
        judge = StubJudge({})
        decision = decide(
            self.entity("a", None, name="Example Corp"),
            self.entity("b", "Organization", name="Example Corp"),
            judge,
        )
        assert (decision.outcome, decision.route) == (EXACT_MATCH, "agreement")
        assert judge.asked == []

    def test_a_class_mismatch_is_decided_here_and_never_asked_about(self):
        judge = StubJudge({})
        decision = decide(
            self.entity("a", "Person", name="Example Corp"),
            self.entity("b", "Organization", name="Example Corp"),
            judge,
        )
        assert (decision.outcome, decision.route) == (DIFFERENT, "agreement")
        assert judge.asked == []

    def test_a_disagreement_goes_to_the_judge_and_names_the_conflict(self):
        judge = StubJudge({("Example Corp", "Example Corporation"): CLOSE_MATCH})
        decision = decide(
            self.entity("a", "Organization", name="Example Corp"),
            self.entity("b", "Organization", name="Example Corporation"),
            judge,
        )
        assert (decision.outcome, decision.route, decision.judge) == (CLOSE_MATCH, "judge", "stub")
        assert decision.conflicts == ("name",)

    def test_only_an_exact_match_merges(self):
        for outcome in (CLOSE_MATCH, DIFFERENT):
            judge = StubJudge({("a", "b"): outcome})
            decision = decide(self.entity("a", "Person"), self.entity("b", "Person"), judge)
            assert decision.merges is False
        judge = StubJudge({("a", "b"): EXACT_MATCH})
        assert decide(self.entity("a", "Person"), self.entity("b", "Person"), judge).merges is True

    def test_coverage_counts_only_the_pairs_that_were_decided(self):
        judge = StubJudge({("a", "b"): CLOSE_MATCH})
        deferred = decide(self.entity("a", "Person"), self.entity("b", "Person"), judge)
        settled = decide(self.entity("c", "Person"), self.entity("d", "Organization"), judge)
        assert coverage([deferred]) == 0.0
        assert coverage([settled]) == 1.0
        assert coverage([deferred, settled]) == 0.5


class TestAction:
    """What a session does with a decision, apart from the decision itself."""

    def decision(self, outcome: str) -> Decision:
        return Decision(left="a", right="b", outcome=outcome, route="agreement", evidence="")

    def test_an_exact_match_merges_by_default(self):
        assert action_for(self.decision(EXACT_MATCH)) == MERGE

    def test_an_exact_match_is_only_deferred_with_the_toggle_off(self):
        assert action_for(self.decision(EXACT_MATCH), auto_merge_exact_match=False) == DEFER

    def test_a_close_match_defers_whichever_way_the_toggle_is_set(self):
        """The toggle only ever changes what happens to a confident answer."""
        assert action_for(self.decision(CLOSE_MATCH)) == DEFER
        assert action_for(self.decision(CLOSE_MATCH), auto_merge_exact_match=False) == DEFER

    def test_different_draws_nothing_whichever_way_the_toggle_is_set(self):
        assert action_for(self.decision(DIFFERENT)) == NO_ACTION
        assert action_for(self.decision(DIFFERENT), auto_merge_exact_match=False) == NO_ACTION


def turn(*rows: tuple[str, str, str], link: tuple[str, str, str] | None = None):
    return build_graph(named_answer(*rows, link=link))


ALICE = ("e1", "Person", "Alice")
BOB = ("e1", "Person", "Bob")
CORP = ("e2", "Organization", "Example Corp")


class TestTwoTurnsGrowOneGraph:
    """Turn two must add to turn one rather than overwrite it.

    Every orchestration hands out the same ids, so folding a second answer in
    by key alone wrote its ``e1`` over the first one's and the graph stopped
    growing at two nodes however many turns were sent.
    """

    def judged(self, answers: dict[tuple[str, str], str]) -> tuple[GraphState, StubJudge]:
        judge = StubJudge(answers)
        return GraphState(judge=judge), judge

    def test_a_second_person_is_added_and_the_shared_employer_is_not(self):
        state, _ = self.judged({("Bob", "Alice"): DIFFERENT})
        state.update(turn(ALICE, CORP, link=("e1", "worksFor", "e2")))
        state.update(turn(BOB, CORP, link=("e1", "worksFor", "e2")))
        described = state.describe()
        assert sorted(described["labels"].values()) == ["Alice", "Bob", "Example Corp"]
        assert sorted(described["types"].values()) == ["Organization", "Person", "Person"]
        assert len(described["links"]) == 2
        assert described["self_loops"] == []

    def test_both_employment_edges_reach_the_one_organisation(self):
        state, _ = self.judged({("Bob", "Alice"): DIFFERENT})
        state.update(turn(ALICE, CORP, link=("e1", "worksFor", "e2")))
        state.update(turn(BOB, CORP, link=("e1", "worksFor", "e2")))
        described = state.describe()
        targets = {link.split("|")[1] for link in described["links"]}
        assert len(targets) == 1
        assert described["labels"][targets.pop()] == "Example Corp"

    def test_the_identical_organisation_takes_the_fast_path_and_spends_nothing(self):
        state, judge = self.judged({("Bob", "Alice"): DIFFERENT})
        state.update(turn(ALICE, CORP, link=("e1", "worksFor", "e2")))
        state.update(turn(BOB, CORP, link=("e1", "worksFor", "e2")))
        merges = [d for d in state.ledger.decisions if d.merges]
        assert [(d.outcome, d.route, d.judge) for d in merges] == [(EXACT_MATCH, "agreement", None)]
        assert ("Example Corp", "Example Corp") not in judge.asked

    def test_a_judge_deciding_the_same_thing_merges_too_and_says_it_paid(self):
        state, _ = self.judged({("Bob", "Alice"): DIFFERENT, ("Example Corporation", "Example Corp"): EXACT_MATCH})
        state.update(turn(ALICE, CORP))
        state.update(turn(BOB, ("e2", "Organization", "Example Corporation")))
        merged = [d for d in state.ledger.decisions if d.merges]
        assert [(d.route, d.judge) for d in merged] == [("judge", "stub")]
        assert len([n for n in state.nodes.values() if n.kind == "entity"]) == 3

    def test_an_unclear_pair_stays_two_nodes_with_a_relation_between_them(self):
        state, _ = self.judged({("Bob", "Alice"): CLOSE_MATCH})
        state.update(turn(ALICE))
        state.update(turn(BOB))
        described = state.describe()
        assert len(described["entities"]) == 2
        assert len(described["close_matches"]) == 1
        assert described["close_matches"][0].endswith(f"|{CLOSE_MATCH}")
        assert described["links"] == []

    def test_a_deferred_relation_is_drawn_apart_from_every_other_edge(self):
        state, _ = self.judged({("Bob", "Alice"): CLOSE_MATCH})
        state.update(turn(ALICE, CORP, link=("e1", "worksFor", "e2")))
        state.update(turn(BOB))
        overlays = state.edge_overlays()
        assert [o["color"] for o in overlays] == [CLOSE_MATCH_COLOUR]
        assert all(e.action()["dashed"] for e in state.edges.values() if e.kind == "closeMatch")

    def test_a_merge_records_the_conflict_rather_than_taking_the_newer_value(self):
        state, _ = self.judged({("Example Corp", "Example Corp"): EXACT_MATCH})
        state.update(turn(("e2", "Organization", "Example Corp")))
        corp_id = next(iter(state.nodes))
        second = TripleSet(
            triples=frozenset({
                make_triple("e2", "name", "Example Corp"),
                make_triple("e2", "address", "Berlin"),
            }),
            classes={"e2": "Organization"},
            provenance={},
        )
        third = TripleSet(
            triples=frozenset({
                make_triple("e2", "name", "Example Corp"),
                make_triple("e2", "address", "Munich"),
            }),
            classes={"e2": "Organization"},
            provenance={},
        )
        state.update(build_graph(second))
        state.update(build_graph(third))
        described = state.describe()
        assert len(described["entities"]) == 1
        assert described["conflicts"] == {corp_id: ["address"]}
        node = state.nodes[corp_id]
        assert node.data["address"] == "Berlin"
        assert node.data["address (conflict)"] == "Munich"

    def test_one_answer_reporting_one_thing_twice_draws_one_node(self):
        """Nano reported the organisation twice in a single answer.

        The same rule settles it: the graph is one graph, and an answer is not
        a scope the identity step is allowed to skip.
        """
        state, judge = self.judged({})
        state.update(
            build_graph(
                named_answer(ALICE, CORP, ("e3", "Organization", "Example Corp"), link=("e1", "worksFor", "e2"))
            )
        )
        described = state.describe()
        assert sorted(described["labels"].values()) == ["Alice", "Example Corp"]
        assert [d.route for d in state.ledger.decisions if d.merges] == ["agreement"]
        assert judge.asked == []

    def test_a_merged_node_takes_the_class_the_other_half_stated(self):
        state, _ = self.judged({})
        state.update(build_graph(named_answer(("e1", None, "Example Corp"), ("e2", "Organization", "Example Corp"))))
        described = state.describe()
        assert list(described["types"].values()) == ["Organization"]
        assert list(described["labels"].values()) == ["Example Corp"]

    def test_different_classes_are_decided_without_asking(self):
        state, judge = self.judged({})
        state.update(turn(ALICE))
        state.update(turn(CORP))
        # Alice is placed with nothing yet drawn to compare against, so the
        # only comparison the ledger ever makes is Example Corp against her.
        assert [(d.outcome, d.route) for d in state.ledger.decisions] == [(DIFFERENT, "agreement")]
        assert judge.asked == []

    def test_coverage_falls_when_a_judge_defers(self):
        state, _ = self.judged({("Bob", "Alice"): CLOSE_MATCH})
        state.update(turn(ALICE))
        state.update(turn(BOB))
        assert state.describe()["identity"]["coverage"] == 0.0

    def test_with_no_judge_nothing_but_exact_agreement_merges(self):
        """And the no-op is not billed as a call.

        `JUDGE` is documented as the route that spent one, and the read-out
        reports the two routes apart so the cost is on screen rather than in
        a bill. A session with no judge configured makes no calls, so it must
        not read as "decided by judge".
        """
        state = GraphState()
        state.update(turn(ALICE))
        state.update(turn(BOB))
        described = state.describe()
        assert len(described["entities"]) == 2
        assert [d.judge for d in state.ledger.decisions] == [None]
        assert described["identity"]["counts"]["judge"] == 0
        assert described["identity"]["coverage"] == 0.0

    def test_auto_merge_off_leaves_an_exact_match_as_a_deferred_edge(self):
        """The toggle, not the decision, decides whether this folds.

        The identical organisation still settles free, by agreement: what
        changes is what the graph does about it. Off, it is drawn exactly the
        way an unsure ``closeMatch`` already is, for a person to confirm,
        rather than folded into one node on sight.
        """
        judge = StubJudge({("Bob", "Alice"): DIFFERENT})
        state = GraphState(judge=judge, auto_merge_exact_match=False)
        state.update(turn(ALICE, CORP, link=("e1", "worksFor", "e2")))
        state.update(turn(BOB, CORP, link=("e1", "worksFor", "e2")))
        described = state.describe()
        assert len(described["entities"]) == 4
        merges = [d for d in state.ledger.decisions if d.merges]
        assert [(d.outcome, d.route) for d in merges] == [(EXACT_MATCH, "agreement")]
        assert len(described["close_matches"]) == 1


class TestReadOuts:
    def test_the_score_panel_reports_every_dimension_primary_first(self):
        from oold_llm_bench.grading.score import score_task

        task = quantity_task()
        produced = TripleSet(
            triples=frozenset({make_triple("q1", "value", Quantity(magnitude=1.75, unit="meter"))}),
            classes={"q1": "Length"},
            provenance={},
        )
        rows = score_rows(score_task(task, produced))
        assert rows[0]["dimension"] == "value"
        assert rows[0]["f1"] == 1.0
        assert {row["dimension"] for row in rows} >= {"value", "entity", "class", "unit"}

    def test_the_near_dimensions_follow_the_strict_ones_they_widen(self):
        """A value read correctly but filed under a vocabulary-adjacent name,
        or a class answered one step from the expected one, is a different
        finding from a miss, and the score panel used to drop it:
        `score_task` reports it under `value_near_property`/`property_near`/
        `class_near`, and the fixed `order` list named only the strict three.
        """
        from oold_llm_bench.grading.score import score_task
        from oold_llm_bench.grading.vocabulary import PropertyHierarchy

        def instance(class_path: str, **fields) -> ExpectedInstance:
            return ExpectedInstance(key="p1", class_path=class_path, fields=fields)

        def task(exp: ExpectedInstance, class_parents=None) -> TaskRecord:
            return TaskRecord(
                id="t-near",
                document="Jane Doe wrote it.",
                expected=[exp],
                corpus=CorpusRef(source=Source.SYNTHETIC, document_id="t-near", content_hash="0" * 64),
                split=Split.DEV,
                class_parents=class_parents,
            )

        def produced(class_path: str, **fields) -> TripleSet:
            return TripleSet(
                triples=frozenset(make_triple("a", prop, value) for prop, value in fields.items()),
                classes={"a": class_path},
                provenance={},
            )

        # Same class both sides, so alignment pairs the two entities on the
        # class-agreement bonus alone; the property name is the thing the
        # vocabulary has to recover.
        vocabulary = PropertyHierarchy(parents={"author": frozenset({"creator"}), "creator": frozenset()})
        value_result = score_rows(
            score_task(
                task(instance("Person", author="Jane Doe")),
                produced("Person", creator="Jane Doe"),
                vocabulary=vocabulary,
            )
        )
        value_rows = {row["dimension"]: row for row in value_result}
        assert value_rows["value_near_property"]["f1"] == pytest.approx(1.0)
        assert value_rows["property_near"]["f1"] == pytest.approx(1.0)
        assert value_rows["value"]["f1"] == 0.0

        # Same property both sides, differing-but-related classes, so the
        # lineage is what forgives the mismatch and not the vocabulary.
        class_result = score_rows(
            score_task(
                task(instance("Actor", name="Jane Doe"), class_parents={"Actor": ["Person"]}),
                produced("Person", name="Jane Doe"),
            )
        )
        class_rows = {row["dimension"]: row for row in class_result}
        assert class_rows["class_near"]["f1"] == pytest.approx(1.0)
        assert class_rows["class"]["f1"] == 0.0

        value_names = [row["dimension"] for row in value_result]
        class_names = [row["dimension"] for row in class_result]
        assert value_names.index("value_near_property") == value_names.index("value") + 1
        assert value_names.index("property_near") == value_names.index("property") + 1
        assert class_names.index("class_near") == class_names.index("class") + 1

    def test_a_wrong_answer_scores_below_a_right_one(self):
        from oold_llm_bench.grading.score import score_task

        task = quantity_task()
        wrong = TripleSet(
            triples=frozenset({make_triple("q1", "value", Quantity(magnitude=99.0, unit="gram"))}),
            classes={"q1": "Mass"},
            provenance={},
        )
        rows = {row["dimension"]: row for row in score_rows(score_task(task, wrong))}
        assert rows["value"]["f1"] == 0.0
        assert rows["class"]["f1"] == 0.0

    def test_the_cost_panel_attributes_tokens_to_the_step_that_spent_them(self):
        from oold.agent.client import CallLog, TokenUsage

        log = CallLog()
        with log.timed("plan", "m") as sink:
            sink.append(TokenUsage(input_tokens=100, output_tokens=10))
        for _ in range(2):
            with log.timed("fill", "m") as sink:
                sink.append(TokenUsage(input_tokens=200, output_tokens=20))

        rows = {row["step"]: row for row in cost_rows(log)}
        assert rows["plan"]["calls"] == 1
        assert rows["fill"]["calls"] == 2
        assert rows["fill"]["input_tokens"] == 400
        assert cost_total(cost_rows(log))["total_tokens"] == 550

    def test_the_cost_panel_is_empty_without_a_log(self):
        assert cost_rows(None) == []
        assert cost_total([]) == {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "errors": 0,
        }

    def test_the_call_log_tags_every_call_with_its_turn_and_keeps_them_apart(self):
        """Unlike the cost panel, which pools a turn's calls, a session log
        keeps one row per call so a reader can scroll back through the order
        they were made in."""
        from oold.agent.client import CallLog, TokenUsage

        from oold_llm_bench.playground.panels import session_call_rows

        log = CallLog()
        with log.timed("fill", "m") as sink:
            sink.append(TokenUsage(input_tokens=1, output_tokens=1))
        rows = session_call_rows(log, turn=3)
        assert [row["turn"] for row in rows] == [3]
        assert rows[0]["step"] == "fill"
        assert session_call_rows(None, turn=1) == []

    def test_the_documents_panel_is_one_yaml_document_per_entity(self):
        from oold_llm_bench.playground.panels import document_yaml

        text = document_yaml([{"id": "e1", "type": "Person", "name": "Alice"}, {"id": "e2", "name": "Bob"}])
        assert text.count("---") == 1
        assert "name: Alice" in text
        assert "name: Bob" in text
        assert document_yaml([]) == ""

    def test_the_schema_panel_names_the_catalogue_trim_and_the_provider_cap(self):
        from oold.agent.provider import profile_for

        declared = answer_schema(157)
        sent = answer_schema(40)
        rows = {row["measure"]: row["value"] for row in schema_rows(None, declared=declared, sent=sent)}
        assert rows["entity properties after catalogue trim"] == "40 of 157"

        with_profile = schema_rows(None, declared=declared, sent=sent, profile=profile_for("anthropic"))
        assert {"measure": "optional properties anthropic accepts", "value": 16} in with_profile

    def test_the_schema_panel_reports_what_the_provider_subset_removed(self):
        from oold.agent.provider import prepare, profile_for

        schema = {
            "type": "object",
            "properties": {"a": {"type": "string", "minLength": 2}, "b": {"anyOf": [{"type": "string"}]}},
        }
        _, degradation = prepare(schema, profile_for("anthropic"), grounding=False)
        rows = {row["measure"]: row["value"] for row in schema_rows(degradation)}
        assert "anyOf" in degradation.dropped
        assert rows["constraints described"] >= 1
        assert "of" in rows["schema keywords"]
        assert [row["keyword"] for row in degradation_rows(degradation)] == sorted(degradation.dropped)

    def test_the_validation_panel_names_why_an_answer_fails(self):
        class Result:
            def __init__(self) -> None:
                self.payload = {"entities": []}
                self.invalid = ["at /entities/0: 'type' is a required property"]
                self.repairs = 2
                self.dropped = ["NotAClass"]
                self.unpinned = ["publisherImprint"]

        rows = {(row["check"], str(row["detail"])) for row in validation_rows(Result())}
        assert ("repair attempts", "2") in rows
        assert ("schema errors", "1") in rows
        assert ("gate dropped", "NotAClass") in rows
        assert ("reference left open", "publisherImprint") in rows

    def test_the_validation_panel_says_nothing_without_a_result(self):
        assert validation_rows(None) == []


class TestOrchestrationSwitch:
    """Every option has to build the agent it claims, through the adapter."""

    @pytest.mark.parametrize("orchestration", ORCHESTRATIONS)
    def test_each_option_builds_the_orchestration_it_names(self, orchestration):
        from oold.agent.enforcement import Orchestration

        from oold_llm_bench.runner.adapter import build_agent

        cell = build_cell(quantity_task(), Options(orchestration=orchestration, model="gpt-5-mini"))
        agent = build_agent(cell, ReplayClient(quantity_task()))
        assert agent.orchestration is Orchestration(orchestration)

    def test_an_unknown_orchestration_is_refused_before_a_call(self):
        with pytest.raises(ValueError, match="unknown orchestration"):
            Options(orchestration="recursive").condition()

    @pytest.mark.parametrize(
        "arm", ["schema-dump-catalog-flat-enforced", "catalog-flat-enforced", "schema-dump-catalog-enforced"]
    )
    def test_each_arm_builds_the_enforcement_it_names(self, arm):
        from oold.agent.enforcement import ARMS

        from oold_llm_bench.runner.adapter import build_enforcement

        cell = build_cell(quantity_task(), Options(arm=arm, model="gpt-5-mini"))
        enforcement = build_enforcement(cell)
        assert enforcement.decode_constraint is ARMS[arm].decode_constraint
        assert enforcement.schema_in_prompt is ARMS[arm].schema_in_prompt

    def test_the_condition_key_names_the_orchestration(self):
        assert "segmented" in Options(orchestration="segmented").label()
        assert "select_then_fill(k3)" in Options(orchestration="select_then_fill").label()


class TestReplayRuns:
    """A whole run, end to end, with the ground truth standing in for a model."""

    def test_single_shot_makes_one_call(self):
        task = linked_task()
        client = ReplayClient(task)
        outcome = run_once(build_cell(task, Options(orchestration="single_shot", model="gpt-5-mini")), client)
        assert outcome.error is None
        assert client.calls == ["extract"]
        assert len(list(outcome.result.calls)) == 1

    def test_segmented_makes_one_call_plus_one_per_shortlist(self):
        task = linked_task()
        client = ReplayClient(task)
        outcome = run_once(build_cell(task, Options(orchestration="segmented", model="gpt-5-mini")), client)
        assert client.calls == ["select", "fill", "fill"]
        steps = {row["step"]: row["calls"] for row in cost_rows(outcome.result.calls)}
        assert steps == {"plan": 1, "fill": 2}

    def test_only_segmented_can_express_the_edge(self):
        task = linked_task()
        graphs = {}
        for orchestration in ORCHESTRATIONS:
            options = Options(orchestration=orchestration, model="gpt-5-mini")
            graphs[orchestration] = drawn(run_once(build_cell(task, options), ReplayClient(task)))
        assert graphs["single_shot"]["links"] == 0
        assert graphs["select_then_fill"]["links"] == 0
        assert graphs["segmented"]["links"] == 1

    def test_an_omitted_target_leaves_the_edge_dangling(self):
        task = linked_task()
        options = Options(orchestration="segmented", model="gpt-5-mini")
        outcome = run_once(build_cell(task, options), ReplayClient(task, omit=["e2"]))
        assert len(outcome.result.dangling) == 1
        assert drawn(outcome)["dangling"] == 1
        assert drawn(outcome)["missing"] == 1

    def test_the_score_is_shown_for_a_task_with_ground_truth(self):
        task = linked_task()
        options = Options(orchestration="segmented", model="gpt-5-mini")
        outcome = run_once(build_cell(task, options), ReplayClient(task))
        assert outcome.score is not None
        assert outcome.primary == pytest.approx(1.0)

    def test_a_missing_entity_costs_the_score(self):
        task = linked_task()
        options = Options(orchestration="segmented", model="gpt-5-mini")
        outcome = run_once(build_cell(task, options), ReplayClient(task, omit=["e2"]))
        assert outcome.score is not None
        assert outcome.score.primary < 1.0

    def test_a_provider_failure_is_returned_and_not_raised(self):
        class Broken:
            model = "broken"

            def invoke(self, messages, *, response_format=None, strict=False) -> Never:
                raise RuntimeError("no route to host")

        outcome = run_once(build_cell(quantity_task(), Options(model="gpt-5-mini")), Broken())
        assert outcome.error is not None
        assert "no route to host" in outcome.error
        assert outcome.graph is None


class TestReplayClient:
    def test_the_plan_offers_every_entity_its_own_class(self):
        """No id: the plan step assigns one by position and a replay stating
        its own would describe entities under names no later step knows."""
        client = ReplayClient(linked_task())
        plan = client._plan()["entities"]
        assert all("id" not in entry for entry in plan)
        assert [entry["candidates"] for entry in plan] == [["CreativeWork"], ["Organization"]]

    def test_an_omitted_entity_is_not_planned(self):
        client = ReplayClient(linked_task(), omit=["e1"])
        assert len(client._plan()["entities"]) == 1
        assert client.planned == {"e2": "e1"}

    def test_the_entities_are_written_under_the_keys_the_plan_assigns(self):
        """Or an extract answer resolves against nothing and every edge
        comes back dangling."""
        client = ReplayClient(linked_task())
        assert client.planned == {"e1": "e1", "e2": "e2"}
        assert [e["id"] for e in client._entities(None, with_ids=True)["entities"]] == ["e1", "e2"]

    def test_a_fill_call_reports_only_the_ids_it_was_asked_for(self):
        mentions = {"e1": "Alpha (e1)", "e2": "Beta (e2)"}
        prompt = 'Read the document and report these entities, each under the id given here: e1 ("Alpha (e1)"). Give'
        assert _ids_in(prompt, mentions) == {"e1"}

    def test_a_prose_arm_is_answered_with_the_document(self):
        task = quantity_task()
        client = ReplayClient(task)

        class Message:
            def __init__(self, content):
                self.content = content

        reply = client.invoke([Message("Answer in plain prose. State each entity.")])
        assert reply.text == task.document
        assert client.calls == ["prose"]


class TestCorpora:
    def test_a_missing_schema_collection_says_what_to_set(self, monkeypatch):
        monkeypatch.delenv(SCHEMAS_ENV, raising=False)
        with pytest.raises(MissingSchemas, match=SCHEMAS_ENV):
            schemas_directory()

    def test_a_directory_that_is_not_a_module_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.delenv(SCHEMAS_ENV, raising=False)
        (tmp_path / "notes.txt").write_text("nothing here", encoding="utf-8")
        with pytest.raises(MissingSchemas, match=re.escape("no *.schema.json")):
            schemas_directory(tmp_path)

    def test_the_default_corpus_is_schemaorg(self):
        assert CORPORA[0] == "schemaorg"

    def test_wiki_measurements_needs_no_second_directory(self):
        tasks = wiki_tasks(count=3)
        assert len(tasks) == 3
        assert all(task.expected[0].fields["value"].unit for task in tasks)
        assert is_scoreable(tasks[0])

    def test_every_corpus_this_test_file_knows_about_is_offered(self):
        assert set(CORPORA) >= {
            "schemaorg",
            "wiki-measurements",
            "wikidata-schemaorg",
            "linked-articles",
            "sequence",
        }


SCHEMAS = os.environ.get(SCHEMAS_ENV)
needs_schemaorg = pytest.mark.skipif(
    not (SCHEMAS and Path(SCHEMAS).is_dir()),
    reason=f"set {SCHEMAS_ENV} to the generated schema.org module",
)

needs_wikidata_documents = pytest.mark.skipif(
    not DOCUMENTS_CACHE.is_file(),
    reason=f"needs {DOCUMENTS_CACHE}: scripts/fetch_wikidata_documents.py, or uv sync --extra corpora for the Hub",
)

needs_wikidata_links = pytest.mark.skipif(
    not LINKS_CACHE.is_file(),
    reason=f"needs {LINKS_CACHE}: scripts/harvest_wikidata_links.py",
)


@needs_wikidata_documents
class TestWikidataSchemaorgCorpus:
    """The harvested Wikidata-schema.org corpus, offered as a playground source."""

    def test_the_tasks_are_grounded_and_scoreable(self):
        tasks = wikidata_schemaorg_tasks(count=5)
        assert len(tasks) == 5
        assert all(task.id.startswith("wds-") for task in tasks)
        assert all(is_scoreable(task) for task in tasks)
        # Real prose and not a generation: the document is not written from
        # the expectation the way every other corpus here writes its own.
        assert all(len(task.document) > 20 for task in tasks)

    def test_the_count_is_a_prefix_and_not_a_sample(self):
        """Two callers asking for the same count see the same tasks."""
        assert [t.id for t in wikidata_schemaorg_tasks(count=4)] == [t.id for t in wikidata_schemaorg_tasks(count=8)][
            :4
        ]


@needs_wikidata_links
class TestLinkedArticlesCorpus:
    """A source lead and a link its text makes to another entity in the corpus."""

    def test_a_task_carries_the_link_as_a_reference_to_a_named_target(self):
        from oold_llm_bench.corpus.linked_articles import LINK_PROPERTY

        tasks = linked_articles_tasks(count=5)
        assert len(tasks) == 5
        for task in tasks:
            source = task.expected[0]
            links = source.fields.get(LINK_PROPERTY)
            assert links and all(isinstance(v, Reference) for v in links), (
                f"{task.id}'s source names no {LINK_PROPERTY} reference"
            )
            targets = {instance.key for instance in task.expected[1:]}
            assert {ref.key for ref in links} <= targets, f"{task.id} points past its own target stubs"

    def test_the_linked_answer_resolves_rather_than_dangles(self):
        """Replaying ground truth draws both ends and the edge between them:
        this is what "a cross-document link resolved" looks like without a
        live model, because the replay client answers from the same
        `expected` the target's own stub is filed under."""
        task = linked_articles_tasks(count=1)[0]
        options = Options(orchestration="segmented", model="gpt-5-mini")
        outcome = run_once(build_cell(task, options), ReplayClient(task))
        assert outcome.error is None
        assert drawn(outcome)["dangling"] == 0
        assert drawn(outcome)["links"] >= 1


@needs_schemaorg
class TestSequenceCorpus:
    """One entity's facts split across documents, the natural step-through."""

    def test_a_sequence_is_offered_as_one_task_per_step_in_order(self):
        corpus = load_schemaorg()
        tasks = sequence_tasks(corpus, count=1, seed=5, n_documents=3)
        assert [t.id for t in tasks] == ["pg-sequence-5-seq0", "pg-sequence-5-seq1", "pg-sequence-5-seq2"]
        # One class throughout: every step is the same entity, so the
        # catalogue offered at each step has to agree or the picture would
        # show one node changing type mid-sequence.
        assert len({(t.catalogue or [])[0] for t in tasks}) == 1
        assert all(is_scoreable(t) for t in tasks)

    def test_stepping_through_a_sequence_grows_one_graph_and_asks_identity(self):
        """Folding step after step is the corpus's own use case, and the
        corpus's own truth is that the three steps are one entity.

        Every step refers to it by the same designator and states a different
        subset of its properties, so each one agrees with what is already
        drawn and the split document reassembles into the node it came from.
        Agreement decides it, so no judge is asked and none is needed.
        """
        corpus = load_schemaorg()
        # No contradiction to fold. Whether a conflicting value is kept beside
        # the first is a question about merging, asked where merging is tested;
        # here the three steps state different parts of one entity and the
        # assertion is that they come back together.
        tasks = sequence_tasks(corpus, count=1, seed=5, n_documents=3, conflict_rate=0.0)
        options = Options(orchestration="segmented", model="gpt-5-mini", catalogue_size=None)
        state = GraphState()
        for task in tasks:
            outcome = run_once(build_cell(task, options), ReplayClient(task))
            assert outcome.graph is not None
            state.update(outcome.graph)
        described = state.describe()
        assert described["turns"] == 3
        assert len(described["entities"]) == 1
        assert described["conflicts"] == {}
        identity = described["identity"]
        assert identity["counts"] == {
            "skos:exactMatch": 2,
            "skos:closeMatch": 0,
            "different": 0,
            "agreement": 2,
            "judge": 0,
        }
        assert identity["coverage"] == 1.0
        # Reassembled and not merely deduplicated: a fold that kept one step
        # and dropped the others would also leave one node.
        node = state.nodes[described["entities"][0]]
        split = {normalise_property(prop) for task in tasks for instance in task.expected for prop in instance.fields}
        assert split <= set(node.data), f"the fold lost {sorted(split - set(node.data))}"


@needs_schemaorg
class TestSchemaOrgCorpus:
    """Only where the generated module is present, which a clone is not."""

    def test_the_corpus_reports_its_digest_and_its_pools(self):
        corpus = load_schemaorg()
        described = {key: value for key, value in corpus.describe().items() if isinstance(value, int)}
        assert described["files"] > 0
        assert described["describable"] > 0
        assert described["linked"] <= described["describable"]

    def test_a_linked_draw_gives_two_entities_and_an_edge(self):
        task = schemaorg_tasks(load_schemaorg(), count=1, seed=1)[0]
        assert len(task.expected) == 2
        edges = [
            value for instance in task.expected for value in instance.fields.values() if isinstance(value, Reference)
        ]
        assert len(edges) == 1

    def test_a_pasted_document_carries_no_score(self):
        corpus = load_schemaorg()
        task = paste_task(corpus, "Some prose nobody wrote a ground truth for.")
        assert not is_scoreable(task)
        assert task.catalogue

    def test_two_pastes_of_one_set_are_offered_the_same_classes(self):
        corpus = load_schemaorg()
        first = paste_task(corpus, "one", catalogue_set="Organization")
        second = paste_task(corpus, "two", catalogue_set="Organization")
        assert first.catalogue is not None
        assert first.catalogue == second.catalogue


@needs_schemaorg
class TestAPastedDocumentChoosesANamedSet:
    """A count is the wrong way to choose a catalogue.

    "Andrea works at ExampleCorp" was shown 25 classes of 122, holding neither
    Person nor Organization. Thing was the only one that fitted, Thing declares
    no links, so the plan shortlisted it for both entities, they shared one
    fill call, and the edge had no slot to go in. The model was right and the
    catalogue was wrong.

    The sets are the ontology's own: the child of Thing each class descends
    through. Asking for "Organization" says what you want in a way that "25"
    cannot.
    """

    def test_every_describable_class_is_offered_by_default(self):
        corpus = load_schemaorg()
        task = paste_task(corpus, "Andrea works at ExampleCorp")
        assert set(task.catalogue or ()) == set(corpus.catalogue)

    def test_the_classes_a_reader_would_pick_are_there(self):
        corpus = load_schemaorg()
        offered = set(paste_task(corpus, "Andrea works at ExampleCorp").catalogue or ())
        assert {"Person", "Organization"} <= offered

    def test_a_named_set_narrows_to_its_branch(self):
        corpus = load_schemaorg()
        task = paste_task(corpus, "Andrea works at ExampleCorp", catalogue_set="Organization")
        offered = set(task.catalogue or ())
        assert "Organization" in offered
        assert "Person" not in offered

    def test_several_sets_are_offered_together_because_a_sentence_crosses_them(self):
        corpus = load_schemaorg()
        sets = catalogue_sets(corpus)
        task = paste_task(corpus, "Andrea works at ExampleCorp", catalogue_set=["Person", "Organization"])
        offered = set(task.catalogue or ())
        assert offered == set(sets["Person"]) | set(sets["Organization"])
        assert {"Person", "Organization"} <= offered
        assert len(offered) < len(sets[ALL_CLASSES])

    def test_the_offered_classes_do_not_depend_on_the_order_the_sets_were_named(self):
        corpus = load_schemaorg()
        one = paste_task(corpus, "x", catalogue_set=["Person", "Organization"]).catalogue
        other = paste_task(corpus, "x", catalogue_set=["Organization", "Person"]).catalogue
        assert one == other

    def test_a_paste_can_express_an_edge_because_its_schema_declares_one(self):
        """The reference draw is linked, so the link properties are in it.

        Without that the answer schema carries no link slot at all, and a
        relation the document states has nowhere to go but a text field.
        """
        corpus = load_schemaorg()
        task = paste_task(corpus, "Andrea works at ExampleCorp", catalogue_set=["Person", "Organization"])
        slots = (task.answer_schema or {})["properties"]["entities"]["items"]["properties"]
        assert "worksFor" in slots
        assert "worksFor" in (task.property_ranges or {})

    def test_a_paste_is_offered_the_slot_its_entities_are_named_by(self):
        """The generated corpus withholds ``name`` and a pasted sentence needs it.

        Asked for "Andrea works at ExampleCorp" without it, gpt-5-nano answered
        with ``additionalName`` on one run and ``address`` on the next.
        """
        corpus = load_schemaorg()
        task = paste_task(corpus, "Andrea works at ExampleCorp", catalogue_set=["Person", "Organization"])
        slots = (task.answer_schema or {})["properties"]["entities"]["items"]["properties"]
        assert NAME_SLOT in slots
        assert all(NAME_SLOT in props for props in (task.branches or {}).values())
        assert all(f"  {NAME_SLOT} (text)" in text for text in (task.catalogue_text or {}).values())

    def test_the_sets_are_named_after_the_hierarchy(self):
        sets = catalogue_sets(load_schemaorg())
        assert sets[ALL_CLASSES] == load_schemaorg().catalogue
        assert {"Intangible", "CreativeWork", "Organization", "Person"} <= set(sets)

    def test_an_unknown_set_says_what_it_expected(self):
        corpus = load_schemaorg()
        with pytest.raises(KeyError, match="unknown class set"):
            paste_task(corpus, "anything", catalogue_set="NotASet")


@needs_schemaorg
class TestTheCatalogueTheEmbeddingConditionOffers:
    """One collection, two catalogues, chosen by the axis and not by the corpus.

    A class the schema only ever embeds has two routes to the answer once the
    embedding is offered, and the top-level one wins. Measured with
    claude-haiku-4-5 on a person and their address: offered both, the model
    ignores the object slot and returns a payload byte-identical to the one it
    returns with the axis off; offered `Person` alone, it nests the address on
    the first attempt.
    """

    VALUE_OBJECTS = (
        "ActionAccessSpecification",
        "AggregateRating",
        "AlignmentObject",
        "BedDetails",
        "BreadcrumbList",
        "BroadcastFrequencySpecification",
        "ContactPoint",
        "DataFeedItem",
        "DefinedRegion",
        "DeliveryChargeSpecification",
        "DigitalDocumentPermission",
        "Distance",
        "Energy",
        "EnergyConsumptionDetails",
        "EngineSpecification",
        "FloorPlan",
        "GeoCoordinates",
        "GeoShape",
        "GeospatialGeometry",
        "HealthPlanCostSharingSpecification",
        "HowToSection",
        "HowToStep",
        "HowToSupply",
        "HowToTool",
        "InteractionCounter",
        "ItemList",
        "ListItem",
        "LocationFeatureSpecification",
        "Mass",
        "MerchantReturnPolicySeasonalOverride",
        "MonetaryAmount",
        "MonetaryAmountDistribution",
        "NutritionInformation",
        "Observation",
        "OccupationalExperienceRequirements",
        "OfferCatalog",
        "OfferShippingDetails",
        "OpeningHoursSpecification",
        "PostalAddress",
        "PostalCodeRangeSpecification",
        "PriceSpecification",
        "PropertyValue",
        "QuantitativeValue",
        "Rating",
        "RepaymentSpecification",
        "Schedule",
        "Seat",
        "ServiceChannel",
        "ServicePeriod",
        "ShippingConditions",
        "ShippingDeliveryTime",
        "ShippingRateSettings",
        "ShippingService",
        "StatisticalVariable",
        "StructuredValue",
        "TypeAndQuantityNode",
        "UnitPriceSpecification",
        "WarrantyPromise",
    )
    """What the current collection says, so a regeneration that moves it says so."""

    def task(self):
        return schemaorg_tasks(load_schemaorg(), count=1, seed=1)[0]

    def test_the_collection_names_the_classes_it_only_ever_embeds(self):
        corpus = load_schemaorg()
        assert len(corpus.describable) == 906
        assert value_object_classes(corpus.classes, corpus.describable) == self.VALUE_OBJECTS

    def test_a_class_neither_embedded_nor_pointed_at_is_none_of_them(self):
        """Nothing offers these as an object, so a rule keeping link targets
        alone would lose them."""
        derived = set(value_object_classes(load_schemaorg().classes))
        assert not derived & {"Article", "Book", "Flight", "JobPosting"}

    def test_a_generated_task_records_them_among_the_classes_it_offers(self):
        task = self.task()
        assert task.value_objects == list(self.VALUE_OBJECTS)
        assert set(task.value_objects or ()) < set(task.catalogue or ())

    def test_the_axis_off_offers_the_whole_catalogue(self):
        """An excluded class would be unreachable: with no embedding offered,
        nothing else in the prompt holds one."""
        task = self.task()
        cell = build_cell(task, Options(catalogue_size=None, embed_nested=False))
        assert offered_catalogue(cell) == task.catalogue

    def test_the_axis_on_offers_none_of_them(self):
        task = self.task()
        offered = offered_catalogue(build_cell(task, Options(catalogue_size=None, embed_nested=True)))
        assert not set(offered) & set(self.VALUE_OBJECTS)
        assert len(offered) == len(task.catalogue or []) - len(self.VALUE_OBJECTS)
        assert "JobPosting" in offered


@needs_schemaorg
class TestTheConditionTheInterfaceAdvertises:
    """What the pane promises has to be what the submission runs.

    Two choices are overruled past the widget. A pasted document is never
    trimmed, because the trim keeps the classes an expectation names and a
    paste has none, and offline replay never asks a judge, because asking one
    is a call. Both were applied where the run was built and nowhere where it
    was reported, so the pane advertised a trim of 25 over a paste that ran
    untrimmed and named a judge that decided nothing.
    """

    @pytest.fixture
    def playground(self):
        pytest.importorskip("panel")
        pytest.importorskip("panelini")
        from oold_llm_bench.playground.app import Playground

        return Playground(load_schemaorg(), task_count=2)

    def test_a_paste_is_not_advertised_with_a_trim_it_will_not_run(self, playground):
        pasted = paste_task(load_schemaorg(), "Andrea works at ExampleCorp")
        assert playground.effective_options(pasted).catalogue_size is None
        assert "n25" not in playground._condition_html()

    def test_a_loaded_corpus_task_is_advertised_with_the_trim_it_runs(self, playground):
        """Published on the load and not only on the next control change,
        because loading a document is one of the ways the condition moves."""
        playground._on_load(None)
        assert playground.effective_options(playground.loaded).catalogue_size == 25
        assert "n25" in str(playground.condition_pane.object)

    def test_offline_replay_reports_the_judge_it_will_not_ask(self, playground):
        playground.judge_choice.value = "gpt-5-nano"
        assert playground.effective_options().judge_model is None
        assert 'data-judge="none"' in playground._condition_html()
        assert "gpt-5-nano" in playground._identity_html()

    def test_the_judge_is_reported_once_a_provider_can_be_asked(self, playground):
        from oold_llm_bench.playground.app import PROVIDER

        playground.judge_choice.value = "gpt-5-nano"
        playground.client_choice.value = PROVIDER
        assert playground.effective_options().judge_model == "gpt-5-nano"
        assert 'data-judge="gpt-5-nano"' in playground._condition_html()

    def test_auto_merge_defaults_on_and_is_advertised(self, playground):
        assert playground.auto_merge_toggle.value is True
        assert 'data-auto-merge="true"' in playground._condition_html()

    def test_turning_auto_merge_off_is_advertised_and_reaches_the_graph(self, playground):
        """The widget and not a hardcoded default is what `fold` reads."""
        playground.auto_merge_toggle.value = False
        assert 'data-auto-merge="false"' in playground._condition_html()
        playground.fold(Outcome(cell=None, graph=build_graph(triples(("e1", "name", "x")))))
        assert playground.state.auto_merge_exact_match is False

    def test_the_documents_panel_is_empty_before_anything_is_extracted(self, playground):
        assert "No entity" in playground._documents_html()

    def test_the_documents_panel_lists_what_the_graph_holds(self, playground):
        playground.fold(Outcome(cell=None, graph=build_graph(triples(("e1", "name", "Alice")))))
        assert "name: Alice" in playground._documents_html()

    def test_a_document_carries_the_links_leaving_it(self, playground):
        """A dump of properties alone says nothing about the graph."""
        payload = {
            "entities": [
                {"id": "e1", "type": "Person", "name": "Alice", "worksFor": "e2"},
                {"id": "e2", "type": "Organization", "name": "ExampleCorp"},
            ]
        }
        playground.fold(Outcome(cell=None, graph=build_graph(extract_json(payload))))
        alice, corp = sorted(playground.state.nodes.values(), key=lambda n: n.label)
        documents = {document["id"]: document for document in playground.state.documents()}
        # The id of the other document and not its label, so the dump can be
        # walked. The edge is written once, under the entity that asserted it.
        assert documents[alice.id]["works_for"] == corp.id
        assert "works_for" not in documents[corp.id]
        assert f"works_for: {corp.id}" in playground._documents_html()


@needs_schemaorg
class TestTheInterfaceBuildsItsOwnGraph:
    """`extract` rebuilds the graph the session already built, for one reason.

    ``show_classes`` is a choice the interface owns and the session knows
    nothing about. Rebuilding means every other input has to be handed over a
    second time, and an input left out of the second call is invisible: the
    session's own graph is correct and the one on screen is not.
    """

    @pytest.fixture
    def playground(self):
        pytest.importorskip("panel")
        pytest.importorskip("panelini")
        from oold_llm_bench.playground.app import Playground

        return Playground(load_schemaorg(), task_count=2, client_for=lambda *args: None)

    def test_a_mention_the_plan_read_reaches_the_graph_on_screen(self, playground, monkeypatch):
        from types import SimpleNamespace

        from oold_llm_bench.playground import app as module

        produced = extract_json({"entities": [{"id": "e1", "type": "Person", "worksFor": "e2"}]})
        result = SimpleNamespace(mentions={"e1": "Jane"}, calls=None, links=[], dangling=[], selected={})
        monkeypatch.setattr(module, "run_once", lambda *a, **k: Outcome(cell=None, result=result, produced=produced))

        outcome = playground.extract("Jane works at ExampleCorp")
        labels = {node.id: node.label for node in outcome.graph.nodes.values() if node.kind == "entity"}
        assert labels == {"e1": "Jane"}
        assert outcome.graph.nodes["e1"].named is True


class TestLinksAreNotIdentityEvidence:
    """A reference value is an id the pipeline invented, not a property."""

    def test_a_link_slot_is_left_out_of_the_comparison(self):
        """Two records of one thing carry different ids for the same relation.

        Comparing them asks whether two answers agreed about a name the plan
        handed out, which is not a question about identity. Excluded here so
        that the merge rule sees the literals only.
        """
        from oold_llm_bench.playground.graph import Edge, Node, _comparable, _link_props

        node = Node(
            id="e1",
            label="Andrea",
            kind="entity",
            class_path="Person",
            data={"id": "e1", "type": "Person", "name": "Andrea", "works_for": "e2"},
        )
        edges = [Edge(source="e1", target="e2", label="works_for", kind="link")]
        assert _link_props(edges, "e1") == frozenset({"works_for"})
        assert dict(_comparable("e1", node, _link_props(edges, "e1")).values) == {"name": "Andrea"}
        assert "works_for" in _comparable("e1", node).values

    def test_two_entities_agreeing_only_on_a_link_are_not_merged(self):
        """Without the exclusion this is an exact match on nothing real.

        `decide`'s literal-restatement check merges two entities agreeing on
        every stated value whether or not either carries a name, which is
        what an orchestration resubmitting one unnamed entity needs (see
        `TestGraphState.test_an_unchanged_node_is_stored_rather_than_re_added`).
        It does not know a link property from any other, so the caller still
        has to leave link values out before calling it: the exclusion in
        `_comparable` (`test_a_link_slot_is_left_out_of_the_comparison`) is
        what stands between this and an exact match on nothing real, not
        anything in `decide` itself.
        """
        from oold_llm_bench.playground.identity import EXACT_MATCH, Comparable, decide

        left = Comparable(key="a", class_path="Person", values={"works_for": "e2"})
        right = Comparable(key="b", class_path="Person", values={"works_for": "e2"})
        assert decide(left, right, StubJudge({}, name="unused")).outcome == EXACT_MATCH

        bare = Comparable(key="a", class_path="Person", values={})
        judge = StubJudge({}, name="asked")
        assert decide(bare, Comparable(key="b", class_path="Person", values={}), judge).route == "judge"


class TestTheSmallerReadOutFaults:
    """Four places the interface said something it did not mean."""

    def test_coverage_of_nothing_is_not_full_coverage(self):
        """The number whose job is to make abstention visible, at rest."""
        from oold_llm_bench.playground.identity import coverage

        assert coverage([]) == 0.0

    def test_a_label_that_is_only_a_class_is_upgraded_by_a_real_name(self):
        """A fallback reads as a label while being the absence of one.

        A node drawn before any name arrived is labelled by its class, and
        treating that as present meant the node stayed "Organization" for
        good however many turns carried the real name.
        """
        from oold_llm_bench.playground.graph import Node, _fold, _is_named

        standing = Node(id="e2", label="Organization", kind="entity", class_path="Organization", data={"id": "e2"})
        named = Node(
            id="e2", label="ExampleCorp", kind="entity", class_path="Organization", data={"id": "e2"}, named=True
        )
        assert not _is_named(standing)
        assert _is_named(named)
        assert _fold(standing, named, []).label == "ExampleCorp"
        assert _fold(named, standing, []).label == "ExampleCorp"

    def test_a_property_stated_twice_is_still_compared(self):
        """`_data_of` keeps both readings as a list, and a list was skipped.

        The property most likely to settle an identity was the one most
        likely to be dropped, because a name emitted twice is exactly the
        shape a duplicate arrives in.
        """
        from oold_llm_bench.playground.graph import Node, _comparable

        node = Node(
            id="e1",
            label="Acme",
            kind="entity",
            class_path="Organization",
            data={"id": "e1", "type": "Organization", "name": ["Acme", "Acme Inc"]},
        )
        assert "name" in _comparable("e1", node).values

    def test_an_empty_submission_is_refused_rather_than_answered(self):
        """Running the example and drawing it as the user's answer is worse
        than saying there is nothing to run."""
        from oold_llm_bench.playground.corpora import SCHEMAS_ENV

        if not os.environ.get(SCHEMAS_ENV):
            pytest.skip(f"set {SCHEMAS_ENV}")
        pytest.importorskip("panel")
        pytest.importorskip("panelini")
        from oold_llm_bench.playground.app import Playground

        outcome = Playground(load_schemaorg(), task_count=2).extract("   ")
        assert outcome.error and "no document" in outcome.error
        assert outcome.graph is None


class TestPlaygroundCredentials:
    """The playground failed to call any model with "missing credentials"
    naming a variable a `.env` right next to it already set, because
    nothing in its entry point had ever read that file. The CLI already
    has this; this is the same fix in the other entry point."""

    def test_a_dotenv_next_to_the_working_directory_is_read(self, tmp_path, monkeypatch):
        from oold_llm_bench.playground.__main__ import _credentials

        monkeypatch.delenv("OOLD_BENCH_TEST_VAR", raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text("OOLD_BENCH_TEST_VAR=from-file\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        _credentials(None)
        import os

        assert os.environ["OOLD_BENCH_TEST_VAR"] == "from-file"

    def test_an_already_exported_variable_is_not_overwritten(self, tmp_path, monkeypatch):
        from oold_llm_bench.playground.__main__ import _credentials

        monkeypatch.setenv("OOLD_BENCH_TEST_VAR", "from-shell")
        env_file = tmp_path / ".env"
        env_file.write_text("OOLD_BENCH_TEST_VAR=from-file\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        _credentials(None)
        import os

        assert os.environ["OOLD_BENCH_TEST_VAR"] == "from-shell"


@needs_schemaorg
class TestADrawAsksForMoreThanAClassHas:
    """A pool is built on a floor and a draw asks for a number.

    `Thing` declares exactly three properties of its own and the pool admits
    three, so a four-slot draw that reached it raised instead of drawing a
    class that could answer. The seed decides which class a draw lands on, so
    the failure appears and disappears as the pool changes size.
    """

    def test_a_class_too_shallow_for_the_draw_is_not_drawn_from(self):
        from oold_llm_bench.playground.corpora import _deep_enough

        corpus = load_schemaorg()
        shallow = [cls for cls in corpus.describable if len(cls.own_slots) < 4]
        assert shallow, "the collection no longer holds a class this test is about"
        kept = {cls.name for cls in _deep_enough(corpus.describable, 4)}
        assert kept.isdisjoint({cls.name for cls in shallow})

    def test_every_generated_document_asks_for_what_its_class_can_give(self):
        corpus = load_schemaorg()
        for n_slots in (4, 6):
            tasks = schemaorg_tasks(corpus, count=12, seed=1, n_slots=n_slots)
            assert len(tasks) == 12
            for task in tasks:
                for instance in task.expected:
                    assert len(instance.fields) >= 1

    def test_a_sequence_draw_asks_the_same_question(self):
        corpus = load_schemaorg()
        tasks = sequence_tasks(corpus, count=2, seed=5, n_documents=3, n_slots=6)
        assert tasks


class TestReplayAnswersTheShapeItWasAsked:
    """The extract call names each planned id as a property of its own.

    An answer listing entities under one wrapper is filed under a key that
    shape does not have, so the call reads as having found nothing and the
    whole offline path reports an empty graph without failing.
    """

    def _run(self, orchestration):
        from oold_llm_bench.playground.corpora import load_schemaorg, schemaorg_tasks
        from oold_llm_bench.playground.replay import ReplayClient
        from oold_llm_bench.playground.session import Options, build_cell, run_once

        task = schemaorg_tasks(load_schemaorg(), count=1, seed=1)[0]
        cell = build_cell(task, Options(orchestration=orchestration, catalogue_size=None))
        return run_once(cell, ReplayClient(task)).result

    def test_the_keyed_extract_reports_the_entities(self):
        result = self._run("multi_step")
        assert len((result.payload or {}).get("entities") or []) == 2

    def test_it_reports_them_as_the_other_orchestrations_do(self):
        """Replay answers from the same truth whichever way it is asked, so a
        difference between the two is the shape and not the corpus."""
        keyed = self._run("multi_step")
        listed = self._run("segmented")
        assert len((keyed.payload or {}).get("entities") or []) == len((listed.payload or {}).get("entities") or [])

    def test_the_edges_survive_the_keyed_shape(self):
        """The key is the id, so a reference has something to point at and
        the answer that drops ids would drop every edge with them."""
        assert len(self._run("multi_step").links) == len(self._run("segmented").links) == 1


def finished_call(step: str):
    """One call the agent has recorded, in the shape its log records it."""
    from oold.agent.client import Call, TokenUsage

    return Call(step=step, model="a-model", usage=TokenUsage(), elapsed_s=0.0)


class SelectingAgent:
    """An agent with the one entry a run's call log is handed down through."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def _select(self, request, log, *, step="select", insist=False):
        self.asked.append(step)
        return {}, ""


@needs_schemaorg
class TestZenMode:
    """A view for a demo, and the condition it still runs under.

    Zen takes every control and every read-out off the screen and leaves the
    chat, the picture, Clear graph and the status line. What it must not take
    away is the widgets: `current_options`, `effective_options`, `extract` and
    `fold` read them as they stand rather than a stored copy, so a control
    dropped from the layout would be one the next submission can no longer
    read, and the same document would run differently in the two views.
    """

    @pytest.fixture
    def playground(self):
        pytest.importorskip("panel")
        pytest.importorskip("panelini")
        from oold_llm_bench.playground.app import Playground

        return Playground(load_schemaorg(), task_count=2)

    def test_a_session_starts_in_normal_mode(self, playground):
        """The default every other test in this file and the end-to-end ones
        are written against."""
        assert playground.zen_toggle.value is False
        assert playground.controls.visible is True
        assert playground.tabs.visible is True
        assert playground.condition_pane.visible is True

    def test_zen_hides_the_controls_the_read_outs_and_the_condition(self, playground):
        playground.zen_toggle.value = True
        assert playground.controls.visible is False
        assert playground.tabs.visible is False
        assert playground.condition_pane.visible is False

    def test_zen_keeps_the_chat_the_graph_clear_graph_and_the_status(self, playground):
        playground.zen_toggle.value = True
        kept = (playground.chat, playground.vis, playground.reset_button, playground.status_pane)
        assert all(part.visible for part in kept)

    def test_the_toggle_is_reachable_from_inside_zen(self, playground):
        """A demo that could not leave the mode would have to be reloaded."""
        playground.zen_toggle.value = True
        assert playground.zen_toggle.visible is True

    def test_the_toggle_round_trips(self, playground):
        playground.zen_toggle.value = True
        playground.zen_toggle.value = False
        assert playground.controls.visible is True
        assert playground.tabs.visible is True
        assert playground.condition_pane.visible is True

    def test_the_condition_is_the_same_one_in_both_views(self, playground):
        chosen = playground.current_options()
        playground.zen_toggle.value = True
        assert playground.current_options() == chosen
        assert playground.effective_options() == playground.effective_options()
        assert playground.chosen_sets() == (ALL_CLASSES,)

    def test_a_hidden_control_still_decides_what_runs(self, playground):
        """The point of hiding rather than removing, in one assertion."""
        playground.zen_toggle.value = True
        playground.auto_merge_toggle.value = False
        playground.fold(Outcome(cell=None, graph=build_graph(triples(("e1", "name", "x")))))
        assert playground.state.auto_merge_exact_match is False

    def test_a_read_out_hidden_with_the_tabs_is_still_written(self, playground):
        playground.zen_toggle.value = True
        playground.fold(Outcome(cell=None, graph=build_graph(triples(("e1", "name", "Alice")))))
        assert "name: Alice" in playground._documents_html()

    def test_a_session_can_be_built_in_zen_mode(self, playground):
        from oold_llm_bench.playground.app import Playground

        started = Playground(load_schemaorg(), task_count=2, zen=True)
        assert started.zen_toggle.value is True
        assert started.controls.visible is False
        assert started.tabs.visible is False


class TestWhatZenDefaultsTo:
    """The choices a hidden control carries, which nothing on screen states.

    Three of them differ from normal mode, and a wrong one here is wrong with
    no widget showing it. Pinned for that reason: the mode is a demonstration,
    and a demonstration that answers from a recording, never asks whether two
    entities are one, and runs an orchestration with no steps to report is not
    demonstrating the thing.
    """

    def _started(self, **kwargs):
        pytest.importorskip("panel")
        pytest.importorskip("panelini")
        from oold_llm_bench.playground.app import Playground

        return Playground(load_schemaorg(), task_count=2, **kwargs)

    def test_zen_calls_the_model(self):
        from oold_llm_bench.playground.app import PROVIDER, REPLAY

        assert self._started(zen=True).client_choice.value == PROVIDER
        assert self._started().client_choice.value == REPLAY

    def test_zen_asks_a_judge_and_normal_mode_does_not(self):
        from oold_llm_bench.playground.app import NO_JUDGE

        started = self._started(zen=True)
        assert started.judge_choice.value != NO_JUDGE
        assert started.judge_choice.value == started.options.model
        assert self._started().judge_choice.value == NO_JUDGE

    def test_the_judge_survives_into_the_condition(self):
        """`effective_options` drops a judge under replay, so the two have to
        be set together or the one on screen is not the one that ran."""
        started = self._started(zen=True)
        assert started.effective_options().judge_model == started.options.model

    def test_the_default_arm_can_express_a_relation(self):
        """The flat arm enumerates every property into one object, so an
        object-valued property has nowhere to put the object and a procedure
        and what it consumes came back as entities with no edges.

        The strict rung, because the hinted one lets an answer name a
        property no branch declares: a procedure came back carrying
        `material` and `item`, neither of which was offered to it."""
        from oold_llm_bench.runner.arms import UNION_STRICT_ARM

        assert self._started(zen=True).arm.value == UNION_STRICT_ARM
        assert self._started().arm.value != UNION_STRICT_ARM

    def test_zen_runs_the_model_that_asserts_edges(self):
        """Eleven models on one pasted recipe: four built the relation in
        under twelve seconds and the rest drew the ingredients with nothing
        joining them. A demonstration of graph construction has to draw a
        graph, and someone waits on it while it does."""
        from oold_llm_bench.playground.app import DEMO_MODEL

        assert self._started(zen=True).model.value == DEMO_MODEL
        assert self._started().model.value != DEMO_MODEL

    def test_a_question_is_asked_by_the_model_that_queries_best(self):
        """Extracting and querying are different jobs. On one graph and one
        question, gpt-5-mini answered in a single traversal and the model
        that extracts fastest reported no recipes where there were two."""
        from oold_llm_bench.playground.app import ASK_MODEL, DEMO_MODEL

        assert ASK_MODEL != DEMO_MODEL

    def test_the_asking_model_is_one_the_catalogue_declares(self):
        from oold_llm_bench.playground.app import ASK_MODEL
        from oold_llm_bench.playground.session import model_names

        assert ASK_MODEL in model_names()

    def test_the_demonstration_model_is_one_the_catalogue_declares(self):
        """Named as a string, so a typo is a run that dies at the first call
        rather than a picker with a value nothing can resolve."""
        from oold_llm_bench.playground.app import DEMO_MODEL
        from oold_llm_bench.playground.session import model_names

        assert DEMO_MODEL in model_names()

    def test_a_model_that_was_asked_for_is_not_replaced(self):
        """A caller naming the dataclass default is not distinguishable from
        one who named nothing, which is what `_declared` is for. So the case
        this pins is a model that differs from it."""
        from oold_llm_bench.playground.app import DEMO_MODEL
        from oold_llm_bench.playground.session import Options, model_names

        named = next(name for name in model_names() if name not in {Options().model, DEMO_MODEL})
        assert self._started(zen=True, options=Options(model=named)).model.value == named

    def test_the_union_arms_are_in_the_picker(self):
        """They are put in the registry by a call, not by an import, and the
        playground never made it."""
        from oold_llm_bench.playground.session import arm_names
        from oold_llm_bench.runner.arms import UNION_BLIND_ARM, UNION_ENFORCED_ARM

        offered = arm_names()
        assert UNION_ENFORCED_ARM in offered
        assert UNION_BLIND_ARM in offered

    def test_zen_runs_the_orchestration_whose_steps_the_status_names(self):
        from oold_llm_bench.playground.session import STEP_CALLS

        assert self._started(zen=True).orchestration.value in STEP_CALLS
        assert self._started().orchestration.value not in STEP_CALLS

    def test_an_orchestration_that_was_asked_for_is_not_replaced(self):
        from oold_llm_bench.playground.session import Options

        asked = Options(orchestration="single_shot")
        assert self._started(zen=True, options=asked).orchestration.value == "single_shot"

    def test_a_judge_that_was_asked_for_is_not_replaced(self):
        from oold_llm_bench.playground.session import Options, model_names

        named = next(name for name in model_names() if name != Options().model)
        started = self._started(zen=True, options=Options(judge_model=named))
        assert started.judge_choice.value == named

    def test_zen_offers_a_catalogue_that_can_be_described(self):
        """`all` is 906 classes. Described, that is near a million tokens,
        against a 200,000 ceiling, and zen hides the picker that would fix
        it."""
        from oold_llm_bench.playground.app import ALL_CLASSES, DEMO_SETS

        started = self._started(zen=True)
        assert started.chosen_sets() == DEMO_SETS
        assert self._started().chosen_sets() == (ALL_CLASSES,)

    def test_a_catalogue_that_was_asked_for_is_not_replaced(self):
        from oold_llm_bench.playground.session import Options

        started = self._started(zen=True, options=Options(catalogue_set=("Person",)))
        assert started.chosen_sets() == ("Person",)

    def test_the_demonstration_catalogue_is_small_enough_to_describe(self):
        from oold_llm_bench.playground.app import DESCRIBABLE_CLASSES

        started = self._started(zen=True)
        task = started._task_for("Andrea works at ExampleCorp in Freiburg.")
        assert started.effective_options(task).describe_catalogue is True
        assert started._offered_count(started.effective_options(task), task) <= DESCRIBABLE_CLASSES


class TestACatalogueTooLargeToDescribe:
    """The combination that cannot be sent, in either view.

    A paste is never trimmed, and the default set is every class. Described,
    that is a request no provider takes. Until the client defaulted to replay
    nothing ever sent it, so the pair sat there answering from a recording.
    """

    def _started(self, **kwargs):
        pytest.importorskip("panel")
        pytest.importorskip("panelini")
        from oold_llm_bench.playground.app import Playground

        return Playground(load_schemaorg(), task_count=2, **kwargs)

    def test_describing_is_dropped_where_the_catalogue_is_the_whole_collection(self):
        started = self._started()
        task = started._task_for("Andrea works at ExampleCorp.")
        assert started.current_options().describe_catalogue is True
        assert started.effective_options(task).describe_catalogue is False

    def test_the_classes_are_still_all_offered(self):
        """Listed rather than described: a pasted document may be about any
        of them, so dropping classes would be the worse trade."""
        started = self._started()
        task = started._task_for("Andrea works at ExampleCorp.")
        assert started.effective_options(task).catalogue_set == (ALL_CLASSES,)
        assert len(task.catalogue or ()) > 100

    def test_a_catalogue_small_enough_is_still_described(self):
        from oold_llm_bench.playground.session import Options

        started = self._started(options=Options(catalogue_set=("Person", "Product")))
        task = started._task_for("Andrea bought a kettle.")
        assert started.effective_options(task).describe_catalogue is True


class TestZenFromTheUrl:
    """`?zen=1` on the address, read where `pn.serve` builds the session."""

    @pytest.fixture
    def located(self, monkeypatch):
        pytest.importorskip("panel")
        import panel as pn
        from panel.io.location import Location

        def place(search: str) -> None:
            monkeypatch.setattr(pn.state, "_location", Location(search=search))

        return place

    def test_no_session_leaves_the_default_standing(self):
        pytest.importorskip("panel")
        from oold_llm_bench.playground.app import zen_requested

        assert zen_requested() is False
        assert zen_requested(True) is True

    def test_the_parameter_turns_it_on(self, located):
        from oold_llm_bench.playground.app import zen_requested

        located("?zen=1")
        assert zen_requested() is True

    def test_the_parameter_turns_it_off_again(self, located):
        """A server started for a demo is still opened to set a condition up."""
        from oold_llm_bench.playground.app import zen_requested

        located("?zen=0")
        assert zen_requested(True) is False
        located("?zen=false")
        assert zen_requested(True) is False

    def test_another_parameter_decides_nothing(self, located):
        from oold_llm_bench.playground.app import zen_requested

        located("?task=wds-1")
        assert zen_requested() is False
        assert zen_requested(True) is True


class TestTheStepARunIsOn:
    """The status line under an orchestration that calls more than once.

    The step names are the agent's own, read off the call log the run writes
    into. The log records a call when it returns, so the step being run is the
    first one the log holds nothing for; reading it the other way round names
    the step that has just finished while the next one is already waiting on a
    model.
    """

    def test_nothing_is_named_before_a_run(self):
        from oold_llm_bench.playground.session import RunProgress

        assert RunProgress().step() == ""

    def test_an_orchestration_with_no_declared_steps_names_none(self):
        from oold_llm_bench.playground.session import RunProgress

        progress = RunProgress()
        progress.watch("segmented", SelectingAgent())
        assert progress.step() == ""

    def test_an_agent_the_log_cannot_be_caught_at_names_none(self):
        """A renamed entry costs the status line and never the run."""
        from oold_llm_bench.playground.session import RunProgress

        progress = RunProgress()
        progress.watch("multi_step", object())
        assert progress.step() == ""

    def test_the_first_step_is_named_before_a_call_has_landed(self):
        from oold_llm_bench.playground.session import RunProgress

        progress = RunProgress()
        progress.watch("multi_step", SelectingAgent())
        assert progress.step() == "detect"

    def test_the_step_moves_on_as_each_one_reports(self):
        from oold.agent.client import CallLog

        from oold_llm_bench.playground.session import RunProgress

        progress, agent, log = RunProgress(), SelectingAgent(), CallLog()
        progress.watch("multi_step", agent)
        agent._select("request", log, step="detect")
        assert agent.asked == ["detect"], "the observed entry no longer reaches the agent's own"
        assert progress.step() == "detect"

        log.append(finished_call("detect"))
        assert progress.step() == "properties"
        log.append(finished_call("properties"))
        log.append(finished_call("properties"))
        assert progress.step() == "extract"
        log.append(finished_call("extract"))
        assert progress.step() == "extract"

    @needs_schemaorg
    def test_it_reads_the_log_the_run_is_writing_into(self):
        """The same object the result carries, caught while the run holds it."""
        from oold_llm_bench.playground.replay import ReplayClient
        from oold_llm_bench.playground.session import STEP_CALLS, RunProgress

        task = schemaorg_tasks(load_schemaorg(), count=1, seed=1)[0]
        cell = build_cell(task, Options(orchestration="multi_step", catalogue_size=None))
        progress = RunProgress()
        outcome = run_once(cell, ReplayClient(task), progress=progress)

        assert outcome.error is None
        assert progress._log is outcome.result.calls
        assert progress.steps == STEP_CALLS["multi_step"]
        assert {call.step for call in outcome.result.calls} == set(STEP_CALLS["multi_step"])

    @needs_schemaorg
    def test_the_status_line_carries_the_step_beside_the_status(self):
        pytest.importorskip("panel")
        pytest.importorskip("panelini")
        from oold_llm_bench.playground.app import Playground

        playground = Playground(load_schemaorg(), task_count=2)
        assert 'data-step=""' in playground._status_html("running", "")
        published = playground._status_html("running", "", "properties")
        assert 'data-status="running"' in published
        assert 'data-step="properties"' in published
        assert "running properties" in published


class TestThePlainForm:
    """One answer in the words of someone being shown it.

    The technical line is written for a reader holding two answers side by
    side, which is what every count in it is for: dangling edges, self-loops
    and isolated entities each say how this answer went wrong against another
    one. A demonstration has no other answer, and the identifiers in front of
    the picture are then read by nobody.
    """

    def test_things_and_relations_are_counted_in_one_sentence(self):
        assert plain_summary({"entities": 5, "links": 2}) == "Found 5 things and 2 relations between them."

    def test_one_of_either_is_singular(self):
        assert plain_summary({"entities": 1, "links": 0}) == "Found 1 thing."
        assert plain_summary({"entities": 2, "links": 1}) == "Found 2 things and 1 relation between them."

    def test_no_relation_is_stated_rather_than_left_out(self):
        """Dots with no lines between them is the finding the demonstration
        arm exists to avoid, and silence about relations reads as an omission
        rather than as a result."""
        assert plain_summary({"entities": 4, "links": 0}) == "Found 4 things, and no relation between them."

    def test_an_answer_that_drew_nothing_is_a_sentence_and_not_a_zero(self):
        assert plain_summary({}) == PLAIN_NOTHING
        assert plain_summary({"entities": 0, "links": 0}) == PLAIN_NOTHING

    def test_what_only_a_comparison_reads_is_dropped(self):
        said = plain_summary({"entities": 2, "links": 1, "dangling": 3, "self_loops": 4, "isolated": 5})
        assert said == "Found 2 things and 1 relation between them."

    def test_one_vocabulary_across_the_two_views(self):
        """Things and relations are the plain names for entities and links,
        and the plain form uses the technical word for neither."""
        said = plain_summary({"entities": 2, "links": 1})
        assert "entities" not in said
        assert "links" not in said

    def test_an_identity_left_open_is_one_sentence_naming_no_vocabulary(self):
        said = plain_identity(1)
        assert said == "One pair may be the same thing reported twice, which is left for you to decide."
        assert "closeMatch" not in said

    def test_several_pairs_are_counted(self):
        assert plain_identity(3).startswith("3 pairs may each be")

    def test_nothing_left_open_says_nothing(self):
        assert plain_identity(0) == ""


class ScriptedClient:
    """A client whose replies are written down, one per call, in order.

    Exhausting the script is a failure rather than a default reply: a loop
    that called once more than the test expected would otherwise be reported
    as the test passing.
    """

    model = "scripted"

    def __init__(self, *replies: dict) -> None:
        self.replies = list(replies)
        self.sent: list[list] = []

    def invoke(self, messages, *, response_format=None, strict=False):
        from oold.agent.client import ChatResponse

        self.sent.append(list(messages))
        assert self.replies, f"the loop called {len(self.sent)} times and the script holds fewer"
        return ChatResponse(text=json.dumps(self.replies.pop(0), ensure_ascii=False))


PERSON_QUERY = "SELECT ?label WHERE { ?s a schema:Person ; rdfs:label ?label }"


@pytest.fixture(scope="class")
def session():
    """One Playground per test class, reset before each test rather than rebuilt.

    A Playground generates its task selector out of the schema collection,
    which is most of a minute, and a class of twenty tests that each build one
    spends that twenty times over for a widget none of them reads. What a test
    does need back is the graph, the outcome and the controls, which the
    ``playground`` fixture of each class puts back.
    """
    pytest.importorskip("panel")
    pytest.importorskip("panelini")
    from oold_llm_bench.playground.app import Playground

    return Playground(load_schemaorg(), task_count=2)


@pytest.fixture(scope="module")
def answered():
    """One segmented replay run: two entities, the edge between them, no error."""
    task = linked_task()
    options = Options(orchestration="segmented", model="gpt-5-mini")
    return run_once(build_cell(task, options), ReplayClient(task))


@needs_schemaorg
class TestAskingTheGraph:
    """The second chat, which reads back what the first one drew.

    The loop itself is tested in ``tests/test_playground_ask.py``, against a
    scripted client and no interface. What is tested here is the wiring: the
    client the session builds, the condition the last answer ran under, what
    reaches the chat, and that a question is a question and not an edit.
    """

    @pytest.fixture
    def playground(self, session):
        """The session in the state a new one would be in."""
        from oold_llm_bench.playground.app import PROVIDER

        session.state.clear()
        session.outcome = None
        session.call_log.clear()
        session.ask_chat.clear()
        session.asked.clear()
        session.zen_toggle.value = False
        session.client_choice.value = PROVIDER
        return session

    def scripted(self, playground, *replies: dict) -> ScriptedClient:
        client = ScriptedClient(*replies)
        playground.client_for = lambda *args: client
        return client

    def drawn(self, playground) -> None:
        """Two entities and the edge between them, folded in as a turn would."""
        answer = named_answer(
            ("e1", "Person", "Andrea"),
            ("e2", "Organization", "ExampleCorp"),
            link=("e1", "worksFor", "e2"),
        )
        playground.fold(Outcome(cell=None, graph=build_graph(answer)))

    def asked(self, playground, question: str = "Who is in the graph?") -> str:
        return asyncio.run(playground._on_question(question, "You", None)).object

    def test_the_client_is_built_for_the_asking_model(self, playground):
        """Not for the one that extracted. A session whose runs are on one
        model asks on another, and the only thing on screen saying so is the
        answer being right."""
        from oold_llm_bench.playground.app import ASK_MODEL

        seen: list[str] = []

        def watching(cell, task, choice):
            seen.append(cell.model.model)
            return ScriptedClient({"action": "answer", "sparql": "", "answer": "none"})

        playground.client_for = watching
        self.drawn(playground)
        self.asked(playground)
        assert seen == [ASK_MODEL]

    def test_the_catalogue_still_comes_from_the_run_and_not_from_the_asker(self, playground):
        """Two cells on purpose: the client is the asking model's, what the
        question may name is what the extraction was offered."""
        from oold_llm_bench.playground.app import ASK_MODEL

        held: list[str] = []
        playground.client_for = lambda cell, task, choice: (
            held.append(cell.model.model) or ScriptedClient({"action": "answer", "sparql": "", "answer": "none"})
        )
        self.drawn(playground)
        self.asked(playground)
        assert held == [ASK_MODEL]
        assert playground.current_options().model != ASK_MODEL

    def test_the_question_chat_is_a_tab_beside_the_document_chat(self, playground):
        assert list(playground.chats) == [playground.chat, playground.ask_chat]
        assert playground.chats._names == ["Document", "Ask the graph"]
        assert "pg-ask" in playground.chats.css_classes

    def test_the_chats_stay_in_zen_where_the_read_outs_do_not(self, playground):
        """The one read-out a demonstration keeps. What the nine tabs answer
        is how this answer compares with another one; a question put to the
        graph is about this one."""
        playground.zen_toggle.value = True
        assert playground.chats.visible is True
        assert playground.ask_chat.visible is True
        assert playground.tabs.visible is False

    def test_asking_before_anything_is_drawn_says_there_is_nothing_to_query(self, playground):
        """A call spent to discover an empty graph is a call spent on
        nothing, and the reader is owed the sentence instead."""
        client = self.scripted(playground)
        assert "nothing to query" in self.asked(playground)
        assert client.sent == []

    def test_a_question_is_answered_out_of_the_rows_a_query_returned(self, playground):
        client = self.scripted(
            playground,
            {"action": "query", "sparql": PERSON_QUERY, "answer": ""},
            {"action": "answer", "sparql": "", "answer": "Andrea, who works for ExampleCorp."},
        )
        self.drawn(playground)
        assert self.asked(playground) == "Andrea, who works for ExampleCorp."
        assert len(client.sent) == 2

    def test_every_query_is_shown_as_its_own_message(self, playground):
        """The rows are what says the answer came from the graph rather than
        from what the model knows about the subject."""
        self.scripted(
            playground,
            {"action": "query", "sparql": PERSON_QUERY, "answer": ""},
            {"action": "answer", "sparql": "", "answer": "Andrea."},
        )
        self.drawn(playground)
        self.asked(playground)
        shown = [message.object for message in playground.ask_chat.objects]
        assert len(shown) == 1
        assert "```sparql" in shown[0]
        assert "| Andrea |" in shown[0]

    def test_a_question_leaves_the_graph_as_it_was(self, playground):
        """A node minted for a query would put the reader's own search into
        the picture they are searching."""
        self.scripted(
            playground,
            {"action": "query", "sparql": PERSON_QUERY, "answer": ""},
            {"action": "answer", "sparql": "", "answer": "Andrea."},
        )
        self.drawn(playground)
        before = playground.state.describe()
        self.asked(playground)
        assert playground.state.describe() == before

    def test_where_no_answer_was_reached_the_stop_and_the_reason_are_shown(self, playground):
        self.scripted(playground, {"action": "answer", "sparql": "", "answer": ""})
        self.drawn(playground)
        said = self.asked(playground)
        assert UNREADABLE in said
        assert "carried no answer" in said

    def test_a_provider_failure_is_a_message_and_not_a_traceback(self, playground):
        class Raising:
            model = "raising"

            def invoke(self, messages, *, response_format=None, strict=False) -> Never:
                raise RuntimeError("no route to host")

        playground.client_for = lambda *args: Raising()
        self.drawn(playground)
        said = self.asked(playground)
        assert CLIENT_FAILED in said
        assert "no route to host" in said

    def test_a_client_that_cannot_be_built_is_reported_the_same_way(self, playground):
        """Missing credentials raises where the client is built, which is
        outside the loop that promises not to raise."""

        def refuse(*args) -> Never:
            raise RuntimeError("no credentials")

        playground.client_for = refuse
        self.drawn(playground)
        said = self.asked(playground)
        assert CLIENT_FAILED in said
        assert "no credentials" in said

    def test_offline_replay_is_refused_rather_than_asked(self, playground):
        """`ReplayClient` reads a prompt for which extraction step it is and
        answers that step from the expectation. Handed the action shape a
        question is asked under it matches none of them and returns an object
        with no action in it, which reports as a model that answered badly."""
        from oold_llm_bench.playground.app import REPLAY

        client = self.scripted(playground)
        self.drawn(playground)
        playground.client_choice.value = REPLAY
        said = self.asked(playground)
        assert "Offline replay" in said
        assert client.sent == []

    def test_the_question_is_told_the_catalogue_the_extraction_was_offered(self, playground):
        """The condition that produced the graph and not the one the widgets
        hold: a control moved since the run describes a run nobody made."""
        task = linked_task()
        outcome = run_once(build_cell(task, Options(orchestration="segmented", model="gpt-5-mini")), ReplayClient(task))
        client = self.scripted(playground, {"action": "answer", "sparql": "", "answer": "ok"})
        playground.apply(outcome)
        self.asked(playground)
        system = client.sent[0][0].content
        assert "the extraction was offered" in system
        # As a declaration and not as the extraction's prose: the model is
        # writing a query, so what it needs is the name the store matches and
        # what that name reaches.
        assert "schema:Organization a rdfs:Class" in system

    def test_nothing_having_run_leaves_the_catalogue_out_rather_than_guessing(self, playground):
        client = self.scripted(playground, {"action": "answer", "sparql": "", "answer": "ok"})
        self.drawn(playground)
        self.asked(playground)
        assert "the extraction was offered" not in client.sent[0][0].content

    def test_the_graph_answers_a_query_in_schema_orgs_own_spelling(self, playground):
        """The session hands the projection the collection's own vocabulary.

        `worksFor` is held as `works_for`, so the term minted from the key was
        `https://schema.org/works_for`, which schema.org does not have. A
        correct query bound nothing and raised nothing.
        """
        from oold_llm_bench.playground.ask import project, sparql_query

        self.drawn(playground)
        graph = project(playground.state, playground.vocabulary)
        found = sparql_query(graph, "SELECT ?t WHERE { ?s schema:worksFor ?t }")
        assert found.error is None
        assert len(found.rows) == 1
        assert sparql_query(graph, "SELECT ?t WHERE { ?s schema:works_for ?t }").rows == ()

    def test_the_vocabulary_is_the_collection_the_session_was_built_with(self, playground):
        assert playground.vocabulary["required_quantity"] == "requiredQuantity"
        assert playground.vocabulary["unit_text"] == "unitText"

    def test_the_edge_on_screen_is_spelled_the_way_the_question_is(self, playground):
        """One map for both. A reader who asks about `worksFor` is asking
        about the line they can see, which they cannot be if the picture draws
        the key and the query takes the name."""
        assert playground.state.vocabulary is playground.vocabulary
        answer = named_answer(
            ("e1", "Person", "Andrea"),
            ("e2", "Organization", "ExampleCorp"),
            link=("e1", "worksFor", "e2"),
        )
        diff = playground.fold(Outcome(cell=None, graph=build_graph(answer)))
        assert [a["label"] for a in diff.actions if a["action"] == "addEdge"] == ["worksFor"]

    def test_a_follow_up_is_asked_in_the_context_of_the_question_before_it(self, playground):
        """ "And what does she do?" names nobody. It is answerable because the
        question before it is in front of the model, with the rows that
        question was answered out of."""
        client = self.scripted(
            playground,
            {"action": "query", "sparql": PERSON_QUERY, "answer": ""},
            {"action": "answer", "sparql": "", "answer": "Andrea."},
            {"action": "answer", "sparql": "", "answer": "She works for ExampleCorp."},
        )
        self.drawn(playground)
        self.asked(playground, "Who is in the graph?")
        self.asked(playground, "And what does she do?")
        follow_up = client.sent[2]
        assert [message.role for message in follow_up] == ["system", "user", "assistant", "user", "assistant", "user"]
        assert follow_up[1].content == "Who is in the graph?"
        assert "Andrea" in follow_up[3].content
        assert follow_up[-1].content == "And what does she do?"

    def test_the_two_chats_are_two_conversations(self, playground):
        """One graph, two conversations about it. A document is not an answer
        to a question, and an answer is not a document to extract from."""
        playground.chat.send("The entry is an image file named Harbour At Dusk.", user="You", respond=False)
        documents = len(playground.chat.objects)
        client = self.scripted(playground, {"action": "answer", "sparql": "", "answer": "ok"})
        self.drawn(playground)
        self.asked(playground)
        assert "Harbour At Dusk" not in "".join(message.content for message in client.sent[0])
        assert len(playground.chat.objects) == documents

    def test_clearing_the_graph_clears_the_questions(self, playground):
        """The history holds rows out of a graph that no longer exists, and a
        follow-up answered in the context of entities nothing still shows
        would be answering about the previous document."""
        self.scripted(playground, {"action": "answer", "sparql": "", "answer": "Andrea."})
        self.drawn(playground)
        self.asked(playground)
        assert [one.question for one in playground.asked] == ["Who is in the graph?"]

        playground._on_reset(None)
        assert playground.asked == []
        client = self.scripted(playground, {"action": "answer", "sparql": "", "answer": "Nobody."})
        self.drawn(playground)
        self.asked(playground, "Who is in the graph now?")
        assert [message.role for message in client.sent[0]] == ["system", "user"]

    def test_a_question_nobody_could_ask_is_not_in_the_conversation(self, playground):
        """A client that would not build never reached the graph, so there is
        no exchange to answer the next question in the context of."""

        def refuse(*args) -> Never:
            raise RuntimeError("no credentials")

        playground.client_for = refuse
        self.drawn(playground)
        self.asked(playground)
        assert playground.asked == []


@needs_schemaorg
class TestWhatTheChatSaysAboutAnAnswer:
    """Two views of one answer, each answering the question its view asks.

    Normal mode is pinned here as much as zen is. The way a second rendering
    of one outcome goes wrong is by quietly becoming the first one.
    """

    @pytest.fixture
    def playground(self, session):
        """The session in the state a new one would be in."""
        session.state.clear()
        session.outcome = None
        session.zen_toggle.value = False
        return session

    def test_normal_mode_names_the_arm_the_model_and_every_count(self, playground, answered):
        said = playground._message_for(answered).object
        assert answered.cell.condition.key in said
        assert answered.cell.model.model in said
        assert answered.summary() in said
        assert "Shortlist pooled over the fill calls" in said

    def test_zen_says_what_was_found_and_nothing_else(self, playground, answered):
        playground.zen_toggle.value = True
        assert playground._message_for(answered).object == "Found 2 things and 1 relation between them."

    def test_zen_drops_the_arm_the_condition_and_the_model(self, playground, answered):
        playground.zen_toggle.value = True
        said = playground._message_for(answered).object
        for named in (answered.cell.condition.key, answered.cell.model.model, answered.cell.condition.arm):
            assert named not in said

    def test_an_identity_left_open_survives_into_the_plain_form(self, playground, answered):
        """The one thing in the picture that is still a question, and the
        person looking at it is who it waits for."""
        from oold_llm_bench.playground.graph import Diff

        decision = Decision(left="e1", right="e3", outcome=CLOSE_MATCH, route="judge", evidence="both named Andrea")
        playground.zen_toggle.value = True
        said = playground._message_for(answered, Diff(decisions=[decision])).object
        assert "One pair may be the same thing reported twice" in said
        assert "closeMatch" not in said

    def test_a_merge_already_decided_is_not_in_the_plain_form(self, playground, answered):
        """Nothing is asked of the reader by a decision already made."""
        from oold_llm_bench.playground.graph import Diff

        decision = Decision(left="e1", right="e3", outcome=EXACT_MATCH, route="agreement", evidence="same name")
        playground.zen_toggle.value = True
        said = playground._message_for(answered, Diff(decisions=[decision])).object
        assert "Merged" not in said
        assert said == "Found 2 things and 1 relation between them."

    def test_a_failure_is_shown_in_full_in_both_views(self, playground):
        failed = Outcome(cell=None, error="RuntimeError: no route to host")
        assert "no route to host" in playground._message_for(failed).object
        playground.zen_toggle.value = True
        assert "no route to host" in playground._message_for(failed).object

    def test_the_status_line_counts_the_way_the_chat_beside_it_counts(self, playground, answered):
        """The status line is the one read-out zen keeps, so it sits under a
        chat saying things and relations. Two names for one picture, one of
        them unexplained, is what this rules out."""
        playground.zen_toggle.value = True
        playground.outcome = answered
        playground.render(None)
        assert "2 things and 1 relation" in playground.status_pane.object
        assert "entities" not in playground.status_pane.object

    def test_normal_mode_keeps_the_technical_line_under_the_graph(self, playground, answered):
        playground.outcome = answered
        playground.render(None)
        assert html.escape(answered.summary()) in playground.status_pane.object

    def test_a_failed_run_keeps_its_error_under_the_graph_in_both_views(self, playground):
        failed = Outcome(cell=None, error="RuntimeError: no route to host")
        playground.zen_toggle.value = True
        playground.outcome = failed
        playground.render(None)
        assert "no route to host" in playground.status_pane.object


@needs_schemaorg
class TestWhatEverySessionIsHandedRatherThanBuilding:
    """Two browser tabs, one draw.

    A Panel server builds one Playground per session, and what that
    constructor did was generate the twelve documents of the task selector,
    38 seconds, and the catalogue shape behind the condition pane, six more.
    Three consecutive requests for the first page measured 42.2, 41.4 and 42.7
    seconds, which is the same work three times.

    What may be shared is what nothing writes to: a task record is frozen and
    a draw is a function of the collection and the seed. The graph, the
    widgets and the question history are the session's own and are checked
    here to have stayed that way.
    """

    @pytest.fixture(scope="class")
    def library(self):
        from oold_llm_bench.playground.corpora import TaskLibrary

        return TaskLibrary(load_schemaorg(), count=2)

    CATALOGUES = ((DEMO_CLASSES,), ("Person",), ("Organization",), ("Person", "Organization"))
    """Four choices of catalogue, none of them `all`.

    `all` is 906 classes and six seconds of shape, which is the cost these
    tests are about and not a cost they need to pay four times over.
    """

    def test_a_corpus_is_drawn_once_and_kept(self, library):
        """Identity and not equality: a second draw would be equal records
        and would have cost the 38 seconds this exists to spend once."""
        assert library.tasks("schemaorg")[0] is library.tasks("schemaorg")[0]

    def test_the_list_a_session_is_handed_is_its_own(self, library):
        """The records are frozen and the list holding them is not, so a
        session that sorted or trimmed it would edit what every other session
        reads."""
        handed = library.tasks("schemaorg")
        handed.clear()
        assert len(library.tasks("schemaorg")) == 2

    def test_warming_draws_before_a_session_asks(self, library):
        warmed = library.warm()
        assert warmed is library
        assert [task.id for task in library.tasks("schemaorg")] == [f"pg-schemaorg-{seed}" for seed in (1, 2)]

    def test_two_sessions_share_the_draw_and_nothing_else(self, library):
        from oold_llm_bench.playground.app import Playground

        pytest.importorskip("panel")
        pytest.importorskip("panelini")
        # The demonstration set and not `all`, which is 906 classes and six
        # seconds of catalogue shape for a test that is about neither.
        options = Options(catalogue_set=(DEMO_CLASSES,))
        first = Playground(library.corpus, library=library, options=options)
        second = Playground(library.corpus, library=library, options=options)
        assert first.tasks[0] is second.tasks[0]
        assert first.tasks is not second.tasks
        assert first.state is not second.state
        assert first.asked is not second.asked
        first.state.update(build_graph(named_answer(("e1", "Person", "Andrea"))))
        assert second.state.nodes == {}

    def test_a_session_takes_the_count_from_the_library_it_was_handed(self, library):
        """One number in two places is two numbers. A shared library has
        already drawn the list, so a session asking for a different length
        would be asking for one nothing is going to build."""
        from oold_llm_bench.playground.app import Playground

        pytest.importorskip("panel")
        pytest.importorskip("panelini")
        session = Playground(
            library.corpus, library=library, task_count=7, options=Options(catalogue_set=(DEMO_CLASSES,))
        )
        assert session.task_count == 2
        assert len(session.tasks) == 2

    def test_a_pasted_document_is_the_record_the_uncached_path_builds(self, library):
        """The split into a kept shape and a swapped document is an
        optimisation and may not be a second answer."""
        chosen = self.CATALOGUES[0]
        through = library.paste("Andrea works at ExampleCorp", catalogue_set=chosen)
        direct = paste_task(library.corpus, "Andrea works at ExampleCorp", catalogue_set=chosen)
        assert through.model_dump_json() == direct.model_dump_json()

    def test_the_catalogue_shape_is_kept_and_the_document_is_not(self, library):
        """The shape is a function of the offered classes, so typing into the
        box is not what makes it expensive and is not part of the key."""
        first = library.paste("Andrea works at ExampleCorp", catalogue_set=self.CATALOGUES[0])
        second = library.paste("Something else entirely", catalogue_set=self.CATALOGUES[0])
        assert first.answer_schema is second.answer_schema
        assert second.document == "Something else entirely"
        assert second.corpus.content_hash != first.corpus.content_hash

    def test_two_choices_of_catalogue_are_two_shapes(self, library):
        demo = library.paste("x", catalogue_set=self.CATALOGUES[0])
        people = library.paste("x", catalogue_set=self.CATALOGUES[1])
        assert demo.catalogue != people.catalogue
        assert demo.answer_schema is not people.answer_schema

    def test_the_same_sets_in_either_order_are_one_shape(self, library):
        """`_catalogue_for` unions them sorted, so the two spellings offer the
        same classes and holding two shapes for them would hold one twice."""
        first = library.paste("x", catalogue_set=("Person", "Organization"))
        second = library.paste("x", catalogue_set=("Organization", "Person"))
        assert first.answer_schema is second.answer_schema

    def test_only_the_last_few_catalogue_shapes_are_kept(self, library):
        """The shape over all 906 classes measured 35 MB held, so keeping
        every combination a long session ticked through would be a leak."""
        from oold_llm_bench.playground.corpora import PASTE_SHAPES

        chosen = self.CATALOGUES[: PASTE_SHAPES + 1]
        assert len(chosen) == PASTE_SHAPES + 1
        oldest = library.paste("x", catalogue_set=chosen[0])
        for names in chosen:
            library.paste("x", catalogue_set=names)
        assert library.paste("x", catalogue_set=chosen[0]).answer_schema is not oldest.answer_schema
        assert (
            library.paste("x", catalogue_set=chosen[-1]).answer_schema
            is library.paste("y", catalogue_set=chosen[-1]).answer_schema
        )
