"""Asking the graph, without a provider and without an interface.

The projection half runs anywhere: a graph of a known shape goes in, rows
come out, and nothing between them needs a model. The loop half needs the
agent package only for the message and reply types, which is what the tests
there skip on, and never a network: the client is scripted, so what is being
tested is the loop's own decisions and not a model's.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from oold_llm_bench.corpus.schemaorg import Kind, Link, Nested, SchemaClass, Slot
from oold_llm_bench.grading.triples import Reference, TripleSet, make_triple
from oold_llm_bench.playground.ask import (
    ACTION_SCHEMA,
    ANSWERED,
    CLIENT_FAILED,
    MAX_HISTORY,
    PREFIXES,
    REPEATED,
    ROUND_LIMIT,
    UNREADABLE,
    Asked,
    Round,
    ask,
    build_messages,
    project,
    sparql_query,
)
from oold_llm_bench.playground.corpora import declared_properties
from oold_llm_bench.playground.graph import Edge, GraphState, build_graph
from oold_llm_bench.playground.identity import CLOSE_MATCH


class FakeLink:
    """One edge, in the shape the agent records it and nothing more."""

    def __init__(self, source: str, prop: str, target: str) -> None:
        self.source = source
        self.prop = prop
        self.target = target


def answer() -> TripleSet:
    """Two entities, one edge between them, and two literals on each."""
    return TripleSet(
        triples=frozenset({
            make_triple("e1", "name", "Andrea"),
            make_triple("e1", "jobTitle", "Curator"),
            make_triple("e1", "worksFor", Reference(key="e2")),
            make_triple("e2", "name", "ExampleCorp"),
            make_triple("e2", "address", "Rhoder Mickvale"),
        }),
        classes={"e1": "Person", "e2": "Organization"},
        provenance={},
    )


def drawn(**kwargs) -> GraphState:
    """The known answer folded into a session graph, ids and all."""
    state = GraphState()
    state.update(build_graph(answer(), **kwargs))
    return state


def rows_of(state: GraphState, query: str, *, vocabulary=None, **kwargs) -> list[dict[str, str]]:
    found = sparql_query(project(state, vocabulary), query, **kwargs)
    assert found.error is None, found.error
    return list(found.rows)


def node_id(state: GraphState, label: str) -> str:
    return next(node.id for node in state.nodes.values() if node.label == label)


class TestProjection:
    """A graph nothing can be asked about, as one that can."""

    def test_an_entity_is_a_subject_typed_by_the_class_it_claimed(self):
        state = drawn()
        assert rows_of(state, "SELECT ?label WHERE { ?s a schema:Person ; rdfs:label ?label }") == [{"label": "Andrea"}]

    def test_the_subject_is_the_id_the_session_handed_out(self):
        state = drawn()
        found = rows_of(state, 'SELECT ?s WHERE { ?s schema:name "ExampleCorp" }')
        assert found == [{"s": f"urn:oold:{node_id(state, 'ExampleCorp')}"}]

    def test_a_value_is_a_plain_literal_under_the_spelling_triples_key_it(self):
        """With no vocabulary to read the declared name out of, the key is it.

        The fallback and not the intent: a projection handed what the schema
        declares mints `schema:jobTitle`, which is what
        `TestTheNameAPropertyIsProjectedUnder` holds it to.
        """
        state = drawn()
        assert rows_of(state, "SELECT ?title WHERE { ?s schema:job_title ?title }") == [{"title": "Curator"}]
        assert rows_of(state, "SELECT ?title WHERE { ?s schema:jobTitle ?title }") == []

    def test_an_edge_is_an_object_property_between_two_nodes(self):
        state = drawn()
        found = rows_of(
            state,
            "SELECT ?from ?to WHERE { ?f schema:works_for ?t . ?f rdfs:label ?from . ?t rdfs:label ?to }",
        )
        assert found == [{"from": "Andrea", "to": "ExampleCorp"}]

    def test_the_object_of_an_edge_is_the_other_node_and_not_a_string(self):
        state = drawn()
        assert rows_of(state, "SELECT ?t WHERE { ?f schema:works_for ?t . FILTER(isIRI(?t)) }") == [
            {"t": f"urn:oold:{node_id(state, 'ExampleCorp')}"}
        ]

    def test_a_class_node_and_a_literal_node_are_not_projected_beside_the_entity(self):
        """Both restate what the entity already carries.

        Drawn, they are a checkbox in the interface. Projected, a reader
        asking how many entities the graph holds would get a different number
        depending on which boxes were ticked.
        """
        state = drawn(show_classes=True, show_literals=True)
        drawn_nodes = {f"urn:oold:{node_id(state, 'Andrea')}", f"urn:oold:{node_id(state, 'ExampleCorp')}"}
        assert {row["s"] for row in rows_of(state, 'SELECT ?s WHERE { ?s oold:kind "entity" }')} == drawn_nodes
        assert {row["s"] for row in rows_of(state, "SELECT DISTINCT ?s WHERE { ?s ?p ?o }")} == drawn_nodes
        assert rows_of(state, "SELECT ?s WHERE { ?s a schema:Person }") == [
            {"s": f"urn:oold:{node_id(state, 'Andrea')}"}
        ]

    def test_an_entity_a_link_named_and_nothing_reported_is_marked_missing(self):
        state = drawn(links=[FakeLink("e1", "publisherImprint", "e3")])
        assert rows_of(state, 'SELECT ?label WHERE { ?s oold:kind "missing" ; rdfs:label ?label }') == [{"label": "e3"}]
        assert rows_of(state, "SELECT ?t WHERE { ?s schema:publisher_imprint ?t }") == [{"t": "urn:oold:e3"}]

    def test_the_mention_is_an_alternative_label_and_not_a_stated_value(self):
        """What the document called the thing is not a property it states.

        `_data_of` keeps the two apart for that reason, and a query counting
        what was extracted would count the mention if it were filed under
        schema.org.
        """
        state = drawn(mentions={"e1": "the curator"})
        assert rows_of(state, "SELECT ?alt WHERE { ?s skos:altLabel ?alt }") == [{"alt": "the curator"}]
        assert rows_of(state, "SELECT ?m WHERE { ?s schema:mention ?m }") == []

    def test_a_deferred_identity_is_projected_as_the_relation_it_is_drawn_as(self):
        """The one edge in the picture that is a question rather than a claim.

        `documents()` leaves it out because a document states what one answer
        said; here the session is what is being asked about, and "which two of
        these might be one thing" is a question a reader has.
        """
        state = drawn()
        left, right = (node_id(state, "Andrea"), node_id(state, "ExampleCorp"))
        deferred = Edge(source=left, target=right, label=CLOSE_MATCH, kind="closeMatch")
        state.edges[deferred.key] = deferred
        assert rows_of(state, "SELECT ?a ?b WHERE { ?a skos:closeMatch ?b }") == [
            {"a": f"urn:oold:{left}", "b": f"urn:oold:{right}"}
        ]

    def test_a_property_stated_twice_keeps_both_readings(self):
        """`_put` keeps the second value beside the first rather than over it,
        and a projection that took one of them would decide which reading is
        right by dropping the other."""
        state = GraphState()
        state.update(
            build_graph(
                TripleSet(
                    triples=frozenset({
                        make_triple("e1", "name", "Andrea"),
                        make_triple("e1", "name", "A. Weber"),
                    }),
                    classes={"e1": "Person"},
                    provenance={},
                )
            )
        )
        found = rows_of(state, "SELECT ?name WHERE { ?s schema:name ?name }")
        assert sorted(row["name"] for row in found) == ["A. Weber", "Andrea"]

    def test_an_unbound_variable_is_an_empty_cell(self):
        found = rows_of(
            drawn(),
            "SELECT ?label ?none WHERE { ?s a schema:Person ; rdfs:label ?label "
            "OPTIONAL { ?s schema:nothing_at_all ?none } }",
        )
        assert found == [{"label": "Andrea", "none": ""}]

    def test_a_construct_query_is_answered_as_triples(self):
        found = sparql_query(
            project(drawn()), "CONSTRUCT { ?s schema:name ?n } WHERE { ?s a schema:Person ; schema:name ?n }"
        )
        assert found.columns == ("subject", "predicate", "object")
        assert [row["predicate"] for row in found.rows] == ["schema:name"]

    def test_a_query_that_will_not_run_comes_back_as_an_error_and_does_not_raise(self):
        found = sparql_query(project(drawn()), "SELEKT ?s WHERE { ?s ?p ?o }")
        assert found.rows == ()
        assert found.error is not None
        assert "SELEKT" in found.render() and found.error in found.render()

    def test_a_query_naming_an_unbound_prefix_is_an_error_too(self):
        found = sparql_query(project(drawn()), "SELECT ?s WHERE { ?s nope:name ?o }")
        assert found.error is not None

    def test_the_row_limit_cuts_the_result_and_says_it_cut_it(self):
        found = sparql_query(project(drawn()), "SELECT ?s ?p ?o WHERE { ?s ?p ?o }", limit=3)
        assert len(found.rows) == 3
        assert found.truncated is True
        assert "the graph holds more" in found.render()
        # Said to the model as well as to the reader, so a thin answer is not
        # read as the whole graph.
        assert found.describe()["truncated"] == "the first 3 rows only"

    def test_an_ask_query_is_answered_as_one_row(self):
        state = drawn()
        assert rows_of(state, 'ASK { ?s schema:name "Andrea" }') == [{"ask": "true"}]
        assert rows_of(state, 'ASK { ?s schema:name "Nobody" }') == [{"ask": "false"}]

    def test_a_round_renders_as_the_query_and_its_rows(self):
        found = sparql_query(project(drawn()), "SELECT ?label WHERE { ?s a schema:Person ; rdfs:label ?label }")
        text = found.render()
        assert "```sparql" in text
        assert "| label |" in text
        assert "| Andrea |" in text
        assert Round(query="SELECT ?s WHERE { ?s a schema:Movie }").render().endswith("No rows.")


SCHEMA_ORG = {
    "job_title": "jobTitle",
    "works_for": "worksFor",
    "required_quantity": "requiredQuantity",
    "unit_text": "unitText",
    "name": "name",
    "item": "item",
    "supply": "supply",
    "value": "value",
}
"""What `declared_properties` reads off a collection, for the terms used here.

Written out rather than loaded, because the projection is the half of the
module that needs no corpus and a test of it should not need a generated
schema module on disk either.
"""


DESCRIBED = """- Person
  A human being.
  extends: Thing
  name (text)
  jobTitle (text)
  worksFor -> Organization"""
"""One catalogue entry as the extraction prompt renders it."""

BRACKETED = """- APIReference
  Reference documentation for application programming interfaces (APIs).
  extends: TechArticle
  assemblyVersion (text)"""
"""An entry whose description carries a bracket, as schema.org's own does."""

RELATIONAL = """- HowTo
  Instructions that explain how to achieve a result.
  extends: CreativeWork
  name (text)
  performTime (duration)
  step: A single step item, or a HowToSection. (link: HowToStep, CreativeWork)
  supply: A supply consumed when performing instructions. (nested: HowToSupply)
    item: The thing this supply is for. (link: Product, Substance)
    requiredQuantity: How much of this supply's item is needed. (nested: QuantitativeValue)
      value (number)
      unitText (text)
    position (integer)
  author: The author of this content. (link: Person, Organization)
  reached by: Person.knowsAbout, Organization.makesOffer"""
"""An entry carrying relations, which is the shape the real catalogue takes.

Every fixture above it writes a link as ``worksFor -> Organization``, and the
collection does not: a link or an embedded object carries its description
first and its reading in brackets at the end. Matching only the arrow and the
bracket took a `HowTo`'s 80 literal slots and none of its relations, so a
question about what a recipe uses was asked against a vocabulary with no way
to say "uses".

Indented under the embedded object, which is the half the names alone could
not carry. `item` is declared on `HowToSupply` and not on `HowTo`, and it is
the hop a recipe reaches an ingredient through.
"""

READINGS = """- Thing
  A thing, with one slot per reading a literal slot is written with.
  name (text)
  size (number)
  count (integer)
  free (boolean)
  born (date)
  seen (datetime)
  opens (time)
  takes (duration)
  page (url)
  mail (email)
  status (enum) one of: open, closed
  grade (enum): first, second"""
"""Every literal reading the catalogue writes, in both shapes an enum takes.

``(enum) one of: ...`` is what an entry's own slot line carries and
``(enum): ...`` what a slot inside an embedded object carries, so the reading
is not the end of the line and cannot be matched by anchoring to it.
"""


def supplied() -> GraphState:
    """A procedure, one supply, and how much of the thing the supply is."""
    answer = TripleSet(
        triples=frozenset({
            make_triple("p1", "name", "Pancakes"),
            make_triple("p1", "supply", Reference(key="s1")),
            make_triple("s1", "item", "flour"),
            make_triple("s1", "requiredQuantity", Reference(key="q1")),
            make_triple("q1", "value", "150"),
            make_triple("q1", "unitText", "g"),
        }),
        classes={"p1": "HowTo", "s1": "HowToSupply", "q1": "QuantitativeValue"},
        provenance={},
    )
    state = GraphState()
    state.update(build_graph(answer))
    return state


HOW_MUCH = """SELECT ?item ?reqVal WHERE {
  ?supply schema:item ?item .
  OPTIONAL { ?supply schema:requiredQuantity ?req . ?req schema:value ?reqVal . }
}"""
"""A question in schema.org's own vocabulary, as one was actually written."""


class TestTheNameAPropertyIsProjectedUnder:
    """schema.org declares `requiredQuantity`; the graph holds it folded.

    Everything downstream of the grader keys a property through
    `normalise_property`, which is right for comparing two answers and wrong
    for a vocabulary: minting the term from the key gave
    `https://schema.org/required_quantity`, which schema.org does not have. A
    query written against the real term bound nothing and raised nothing, and
    an OPTIONAL that matches nothing cannot be told from a value that is not
    there.
    """

    def test_a_declared_property_is_minted_under_its_own_name(self):
        state = drawn()
        found = rows_of(state, "SELECT ?title WHERE { ?s schema:jobTitle ?title }", vocabulary=SCHEMA_ORG)
        assert found == [{"title": "Curator"}]
        assert rows_of(state, "SELECT ?title WHERE { ?s schema:job_title ?title }", vocabulary=SCHEMA_ORG) == []

    def test_an_edge_is_named_the_same_way_a_value_is(self):
        """The two are minted in different places and were wrong in both."""
        found = rows_of(drawn(), "SELECT ?t WHERE { ?f schema:worksFor ?t }", vocabulary=SCHEMA_ORG)
        assert len(found) == 1
        assert rows_of(drawn(), "SELECT ?t WHERE { ?f schema:works_for ?t }", vocabulary=SCHEMA_ORG) == []

    def test_a_single_word_property_is_what_it_always_was(self):
        """Normalisation leaves one word alone, which is why `supply`, `item`
        and `name` matched all along and every two-word property missed."""
        assert rows_of(drawn(), 'SELECT ?s WHERE { ?s schema:name "Andrea" }', vocabulary=SCHEMA_ORG) != []

    def test_a_property_the_schema_does_not_declare_keeps_the_key(self):
        """An answer may write a property no class has, and a camel-case term
        invented for it would be this module guessing instead of the model."""
        partial = {"works_for": "worksFor"}
        assert rows_of(drawn(), "SELECT ?t WHERE { ?s schema:job_title ?t }", vocabulary=partial) == [{"t": "Curator"}]

    def test_the_query_that_bound_nothing_now_returns_the_quantity(self):
        assert rows_of(supplied(), HOW_MUCH, vocabulary=SCHEMA_ORG) == [{"item": "flour", "reqVal": "150"}]

    def test_the_same_query_binds_nothing_without_the_vocabulary(self):
        """The failure as it was: rows, no error, and an empty cell where the
        graph plainly holds the value."""
        assert rows_of(supplied(), HOW_MUCH) == [{"item": "flour", "reqVal": ""}]

    def test_the_prompt_says_which_spelling_the_graph_holds(self):
        pytest.importorskip("oold.agent.client")
        system = build_messages("q")[0].content
        assert "schema:requiredQuantity" in system
        assert "never schema:worksFor" not in system


class TestTheVocabularyReadOffACollection:
    """The map from the key a graph holds back to the declared name."""

    def declaring(self, *names: str) -> list[SchemaClass]:
        """One class declaring these properties as literal slots."""
        return [SchemaClass(name="Thing", slots=tuple(Slot(name=name, kind=Kind.TEXT) for name in names))]

    def test_a_property_is_keyed_by_its_normalised_form(self):
        assert declared_properties(self.declaring("requiredQuantity")) == {"required_quantity": "requiredQuantity"}

    def test_links_and_embedded_objects_are_read_as_well(self):
        """A property is one of three things and all three are queryable."""
        held = [
            SchemaClass(
                name="HowTo",
                slots=(Slot(name="totalTime", kind=Kind.TEXT),),
                links=(Link(name="recipeIngredient", ranges=("ItemList",)),),
                nested=(Nested(name="nutritionInformation", ranges=("NutritionInformation",)),),
            )
        ]
        assert set(declared_properties(held)) == {"total_time", "recipe_ingredient", "nutrition_information"}

    def test_two_declared_names_that_fold_together_are_left_out(self):
        """One of the two would be wrong on every row of the other, so the
        projection keeps the folded key and no query is answered under a name
        that means something else."""
        assert declared_properties(self.declaring("unitText", "unit_text")) == {}


def reply(action: dict[str, str], *, parsed: bool = False):
    from oold.agent.client import ChatResponse

    text = json.dumps(action, ensure_ascii=False)
    return ChatResponse(text=text, parsed=action if parsed else None)


def query_action(sparql: str) -> dict[str, str]:
    return {"action": "query", "sparql": sparql, "answer": ""}


def answer_action(text: str) -> dict[str, str]:
    return {"action": "answer", "sparql": "", "answer": text}


class FakeClient:
    """A scripted client, one reply per call, in the order they were written.

    Exhausting the script is a failure rather than a default reply: a loop
    that called once more than the test expected would otherwise be reported
    as the test passing.
    """

    model = "scripted"

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.sent: list[list] = []
        self.formats: list[tuple[dict | None, bool]] = []

    def invoke(self, messages, *, response_format=None, strict=False):
        self.sent.append(list(messages))
        self.formats.append((response_format, strict))
        assert self.replies, f"the loop called {len(self.sent)} times and the script holds fewer"
        return self.replies.pop(0)


class Raising:
    model = "raising"

    def invoke(self, messages, *, response_format=None, strict=False):
        raise RuntimeError("the deployment is not there")


PERSON = "SELECT ?label WHERE { ?s a schema:Person ; rdfs:label ?label }"
ORGANISATION = "SELECT ?label WHERE { ?s a schema:Organization ; rdfs:label ?label }"


class TestAskLoop:
    @pytest.fixture(autouse=True)
    def _agent_installed(self):
        pytest.importorskip("oold.agent.client")

    def test_a_query_then_an_answer(self):
        client = FakeClient(reply(query_action(PERSON)), reply(answer_action("Andrea, a curator.")))
        asked = ask("Who is in the graph?", drawn(), client)
        assert asked.stop == ANSWERED
        assert asked.answer == "Andrea, a curator."
        assert [found.rows for found in asked.rounds] == [({"label": "Andrea"},)]
        assert asked.ok

    def test_the_action_shape_is_enforced_at_decode_time(self):
        client = FakeClient(reply(answer_action("nothing to look up")))
        ask("Anything?", drawn(), client)
        assert client.formats == [(ACTION_SCHEMA, True)]

    def test_a_reply_a_provider_parsed_for_itself_is_read_from_parsed(self):
        client = FakeClient(reply(answer_action("parsed"), parsed=True))
        assert ask("Anything?", drawn(), client).answer == "parsed"

    def test_a_malformed_query_is_handed_back_and_the_model_recovers(self):
        client = FakeClient(
            reply(query_action("SELEKT ?s WHERE { ?s ?p ?o }")),
            reply(query_action(PERSON)),
            reply(answer_action("Andrea.")),
        )
        asked = ask("Who is in the graph?", drawn(), client)
        assert asked.stop == ANSWERED
        assert asked.rounds[0].error is not None
        assert asked.rounds[1].rows == ({"label": "Andrea"},)
        # The error is what the second call was sent, so the model has
        # something to correct from rather than an empty result.
        assert asked.rounds[0].error in client.sent[1][-1].content

    def test_the_history_is_replayed_as_turns(self):
        client = FakeClient(reply(query_action(PERSON)), reply(answer_action("Andrea.")))
        ask("Who is in the graph?", drawn(), client)
        assert [message.role for message in client.sent[0]] == ["system", "user"]
        assert [message.role for message in client.sent[1]] == ["system", "user", "assistant", "user"]
        assert json.loads(client.sent[1][-1].content)["rows"] == [{"label": "Andrea"}]

    def test_the_round_limit_stops_the_loop_without_an_answer(self):
        client = FakeClient(reply(query_action(PERSON)), reply(query_action(ORGANISATION)))
        asked = ask("Who is in the graph?", drawn(), client, max_rounds=2)
        assert asked.stop == ROUND_LIMIT
        assert asked.answer is None
        assert len(asked.rounds) == 2
        assert len(client.sent) == 2

    def test_the_same_query_twice_stops_the_loop(self):
        client = FakeClient(reply(query_action(PERSON)), reply(query_action(f"  {PERSON}  ")))
        asked = ask("Who is in the graph?", drawn(), client)
        assert asked.stop == REPEATED
        assert len(asked.rounds) == 1

    def test_a_reply_naming_no_action_stops_the_loop_and_says_what_it_said(self):
        from oold.agent.client import ChatResponse

        client = FakeClient(ChatResponse(text="I cannot do that."))
        asked = ask("Who is in the graph?", drawn(), client)
        assert asked.stop == UNREADABLE
        assert asked.answer is None
        assert "I cannot do that." in str(asked.error)

    def test_a_client_that_raises_is_reported_rather_than_propagated(self):
        asked = ask("Who is in the graph?", drawn(), Raising())
        assert asked.stop == CLIENT_FAILED
        assert "the deployment is not there" in str(asked.error)
        assert asked.answer is None

    def test_an_answer_action_carrying_no_answer_is_not_an_answer(self):
        client = FakeClient(reply(answer_action("")))
        asked = ask("Who is in the graph?", drawn(), client)
        assert asked.stop == UNREADABLE
        assert asked.answer is None
        assert asked.ok is False

    def test_a_query_action_carrying_no_query_is_a_round_the_model_can_correct(self):
        client = FakeClient(reply(query_action("")), reply(answer_action("nothing found")))
        asked = ask("Who is in the graph?", drawn(), client)
        assert asked.rounds[0].error is not None
        assert asked.stop == ANSWERED

    def test_a_question_leaves_the_graph_as_it_was(self):
        state = drawn()
        before = state.describe()
        client = FakeClient(reply(query_action(PERSON)), reply(answer_action("Andrea.")))
        ask("Who is in the graph?", state, client)
        assert state.describe() == before


class TestPrompt:
    @pytest.fixture(autouse=True)
    def _agent_installed(self):
        pytest.importorskip("oold.agent.client")

    def test_the_catalogue_is_shown_as_turtle_and_not_as_the_extraction_prose(self):
        """The extraction's catalogue says what a class is, for choosing one.
        A question is written against a store, so what it needs is the name
        the store matches, the prefix it is under and what it reaches."""
        described = SimpleNamespace(catalogue=("Person", "Movie"), catalogue_text=(DESCRIBED,))
        system = build_messages("q", enforcement=described, vocabulary=SCHEMA_ORG)[0].content
        assert "schema:Person a rdfs:Class ; rdfs:subClassOf schema:Thing ." in system
        assert "schema:jobTitle schema:domainIncludes schema:Person ; schema:rangeIncludes xsd:string ." in system
        assert (
            "schema:worksFor schema:domainIncludes schema:Person ; schema:rangeIncludes schema:Organization ." in system
        )
        assert "a human being" not in system

    def test_the_catalogue_block_is_turtle_a_parser_accepts(self):
        """Written as a notation and not as a notation-shaped list, so a
        reader can put the block through a parser and a model is reading a
        syntax it has seen rather than one this module invented."""
        from rdflib import Graph as RdfGraph

        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL, READINGS))
        system = build_messages("q", enforcement=entry, vocabulary=SCHEMA_ORG)[0].content
        block = system.split("What was offered is not what an answer used:\n")[1].split("\n\n")[0]
        graph = RdfGraph().parse(
            data="\n".join(f"@prefix {prefix}: <{namespace}> ." for prefix, namespace in PREFIXES.items())
            + "\n"
            + block,
            format="turtle",
        )
        assert len(graph) > 0

    def test_a_relation_that_carries_a_qualifier_is_two_declarations(self):
        """The shape the whole extraction is built on, and the prompt that
        queries it described the projection and never this.

        Asked which recipes use milk, the model wrote `?howto ?prop <Milk>`,
        got no rows because a recipe reaches an ingredient through a supply,
        and reported that the graph holds no recipes using milk. It holds
        two. The two-step join is now derivable rather than described: the
        range of `supply` is the domain of `item`.
        """
        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL,))
        system = build_messages("q", enforcement=entry, vocabulary=SCHEMA_ORG)[0].content
        assert "schema:supply schema:domainIncludes schema:HowTo ; schema:rangeIncludes schema:HowToSupply ." in system
        assert "schema:item schema:domainIncludes schema:HowToSupply ;" in system

    def test_the_two_step_pattern_is_not_spelled_out_beside_the_ranges(self):
        """It was a pattern to copy because the catalogue was names only. The
        ranges say it per property, and the same thing in two places is the
        one that goes stale."""
        system = build_messages("q")[0].content
        assert "?between ?role ?object" not in system
        assert "Binding nothing reads exactly like the graph not holding the fact." in system

    def test_a_property_of_an_embedded_object_is_not_a_property_of_the_entry(self):
        """Read flat, every indented line came out declared on the class at
        the head of the entry, so `HowTo` appeared to hold `item` and the
        store did not. A query joining a recipe straight to an ingredient
        binds nothing, which reads as the graph not holding the fact."""
        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL,))
        system = build_messages("q", enforcement=entry, vocabulary=SCHEMA_ORG)[0].content
        said = next(line for line in system.splitlines() if line.startswith("schema:item "))
        assert said == (
            "schema:item schema:domainIncludes schema:HowToSupply ; "
            "schema:rangeIncludes schema:Product, schema:Substance ."
        )

    def test_an_embedded_object_inside_one_opens_a_block_of_its_own(self):
        """`requiredQuantity` ranges over a quantity and the quantity's own
        slots are indented under it, so `value` is declared there and
        `position`, back at the outer indent, on the supply again."""
        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL,))
        system = build_messages("q", enforcement=entry, vocabulary=SCHEMA_ORG)[0].content
        assert "schema:value schema:domainIncludes schema:QuantitativeValue ;" in system
        assert "schema:position schema:domainIncludes schema:HowToSupply ;" in system

    def test_a_class_only_an_embedded_object_names_is_declared_too(self):
        """`HowToSupply` is never offered as a class to choose and is what the
        graph types the node between a recipe and an ingredient as."""
        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL,))
        system = build_messages("q", enforcement=entry, vocabulary=SCHEMA_ORG)[0].content
        assert "schema:HowToSupply a rdfs:Class ." in system

    def test_a_literal_reading_becomes_an_xsd_type(self):
        entry = SimpleNamespace(catalogue=("Thing",), catalogue_text=(READINGS,))
        system = build_messages("q", enforcement=entry)[0].content
        for prop, xsd in (
            ("name", "string"),
            ("size", "decimal"),
            ("count", "integer"),
            ("free", "boolean"),
            ("born", "date"),
            ("seen", "dateTime"),
            ("opens", "time"),
            ("takes", "duration"),
            ("page", "anyURI"),
            ("mail", "string"),
        ):
            assert f"schema:{prop} schema:domainIncludes schema:Thing ; schema:rangeIncludes xsd:{xsd} ." in system

    def test_an_enumerated_slot_is_a_string_and_its_members_are_dropped(self):
        """XSD has no datatype for a closed member list, and the members are
        what a catalogue in every prompt cannot afford: one slot of
        `CreativeWork` lists seventeen of them on one line."""
        entry = SimpleNamespace(catalogue=("Thing",), catalogue_text=(READINGS,))
        system = build_messages("q", enforcement=entry)[0].content
        assert "schema:status schema:domainIncludes schema:Thing ; schema:rangeIncludes xsd:string ." in system
        assert "schema:grade schema:domainIncludes schema:Thing ; schema:rangeIncludes xsd:string ." in system
        assert "open, closed" not in system
        assert "first, second" not in system

    def test_a_property_two_classes_declare_is_one_statement_with_two_domains(self):
        """Grouped by property and not by class, measured on size: over the
        demonstration set the first is 48,102 characters and the second
        85,913, because a property on nine classes repeats its ranges nine
        times."""
        two = SimpleNamespace(catalogue=("Person", "HowTo"), catalogue_text=(DESCRIBED, RELATIONAL))
        system = build_messages("q", enforcement=two, vocabulary=SCHEMA_ORG)[0].content
        assert (
            "schema:name schema:domainIncludes schema:Person, schema:HowTo ; schema:rangeIncludes xsd:string ."
            in system
        )

    def test_the_incoming_edges_line_is_not_a_property(self):
        """`reached by: Person.knowsAbout, ...` is paths rather than terms,
        and every one of them is declared by the entry it comes from."""
        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL,))
        system = build_messages("q", enforcement=entry, vocabulary=SCHEMA_ORG)[0].content
        assert "reached_by" not in system
        assert "knowsAbout" not in system

    def test_a_relation_is_offered_beside_the_literal_slots(self):
        """The graph is relations. Offered none of them, the model scanned
        every string in the store for the word instead, and reported one
        recipe where the graph held two."""
        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL,))
        system = build_messages("q", enforcement=entry, vocabulary=SCHEMA_ORG)[0].content
        for term in ("schema:step", "schema:supply", "schema:author"):
            assert term in system, term

    def test_a_relation_is_offered_under_the_name_the_store_holds(self):
        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL,))
        system = build_messages("q", enforcement=entry, vocabulary={"perform_time": "performTime"})[0].content
        assert "schema:performTime" in system
        assert "schema:perform_time" not in system

    def test_the_parent_line_is_the_class_hierarchy_and_not_a_property(self):
        """`extends: CreativeWork` reads like a relation under the same rule
        that lets one in. With the ranges written out there is somewhere for
        it to go: the graph types a node by the class an answer claimed, so a
        question about procedures reaches a recipe through what that class is
        under."""
        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL,))
        system = build_messages("q", enforcement=entry, vocabulary=SCHEMA_ORG)[0].content
        assert "schema:extends" not in system
        assert "schema:HowTo a rdfs:Class ; rdfs:subClassOf schema:CreativeWork ." in system

    def test_the_description_of_a_relation_is_left_out(self):
        """Its prose is written for choosing a class, not for querying."""
        entry = SimpleNamespace(catalogue=("HowTo",), catalogue_text=(RELATIONAL,))
        system = build_messages("q", enforcement=entry, vocabulary=SCHEMA_ORG)[0].content
        assert "consumed when performing instructions" not in system

    def test_a_class_description_is_not_read_as_a_property(self):
        """It has a bracket in it too. Only a line whose first token is an
        identifier followed by one declares anything."""
        system = build_messages("q", enforcement=SimpleNamespace(catalogue=None, catalogue_text=(BRACKETED,)))[
            0
        ].content
        assert (
            "schema:assembly_version schema:domainIncludes schema:APIReference ; schema:rangeIncludes xsd:string ."
            in system
        )
        assert "Reference documentation" not in system

    def test_a_catalogue_with_no_entries_is_the_class_names_as_terms(self):
        """Nothing is declared about them, because nothing was said about
        them. A bare identifier is still a class a query can type a node by."""
        bare = SimpleNamespace(catalogue=("Person", "Movie"), catalogue_text=None)
        system = build_messages("q", enforcement=bare)[0].content
        assert "schema:Person a rdfs:Class ." in system
        assert "schema:Movie a rdfs:Class ." in system

    def test_the_entries_are_read_off_a_real_enforcement_condition(self):
        """A stand-in carrying the two attributes this module reads would pass
        whatever the agent package had called them."""
        from oold.agent.enforcement import arm

        condition = arm("catalog-flat-enforced", ("Person",))
        assert "schema:Person a rdfs:Class ." in build_messages("q", enforcement=condition)[0].content
        described = condition.with_catalogue_text((DESCRIBED,))
        system = build_messages("q", enforcement=described)[0].content
        assert "schema:name schema:domainIncludes schema:Person" in system

    def test_nothing_offered_means_no_catalogue_section(self):
        """A no-catalog arm shows the extraction no class list, and a question
        about what that arm produced is not the place to hand one over."""
        assert "the extraction was offered" not in build_messages("q")[0].content
        offerless = SimpleNamespace(catalogue=None, catalogue_text=None)
        assert "the extraction was offered" not in build_messages("q", enforcement=offerless)[0].content

    def test_the_prefixes_are_written_out(self):
        """A query in the chat runs because the projection binds them, which
        makes every query in there one that runs nowhere else."""
        system = build_messages("q")[0].content
        assert "PREFIX schema: <https://schema.org/>" in system
        assert "PREFIX oold: <urn:oold:term:>" in system

    def test_the_prompt_states_what_is_left_of_the_budget(self):
        """The loop stops at the limit answered or not, so a model that is not
        told where it stands spends its last query instead of answering."""
        assert "Queries left for this question: 3" in build_messages("q", max_rounds=3, max_rows=20)[0].content
        assert "20 rows" in build_messages("q", max_rounds=3, max_rows=20)[0].content
        spent = [Round(query=PERSON), Round(query=ORGANISATION)]
        assert "Queries left for this question: 1" in build_messages("q", spent, max_rounds=3)[0].content

    def test_the_question_is_its_own_turn(self):
        messages = build_messages("Who works for whom?")
        assert messages[1].role == "user"
        assert messages[1].content == "Who works for whom?"


def exchange(question: str, answer: str | None, *rounds: Round) -> Asked:
    """One finished question, as the chat holding the conversation keeps it."""
    return Asked(question=question, rounds=list(rounds), answer=answer, stop=ANSWERED if answer else ROUND_LIMIT)


SUPPLIES = "SELECT ?item ?amount WHERE { ?s schema:supply ?i . ?i schema:name ?item ; schema:amount ?amount }"


class TestTheConversationAQuestionIsAskedIn:
    """A follow-up, which is a question about the question before it.

    What the earlier turns carry is not only the words: "the one with 200 g"
    resolves out of the rows an earlier query returned or it does not resolve
    at all, so the queries and their rows are in the history beside the
    answers.
    """

    @pytest.fixture(autouse=True)
    def _agent_installed(self):
        pytest.importorskip("oold.agent.client")

    def test_an_earlier_question_is_replayed_as_the_turns_it_was(self):
        past = exchange("What does it need?", "Flour and water.", Round(query=PERSON, rows=({"label": "Andrea"},)))
        messages = build_messages("And how much of it?", history=[past])
        assert [message.role for message in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
        assert messages[1].content == "What does it need?"
        assert json.loads(messages[2].content)["sparql"] == PERSON
        assert json.loads(messages[3].content)["rows"] == [{"label": "Andrea"}]
        assert json.loads(messages[4].content) == {"action": "answer", "sparql": "", "answer": "Flour and water."}

    def test_the_question_being_asked_is_the_last_turn(self):
        past = exchange("What does it need?", "Flour and water.")
        messages = build_messages("And how much of it?", history=[past])
        assert messages[-1].role == "user"
        assert messages[-1].content == "And how much of it?"

    def test_the_rows_a_follow_up_points_at_are_still_there(self):
        """ "The one with 200 g" is in the rows and nowhere else: the answer
        said flour and water, and which of them weighed what was in the
        result the answer was written from."""
        rows = ({"item": "flour", "amount": "200 g"}, {"item": "water", "amount": "120 ml"})
        past = exchange("What does it need?", "Flour and water.", Round(query=SUPPLIES, rows=rows))
        sent = "".join(message.content for message in build_messages("The one with 200 g?", history=[past]))
        assert "200 g" in sent and "flour" in sent

    def test_a_question_that_reached_no_answer_is_not_replayed(self):
        """A loop that stopped without answering is a model circling, and the
        circle in front of the next question invites the same one."""
        gave_up = exchange("What does it need?", None, Round(query=PERSON, rows=({"label": "Andrea"},)))
        messages = build_messages("And how much of it?", history=[gave_up])
        assert [message.role for message in messages] == ["system", "user"]
        assert PERSON not in messages[1].content

    def test_only_the_last_few_exchanges_are_replayed(self):
        """The bound is on the prompt, not on what the chat remembers. An
        exchange that spent its whole budget is about 24,600 characters of
        rows, so every question ever asked would grow without limit."""
        held = [exchange(f"question {index}", f"answer {index}") for index in range(MAX_HISTORY + 2)]
        asked = [message.content for message in build_messages("now?", history=held) if message.role == "user"]
        assert asked == [f"question {index}" for index in range(2, MAX_HISTORY + 2)] + ["now?"]

    def test_the_history_can_be_switched_off(self):
        held = [exchange("What does it need?", "Flour and water.")]
        assert len(build_messages("now?", history=held, max_history=0)) == 2

    def test_the_round_budget_is_this_question_s_own(self):
        """A follow-up gets its own queries. Counting the earlier ones would
        have the second question in a conversation starting out of budget."""
        past = exchange("What does it need?", "Flour.", Round(query=PERSON), Round(query=ORGANISATION))
        system = build_messages("And how much?", history=[past], max_rounds=6)[0].content
        assert "Queries left for this question: 6" in system

    def test_the_loop_sends_the_conversation_from_the_first_call(self):
        client = FakeClient(reply(answer_action("One kilo.")))
        past = exchange("What does it need?", "Flour.", Round(query=SUPPLIES, rows=({"item": "flour"},)))
        asked = ask("And how much of it?", drawn(), client, history=[past])
        assert asked.answer == "One kilo."
        assert [message.role for message in client.sent[0]] == [
            "system",
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
        ]

    def test_the_history_is_read_and_never_written(self):
        """One exchange is the loop's; what becomes of it belongs to whoever
        is holding the conversation."""
        held = [exchange("What does it need?", "Flour.")]
        ask("And how much?", drawn(), FakeClient(reply(answer_action("One kilo."))), history=held)
        assert len(held) == 1
