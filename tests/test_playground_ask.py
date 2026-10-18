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

from oold_llm_bench.grading.triples import Reference, TripleSet, make_triple
from oold_llm_bench.playground.ask import (
    ACTION_SCHEMA,
    ANSWERED,
    CLIENT_FAILED,
    REPEATED,
    ROUND_LIMIT,
    UNREADABLE,
    Round,
    ask,
    build_messages,
    project,
    sparql_query,
)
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


def rows_of(state: GraphState, query: str, **kwargs) -> list[dict[str, str]]:
    found = sparql_query(project(state), query, **kwargs)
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
        """The graph keys a property normalised, so the projection does too.

        A model that guesses `schema:jobTitle` gets no rows and has to ask the
        graph what it holds, which is why the prompt says so rather than
        leaving it to be discovered one empty result at a time.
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

    def test_the_catalogue_is_shown_as_the_extraction_prompt_renders_it(self):
        described = SimpleNamespace(catalogue=("Person", "Movie"), catalogue_text=("- Person: a person",))
        bare = SimpleNamespace(catalogue=("Person", "Movie"), catalogue_text=None)
        system = build_messages("q", enforcement=described)[0].content
        assert "- Person: a person" in system
        assert "- Person: a person" not in build_messages("q", enforcement=bare)[0].content
        assert "- Movie" in build_messages("q", enforcement=bare)[0].content

    def test_the_entries_are_read_off_a_real_enforcement_condition(self):
        """A stand-in carrying the two attributes this module reads would pass
        whatever the agent package had called them."""
        from oold.agent.enforcement import arm

        condition = arm("catalog-flat-enforced", ("Person", "Organization"))
        assert "- Person" in build_messages("q", enforcement=condition)[0].content
        described = condition.with_catalogue_text(("- Person: a human being", "- Organization: a company"))
        assert "- Person: a human being" in build_messages("q", enforcement=described)[0].content

    def test_nothing_offered_means_no_catalogue_section(self):
        """A no-catalog arm shows the extraction no class list, and a question
        about what that arm produced is not the place to hand one over."""
        assert "classes the extraction was offered" not in build_messages("q")[0].content
        offerless = SimpleNamespace(catalogue=None, catalogue_text=None)
        assert "classes the extraction was offered" not in build_messages("q", enforcement=offerless)[0].content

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
