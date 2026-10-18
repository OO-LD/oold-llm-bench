"""Asking the graph a question, through a client that has no tools.

Two halves, and the first is why the second is possible. The graph the session
has drawn is nodes and edges in a dict, which nothing can be asked about; as
RDF it is a thing with a query language, so a question becomes a query and the
answer is rows rather than an opinion. The projection is a pure function of a
:class:`~oold_llm_bench.playground.graph.GraphState`, so it is checkable
without a model, an interface or a provider.

The second half is shaped by what
:class:`~oold.agent.client.ChatClient` offers, which is ``invoke`` and nothing
else. There is no tool-calling in that protocol, and adding one here would
mean a second client abstraction in a benchmark whose whole point is that
every arm goes through one. So the tool call is a constrained JSON answer
instead: the model says ``query`` and gets rows back in the next turn, or says
``answer`` and the loop ends. The same ``response_format`` machinery an arm is
measured under drives the conversation.

Nothing here writes to the graph. A query is a question about what was
extracted, not an extraction, and a node minted for a query would put the
reader's own search into the picture they are searching.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from rdflib import RDF, RDFS, SKOS, Literal, Namespace, URIRef
from rdflib import Graph as RdfGraph

from oold_llm_bench.playground.graph import ASSERTED_KINDS, GraphState, Node

if TYPE_CHECKING:
    from oold.agent.client import ChatClient, Message

__all__ = [
    "ACTION_SCHEMA",
    "ANSWERED",
    "CLIENT_FAILED",
    "MAX_ROUNDS",
    "MAX_ROWS",
    "NODE",
    "REPEATED",
    "ROUND_LIMIT",
    "SCHEMA",
    "UNREADABLE",
    "Asked",
    "Round",
    "ask",
    "build_messages",
    "project",
    "sparql_query",
]

NODE = "urn:oold:"
"""What a node id becomes. The session's own id and nothing derived from it,
so an IRI in a result row can be looked up in the picture."""

SCHEMA = Namespace("https://schema.org/")
TERM = Namespace("urn:oold:term:")
"""Where this projection states what the vocabulary cannot.

One predicate lives here, ``kind``. An entity an answer reported and an entity
only a link named are the distinction the view exists to draw, and in RDF the
second is a subject with a label and nothing else, which is also what an
entity that stated no values looks like. Kept out of the node namespace so it
shortens to a legal qname.
"""

KIND = TERM.kind

PREFIXES: dict[str, str] = {
    "schema": str(SCHEMA),
    "rdf": str(RDF),
    "rdfs": str(RDFS),
    "skos": str(SKOS),
    "oold": str(TERM),
}
"""Bound on every projected graph, so a query needs no ``PREFIX`` line.

:meth:`rdflib.Graph.query` resolves prefixes against the graph's own namespace
manager, which means a model that writes ``schema:name`` is answered rather
than refused. A query that declares its own prefixes still works.
"""

MAX_ROUNDS = 6
"""Queries one question may spend before the loop stops without an answer.

A bound and not a budget: the loop has no way to tell a model circling from
one working through a graph, and an unbounded loop against a provider is an
unbounded bill.
"""

MAX_ROWS = 50
"""Rows one query returns before the rest are cut.

``SELECT * WHERE { ?s ?p ?o }`` over a session's graph is thousands of rows of
mostly labels, which would spend on one careless query the context the
question needs.
"""

ANSWERED = "answer"
ROUND_LIMIT = "round limit"
REPEATED = "repeated query"
UNREADABLE = "unreadable action"
CLIENT_FAILED = "client failed"

_SKIPPED_KEYS = frozenset({"id", "type"})
"""Keys of ``node.data`` the projection states some other way.

``id`` is the subject and ``type`` is the ``rdf:type``, so projecting either
as a schema.org property would state it twice under a name schema.org already
uses for something else.
"""

_TASK = (
    "Answer a question about a graph extracted from one document, by querying the graph. "
    "Every fact in your answer must come from a query result in this conversation, never from what you "
    "know about the subject. Where the graph does not hold the answer, say so and say what it does hold."
)

_SHAPE = (
    "Answer with JSON only, one action per turn. "
    'To run a query: {"action": "query", "sparql": "SELECT ...", "answer": ""}. '
    'To finish: {"action": "answer", "sparql": "", "answer": "..."}. '
    "Each query comes back as rows in the next turn, and a query that will not run comes back as an error "
    "you can correct."
)

_PROJECTION = """The graph is the extraction as it stands, projected to RDF:
- a node is <urn:oold:ID>, where ID is the id the session gave it
- the class an answer claimed is rdf:type, under schema:
- a property is schema: too, spelled as the triples key it: lower case with underscores, so schema:works_for
  and never schema:worksFor
- rdfs:label is what the picture calls the node, skos:altLabel what the document called it
- a link between two entities is a schema: property whose object is another node
- skos:closeMatch joins two nodes a person has not yet decided are one thing
- oold:kind is "entity" for something an answer reported and "missing" for something a link named and no
  answer ever reported
- schema:, rdf:, rdfs:, skos: and oold: are bound already, so no PREFIX line is needed

Ask the graph what it holds rather than assuming a spelling: a property name is whatever the answer
wrote, and an entity may carry a class, no class, or one nothing else uses."""

_CATALOGUE = "The classes the extraction was offered, which is not what it used:"

_BUDGET = "Queries left for this question: {left}. One query returns at most {rows} rows."
"""What is left rather than what was granted.

The loop stops at the limit whether or not an answer has been reached, so a
model that is not told where it stands spends its last query and the question
goes unanswered.
"""

ACTION_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "GraphAction",
    "description": "One step of answering a question about the graph.",
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["query", "answer"],
            "description": "Run one SPARQL query, or finish with an answer.",
        },
        "sparql": {
            "type": "string",
            "description": 'The query to run, or "" when the action is answer.',
        },
        "answer": {
            "type": "string",
            "description": 'The answer to the question, or "" when the action is query.',
        },
    },
    "required": ["action", "sparql", "answer"],
    "additionalProperties": False,
}
"""The answer shape the loop reads its next move out of.

Three required properties rather than two alternatives, one of them empty on
every turn. The strict subsets a provider applies reject a property that is
declared and not required, and a union of two branches at the root is refused
outright by some of them, so a shape that said exactly what each action
carries would not compile where it matters most.
"""


@dataclass(frozen=True)
class Round:
    """One query the model sent, and what the graph answered.

    Carries the error beside the rows rather than instead of them, because a
    query that failed is still a turn the chat has to show and the model has
    to be told about: a malformed query the loop raised on would end the
    question at the first typo.
    """

    query: str
    columns: tuple[str, ...] = ()
    rows: tuple[dict[str, str], ...] = ()
    error: str | None = None
    truncated: bool = False
    """Whether the graph held more rows than the limit returned."""

    def render(self) -> str:
        """The round as one chat message, query first and rows under it."""
        head = "```sparql\n" + (self.query.strip() or "(no query)") + "\n```"
        if self.error:
            return f"{head}\n\n{self.error}"
        if not self.rows:
            return f"{head}\n\nNo rows."
        columns = self.columns or tuple(self.rows[0])
        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
            *("| " + " | ".join(_cell(row.get(name, "")) for name in columns) + " |" for row in self.rows),
        ]
        cut = f"\n\nFirst {len(self.rows)} rows; the graph holds more." if self.truncated else ""
        return f"{head}\n\n" + "\n".join(lines) + cut

    def describe(self) -> dict[str, Any]:
        """What a test asserts and what the history turn sends back."""
        body: dict[str, Any] = {"rows": list(self.rows)}
        if self.error:
            body["error"] = self.error
        if self.truncated:
            body["truncated"] = f"the first {len(self.rows)} rows only"
        return body


@dataclass
class Asked:
    """One question, every query it spent, and the answer if it reached one.

    ``answer`` is ``None`` wherever the loop stopped for any reason other than
    the model finishing, so a reader is never shown a half-finished thought as
    an answer. ``stop`` says which reason, because a question that ran out of
    rounds and one the model answered in two look the same from the outside.
    """

    question: str
    rounds: list[Round] = field(default_factory=list)
    answer: str | None = None
    stop: str = ROUND_LIMIT
    error: str | None = None
    """What went wrong outside the graph: a client that raised, or a reply
    naming no action. A query that failed is on its own round."""

    @property
    def ok(self) -> bool:
        return self.answer is not None


def project(state: GraphState) -> RdfGraph:
    """The drawn graph as RDF, which is the form a question can be put to.

    Entities and the placeholders a link named, their literals, and the edges
    an answer asserted. A class node and a literal node are left out where the
    view draws them: both restate something the entity already carries, as
    ``rdf:type`` and as a property, and projecting them as well would have a
    reader's count of entities depend on which checkboxes were ticked.

    The identity edges are kept, unlike in
    :meth:`~oold_llm_bench.playground.graph.GraphState.documents`. There they
    are left out because a document states what one answer said and a
    ``closeMatch`` is the session's verdict about two of them; here the
    session is exactly what is being asked about, and "which entities might be
    the same thing" is a question a reader has.
    """
    graph = RdfGraph()
    for prefix, namespace in PREFIXES.items():
        graph.bind(prefix, namespace)

    for node in state.nodes.values():
        if node.kind not in ("entity", "missing"):
            continue
        subject = _iri(node.id)
        graph.add((subject, KIND, Literal(node.kind)))
        if node.label:
            graph.add((subject, RDFS.label, Literal(node.label)))
        if node.class_path:
            graph.add((subject, RDF.type, SCHEMA[quote(node.class_path, safe="")]))
        for predicate, value in _literals_of(node):
            graph.add((subject, predicate, Literal(value)))

    for edge in state.edges.values():
        if edge.kind == "closeMatch":
            graph.add((_iri(edge.source), SKOS.closeMatch, _iri(edge.target)))
        elif edge.kind in ASSERTED_KINDS:
            graph.add((_iri(edge.source), SCHEMA[quote(edge.label, safe="")], _iri(edge.target)))
    return graph


def _literals_of(node: Node) -> list[tuple[URIRef, str]]:
    """One node's values as predicates and strings.

    A ``missing`` node contributes none. What it holds is this module's own
    note that nothing reported it, which ``oold:kind`` already says; projected
    as schema.org properties it would read as values the document stated.

    The mention is the one key that does not become a schema.org property. It
    is what the document called the thing rather than a value the document
    states, which is why ``_data_of`` keeps it apart from the properties in
    the first place, and filing it under schema.org would make a query for
    what was extracted count it.
    """
    if node.kind != "entity":
        return []
    out: list[tuple[URIRef, str]] = []
    for key, value in node.data.items():
        if key in _SKIPPED_KEYS:
            continue
        predicate = SKOS.altLabel if key == "mention" else SCHEMA[quote(key, safe="")]
        for item in value if isinstance(value, list) else [value]:
            text = str(item).strip()
            if text:
                out.append((predicate, text))
    return out


def _iri(node_id: str) -> URIRef:
    return URIRef(NODE + quote(node_id, safe=""))


def _short(term: Any) -> str:
    """One term as a query can be written against it.

    A full IRI for a node, because that is what a follow-up query has to put
    between angle brackets, and the prefixed form for everything else, because
    ``https://schema.org/works_for`` repeated down a column is the same twenty
    characters each time and says nothing.
    """
    if term is None:
        return ""
    text = str(term)
    if not isinstance(term, URIRef):
        return text
    for prefix, namespace in sorted(PREFIXES.items(), key=lambda pair: -len(pair[1])):
        if text.startswith(namespace):
            return f"{prefix}:{text[len(namespace) :]}"
    return text


def _cell(value: str) -> str:
    return value.replace("|", "\\|")


def sparql_query(graph: RdfGraph, query: str, *, limit: int = MAX_ROWS) -> Round:
    """Run one query, reporting a failure rather than raising it.

    A model writes a query against a vocabulary it has been told about and not
    shown, so a wrong property name, an unbound prefix and a syntax error are
    ordinary turns rather than exceptional ones. Each comes back as a round
    carrying the message rdflib raised, which is specific enough to correct
    from, and the loop goes on.
    """
    try:
        result = graph.query(query)
        columns, rows, truncated = _rows_of(result, limit)
    except Exception as exc:
        return Round(query=query, error=f"{type(exc).__name__}: {exc}")
    return Round(query=query, columns=columns, rows=rows, truncated=truncated)


def _rows_of(result: Any, limit: int) -> tuple[tuple[str, ...], tuple[dict[str, str], ...], bool]:
    """A result of any query form as named columns.

    ASK and CONSTRUCT are answered as rows too. They are a smaller part of
    what a model writes than SELECT, and refusing them would be refusing a
    correct query.
    """
    if getattr(result, "type", "SELECT") == "ASK":
        return ("ask",), ({"ask": "true" if result.askAnswer else "false"},), False
    if getattr(result, "vars", None):
        columns = tuple(str(name) for name in result.vars)
    else:
        columns = ("subject", "predicate", "object")
    rows: list[dict[str, str]] = []
    truncated = False
    for row in result:
        if len(rows) == limit:
            truncated = True
            break
        values = row if isinstance(row, tuple) else (row,)
        rows.append({name: _short(value) for name, value in zip(columns, values, strict=False)})
    return columns, tuple(rows), truncated


def build_messages(
    question: str,
    rounds: Sequence[Round] = (),
    *,
    enforcement: Any = None,
    max_rounds: int = MAX_ROUNDS,
    max_rows: int = MAX_ROWS,
) -> list[Message]:
    """The turns one round of the loop sends.

    The catalogue is taken off the enforcement condition the extraction ran
    under, entries first and bare identifiers as the fallback, which is what
    :func:`oold.agent.prompts.build_messages` does with the same object. The
    section heading is this module's own, because that one tells a model to
    choose a class for each entity and here nothing is being classified.

    The history is replayed as turns rather than folded into one message: the
    model's own action and the rows it got back are what a provider caches a
    prefix of, and a single rewritten message changes on every round.
    """
    from oold.agent.client import Message

    sections = [_TASK, _SHAPE, _PROJECTION]
    catalogue = _catalogue_section(enforcement)
    if catalogue:
        sections.append(catalogue)
    sections.append(_BUDGET.format(left=max(max_rounds - len(rounds), 0), rows=max_rows))

    messages = [Message(role="system", content="\n\n".join(sections)), Message(role="user", content=question)]
    for round_ in rounds:
        action = {"action": "query", "sparql": round_.query, "answer": ""}
        messages.append(Message(role="assistant", content=json.dumps(action, ensure_ascii=False)))
        messages.append(Message(role="user", content=json.dumps(round_.describe(), ensure_ascii=False)))
    return messages


def _catalogue_section(enforcement: Any) -> str | None:
    """The offered classes as the extraction prompt renders them.

    Read by attribute, so this module does not import the agent package to
    print a list of strings and a caller with nothing to offer passes nothing.
    """
    if enforcement is None:
        return None
    catalogue = getattr(enforcement, "catalogue", None)
    entries = getattr(enforcement, "catalogue_text", None) or (
        tuple(f"- {name}" for name in catalogue) if catalogue else ()
    )
    if not entries:
        return None
    return f"{_CATALOGUE}\n" + "\n".join(entries)


def ask(
    question: str,
    state: GraphState,
    client: ChatClient,
    *,
    enforcement: Any = None,
    max_rounds: int = MAX_ROUNDS,
    max_rows: int = MAX_ROWS,
    strict: bool = True,
) -> Asked:
    """Put one question to the graph and let the model query until it answers.

    ``strict`` enforces the action shape at decode time, because the loop's
    control flow is the parsed action: a reply the loop cannot read is a round
    spent and a question abandoned, where the same schema sent as a hint is
    what an arm with no grammar already demonstrates models answer outside of.

    An identical query twice ends the loop. The rows cannot have changed, so
    the model is circling, and the round it would spend is one the next
    question needs.
    """
    graph = project(state)
    asked = Asked(question=question)
    seen: set[str] = set()

    while len(asked.rounds) < max_rounds:
        messages = build_messages(
            question, asked.rounds, enforcement=enforcement, max_rounds=max_rounds, max_rows=max_rows
        )
        try:
            reply = client.invoke(messages, response_format=ACTION_SCHEMA, strict=strict)
        except Exception as exc:
            asked.stop = CLIENT_FAILED
            asked.error = f"{type(exc).__name__}: {exc}"
            return asked

        action = _action_of(reply)
        if action is None:
            asked.stop = UNREADABLE
            asked.error = f"the model answered {_text_of(reply)[:120]!r}, which names no action"
            return asked

        if action.get("action") == "answer":
            # An answer slot the model left empty is not an answer. Taken as
            # one it would close the question with nothing in it, and the
            # reader would be shown the stop reason of a finished run.
            text = str(action.get("answer") or "").strip()
            if not text:
                asked.stop = UNREADABLE
                asked.error = 'an action of "answer" carried no answer'
                return asked
            asked.answer = text
            asked.stop = ANSWERED
            return asked

        query = str(action.get("sparql") or "")
        key = " ".join(query.split())
        if key in seen:
            asked.stop = REPEATED
            return asked
        seen.add(key)
        if not key:
            asked.rounds.append(Round(query=query, error='an action of "query" carried no query to run'))
            continue
        asked.rounds.append(sparql_query(graph, query, limit=max_rows))

    asked.stop = ROUND_LIMIT
    return asked


def _action_of(reply: Any) -> dict[str, Any] | None:
    """The action a reply carries, whatever the client parsed for itself.

    ``parsed`` where a provider returned it and the text otherwise, read by
    the agent package's own reader so a fenced answer is accepted here exactly
    as it is in an extraction.
    """
    from oold.agent.extraction import parse_json_answer

    parsed = getattr(reply, "parsed", None)
    if not isinstance(parsed, dict):
        parsed = parse_json_answer(_text_of(reply))
    if not isinstance(parsed, dict) or parsed.get("action") not in ("query", "answer"):
        return None
    return parsed


def _text_of(reply: Any) -> str:
    return str(getattr(reply, "text", "") or "")
