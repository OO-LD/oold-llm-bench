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
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from rdflib import RDF, RDFS, SKOS, XSD, Literal, Namespace, URIRef
from rdflib import Graph as RdfGraph

from oold_llm_bench.grading.triples import normalise_property
from oold_llm_bench.playground.graph import ASSERTED_KINDS, GraphState, Node

if TYPE_CHECKING:
    from oold.agent.client import ChatClient, Message

__all__ = [
    "ACTION_SCHEMA",
    "ANSWERED",
    "CLIENT_FAILED",
    "MAX_HISTORY",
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
    "xsd": str(XSD),
}
"""Bound on every projected graph, so a query needs no ``PREFIX`` line.

:meth:`rdflib.Graph.query` resolves prefixes against the graph's own namespace
manager, which means a model that writes ``schema:name`` is answered rather
than refused. A query that declares its own prefixes still works.

``xsd`` is here because the catalogue block writes it: a literal reading in
the offered vocabulary comes out as ``schema:rangeIncludes xsd:string``, and a
prefix shown in the prompt and unbound on the graph is a query the model
writes against what it was told and the store refuses.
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

MAX_HISTORY = 3
"""Earlier questions a follow-up is answered in the context of.

The rows go into the prompt with the queries, because they are what a
follow-up points at: "the one with 200 g" resolves out of the rows or not at
all. That makes an exchange expensive. Measured, one query returning the full
:data:`MAX_ROWS` is about 4,100 characters of rows, so an exchange that spent
all :data:`MAX_ROUNDS` queries is about 24,600 and three of them about 74,000,
beside a described catalogue that can be 73,000 on its own.

Three and not one, because a chain of follow-ups is what a person asks: a
question, what it did not cover, and what that turned up. Three and not ten,
because a question ten back was put to a graph several folds ago, and the rows
it came back with are no longer what the graph holds.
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
- a property is schema: too, under the name the schema declares for it, so schema:requiredQuantity
- a property the schema does not declare keeps the spelling the answer wrote, which is lower case with
  underscores: schema:works_for
- rdfs:label is what the picture calls the node, skos:altLabel what the document called it
- a link between two entities is a schema: property whose object is another node
- skos:closeMatch joins two nodes a person has not yet decided are one thing
- oold:kind is "entity" for something an answer reported and "missing" for something a link named and no
  answer ever reported

Binding nothing reads exactly like the graph not holding the fact. A relation that carries a qualifier
of its own is a node rather than an edge, and such a node usually has no name, because it is not a
thing: follow the ranges in the catalogue below, where the property reaching the object is declared on
the class the first property ranges over, and join in as many steps as they say.

Ask the graph what it holds rather than assuming it: an answer may have written a property no class
declares, and an entity may carry a class, no class, or one nothing else uses."""
"""What the projection does, said once, where the catalogue cannot say it.

The middle paragraph used to spell the two-step join out as a pattern to
copy, because the catalogue was a list of property names and a chain of two
properties was not derivable from it. :func:`_catalogue_section` now declares
every range, so ``schema:supply schema:rangeIncludes schema:HowToSupply``
beside ``schema:item schema:domainIncludes schema:HowToSupply`` is the chain,
written once per property instead of described in prose that fits one shape.

What is left is the part no schema states: that a query binding nothing looks
the same as a graph holding nothing, and that an intermediate node usually
carries no name to recognise it by.
"""

_BINDINGS = "These prefixes are bound on the graph, so a query runs without declaring them:\n" + "\n".join(
    f"PREFIX {prefix}: <{namespace}>" for prefix, namespace in PREFIXES.items()
)
"""The bindings written out, rather than named and left to be guessed.

The graph answers a query that declares no prefix because
:func:`project` binds them on it, which makes every query in the chat one that
does not run anywhere else. A reader copying one into a triple store needs
every one of these lines, and a model asked to write schema.org is owed the
namespace it is writing against.
"""

_CATALOGUE = (
    "The vocabulary the extraction was offered, as Turtle, in the spelling the graph holds it under. "
    "schema:domainIncludes and schema:rangeIncludes rather than rdfs:domain and rdfs:range, because a "
    "property here is declared on several classes and reaches several. A range that is a class is a node "
    "to join to, so a chain of two properties is readable off the ranges; a range that is xsd: says what "
    "the value means and not how the store types it, which is a plain literal throughout. "
    "What was offered is not what an answer used:"
)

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


def project(state: GraphState, vocabulary: Mapping[str, str] | None = None) -> RdfGraph:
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

    ``vocabulary`` maps a graph's property key back to the name the schema
    declares, and is a plain mapping rather than a collection to read it out
    of: the projection is the half of this module that needs no model, no
    interface and no corpus, and asking it for a
    :class:`~oold_llm_bench.playground.corpora.SchemaCorpus` would mean a
    generated schema module on disk to project five triples in a test.
    :func:`~oold_llm_bench.playground.corpora.declared_properties` builds one
    from a loaded collection.
    """
    graph = RdfGraph()
    for prefix, namespace in PREFIXES.items():
        graph.bind(prefix, namespace)
    declared = vocabulary or {}

    for node in state.nodes.values():
        if node.kind not in ("entity", "missing"):
            continue
        subject = _iri(node.id)
        graph.add((subject, KIND, Literal(node.kind)))
        if node.label:
            graph.add((subject, RDFS.label, Literal(node.label)))
        if node.class_path:
            graph.add((subject, RDF.type, SCHEMA[quote(node.class_path, safe="")]))
        for predicate, value in _literals_of(node, declared):
            graph.add((subject, predicate, Literal(value)))

    for edge in state.edges.values():
        if edge.kind == "closeMatch":
            graph.add((_iri(edge.source), SKOS.closeMatch, _iri(edge.target)))
        elif edge.kind in ASSERTED_KINDS:
            graph.add((_iri(edge.source), _property(edge.label, declared), _iri(edge.target)))
    return graph


def _property(key: str, declared: Mapping[str, str]) -> URIRef:
    """One property as a term, under the name the schema declares for it.

    The graph keys a property the way the grader does, which folds case and
    separators, so ``requiredQuantity`` is held as ``required_quantity`` and
    minting the term from the key gave ``https://schema.org/required_quantity``:
    a term schema.org does not have. A query written in schema.org's own
    vocabulary then bound nothing and raised nothing, which in SPARQL reads as
    the graph not holding the value rather than as the name being wrong.

    A key the vocabulary does not declare keeps its spelling. An answer is
    free to write a property no class has, and inventing a camel-case term for
    it would be this module guessing at a name instead of the model.
    """
    return SCHEMA[quote(declared.get(key, key), safe="")]


def _literals_of(node: Node, declared: Mapping[str, str]) -> list[tuple[URIRef, str]]:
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
        predicate = SKOS.altLabel if key == "mention" else _property(key, declared)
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
    history: Sequence[Asked] = (),
    vocabulary: Mapping[str, str] | None = None,
    max_rounds: int = MAX_ROUNDS,
    max_rows: int = MAX_ROWS,
    max_history: int = MAX_HISTORY,
) -> list[Message]:
    """The turns one round of the loop sends.

    The catalogue is taken off the enforcement condition the extraction ran
    under, entries first and bare identifiers as the fallback, which is what
    :func:`oold.agent.prompts.build_messages` does with the same object. It is
    rendered as terms rather than as that prose, because the question this
    prompt asks is which names a query may use: see :func:`_catalogue_section`.

    The history is replayed as turns rather than folded into one message: the
    model's own action and the rows it got back are what a provider caches a
    prefix of, and a single rewritten message changes on every round.

    ``history`` is the questions this chat asked before, in the same turns:
    the question, every query it spent with its rows, and the answer it
    reached. Only the ones that reached an answer, and only the last
    :data:`MAX_HISTORY` of those. A question that ran out of rounds is a model
    circling, and replaying the circle in front of the next question invites
    the same one.
    """
    from oold.agent.client import Message

    sections = [_TASK, _SHAPE, _PROJECTION, _BINDINGS]
    catalogue = _catalogue_section(enforcement, vocabulary or {})
    if catalogue:
        sections.append(catalogue)
    sections.append(_BUDGET.format(left=max(max_rounds - len(rounds), 0), rows=max_rows))

    messages = [Message(role="system", content="\n\n".join(sections))]
    answered = [past for past in history if past.answer is not None]
    for past in answered[-max_history:] if max_history > 0 else []:
        messages.append(Message(role="user", content=past.question))
        messages += _replayed(past.rounds)
        finished = {"action": "answer", "sparql": "", "answer": past.answer}
        messages.append(Message(role="assistant", content=json.dumps(finished, ensure_ascii=False)))
    messages.append(Message(role="user", content=question))
    return messages + _replayed(rounds)


def _replayed(rounds: Sequence[Round]) -> list[Message]:
    """The queries of one question and what the graph answered, as turns."""
    from oold.agent.client import Message

    messages: list[Message] = []
    for round_ in rounds:
        action = {"action": "query", "sparql": round_.query, "answer": ""}
        messages.append(Message(role="assistant", content=json.dumps(action, ensure_ascii=False)))
        messages.append(Message(role="user", content=json.dumps(round_.describe(), ensure_ascii=False)))
    return messages


_LITERAL_RANGES: dict[str, str] = {
    "text": "string",
    "number": "decimal",
    "integer": "integer",
    "boolean": "boolean",
    "date": "date",
    "datetime": "dateTime",
    "time": "time",
    "duration": "duration",
    "url": "anyURI",
    "email": "string",
    "enum": "string",
}
"""The readings a literal slot is written with, and the XSD type each becomes.

Eleven, which is every member of
:class:`~oold_llm_bench.corpus.schemaorg.Kind`, because
:func:`~oold_llm_bench.corpus.schemaorg.catalogue_entry` writes
``slot.kind.value`` into the bracket and nothing else can appear there. Taken
off the enum rather than guessed from the entries: measured over the nine
classes of the demonstration set, the readings that occur are `text`, `url`,
`number`, `date`, `integer`, `enum`, `datetime`, `boolean`, `email`, `duration`
and `time`, and a list written from one catalogue would be short the day
another one is offered.

``number`` is `xsd:decimal` and not `xsd:double`, because a generated value is
written with two places and a decimal reads back as what the document said.
Two readings have no XSD type of their own and are `xsd:string`: `email`,
which XSD has no datatype for, and `enum`, which is a closed member list and
not a datatype at all. The members are dropped with it. One enumerated slot of
`CreativeWork` lists seventeen of them on one line, and a catalogue that goes
into every prompt cannot carry the closed sets of every slot it names.

What the store holds is a plain literal in every case, which
:data:`_CATALOGUE` says beside the block: a range here is what the value means
and not a datatype a query may match on.
"""

_PROPERTY_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*\(|:\s|\s*->)")
"""A catalogue entry's property lines, which are a name and then its reading.

Two shapes, and taking only the first one dropped every relation the graph
has. A literal slot is written ``name (text)``; a link or an embedded object
carries its description first, ``step: A single step item ... (link:
HowToStep)``. Matching on a bracket straight after the name took the 80
literal slots of a `HowTo` and none of `supply`, `step`, `author` or
`material`, so a question about what a recipe uses was asked against a
vocabulary with no way to say "uses". The model answered by scanning every
string in the store for the word instead, and reported one recipe where the
graph held two.

Still strict about the name, so a class description is not read as a
declaration: ``Reference documentation for application programming interfaces
(APIs).`` has a bracket in it too, and only a line whose first token is an
identifier followed by a bracket, a colon or an arrow is a property.
"""

_READING = re.compile(
    r"\((?:(" + "|".join(_LITERAL_RANGES) + r")|(link|nested):\s*([^()]*))\)|->\s*([A-Za-z][\w, ]*?)\s*$"
)
"""The range of one property line, which is the last bracket on it.

The last and not the first. A description reaches the entry ahead of the
reading and carries brackets of its own: ``step: A single step item (as
HowToStep, text, document, video, etc.) or a HowToSection. (link: HowTo)``
would be read as ranging over `as HowToStep` by a pattern that stopped at the
first one. Counted over the demonstration set, 547 of the 1,757 bracketed
groups in those nine entries are prose and 1,210 are readings.

Not anchored to the end either, because an enumerated slot writes its members
after the bracket: ``digitalSourceType (enum): AlgorithmicMediaDigitalSource,
...``, and at the top of an entry ``(enum) one of: ...``.

The arrow is the fourth form and the only one no generated catalogue writes.
It is what a hand-written entry uses, ``worksFor -> Organization``, and
reading it costs one alternative.
"""

_PARENT = "extends:"
"""An entry line that looks like a declaration and is the class hierarchy.

``extends: CreativeWork`` names the parent, and the same rule that lets a link
in by its colon would otherwise read it as a property called `extends`. With
the ranges written out it has somewhere to go rather than being dropped: the
graph types a node by the class an answer claimed, so a question about
procedures reaches a recipe only through what that class is under.
"""

_INCOMING = "reached by:"
"""An entry line that looks like a declaration and is already stated.

``reached by: Event.subEvent, HowTo.step.recordedAt, ...`` is incoming edges,
written as paths rather than as terms, and every one of them is a property
some other entry declares with the domain it is declared on. Rendered here it
would be the same statements a second time in a notation that is not Turtle.
"""

_NESTED_INDENT = 2
"""Spaces a described class's own properties sit at, and the step inwards.

:func:`~oold_llm_bench.corpus.schemaorg._nested_block` writes the properties
of an embedded object's class under the line naming it, indented. So an
indented line is a declaration on the class that line ranges over and not on
the class at the head of the entry: `item` sits under `supply` and belongs to
`HowToSupply`, which is exactly the hop a recipe reaches an ingredient
through. Read flat, all 359 properties of the demonstration set came out
declared on the nine classes at the heads of the entries, so `HowTo` appeared
to hold `item` directly and the store did not.
"""


def _catalogue_section(enforcement: Any, declared: Mapping[str, str]) -> str | None:
    """The offered vocabulary as Turtle a query can be written against.

    Not as the extraction prompt renders it, which is what this was. That
    prose is written for choosing a class for an entity; here the model is
    writing SPARQL against a store, and what it needs is which names it may
    put in a query, how they are spelled there, and what they reach. Shown
    ``requiredQuantity`` in prose while the store held ``required_quantity``,
    a correct query bound nothing and said nothing about why, which is the
    same failure from the other end.

    Read off the extraction's own catalogue and not off a second list, so what
    the question is told was offered is what was offered. Read by attribute,
    so this module does not import the agent package to print a list of
    strings, and a caller with nothing to offer passes nothing.
    """
    if enforcement is None:
        return None
    entries = getattr(enforcement, "catalogue_text", None)
    catalogue = getattr(enforcement, "catalogue", None)
    if entries:
        block = _turtle(entries, declared)
    elif catalogue:
        block = "\n".join(f"{_class_term(name)} a rdfs:Class ." for name in catalogue)
    else:
        return None
    return f"{_CATALOGUE}\n{block}" if block else None


def _turtle(entries: Sequence[str], declared: Mapping[str, str]) -> str:
    """Every described class and every property they declare, as statements.

    Grouped by property and not by class, measured on size: one statement per
    property carrying all its domains is 48,102 characters over the
    demonstration set, and the same content with a statement per class and
    property pair is 82,865, because a property on 37 classes repeats its
    ranges 37 times. The flat list of names this replaces was 12,348, so the
    ranges cost 3.9 times what the names did and this block goes into every
    prompt.

    What grouping by property gives up is which range belongs with which
    domain, for a property declared twice over different classes. `step` is
    the one in the demonstration set, a link to `HowTo` on one line and an
    embedded `HowToSection` or `HowToStep` on another, and the pairing is lost
    in a union of three ranges. Grouping the other way would keep it, at
    34,763 characters for that one property.
    """
    classes: dict[str, list[str]] = {}
    properties: dict[str, tuple[list[str], list[str]]] = {}
    for entry in entries:
        _read_entry(entry, classes, properties, declared)
    lines = [_class_statement(name, parents) for name, parents in classes.items()]
    lines += [_property_statement(term, *held) for term, held in properties.items()]
    return "\n".join(line for line in lines if line)


def _read_entry(
    entry: str,
    classes: dict[str, list[str]],
    properties: dict[str, tuple[list[str], list[str]]],
    declared: Mapping[str, str],
) -> None:
    """One described class, folded into the classes and properties so far.

    Written into the caller's two dicts rather than returned and merged,
    because a property is declared by several entries and the statement is one
    per property: over the demonstration set `name` comes out on 37 of the 39
    classes the nine entries name between them.
    """
    lines = entry.splitlines()
    head = lines[0].strip().removeprefix("- ") if lines else ""
    name = head.split(":", 1)[0].split()[0] if head.split() else ""
    if not name:
        return
    classes.setdefault(name, [])
    owners: dict[int, tuple[str, ...]] = {_NESTED_INDENT: (name,)}
    for raw in lines[1:]:
        text = raw.strip()
        if not text:
            continue
        indent = len(raw) - len(raw.lstrip())
        holders = owners.get(indent, (name,))
        if text.startswith(_PARENT):
            for holder in holders:
                _merge(classes.setdefault(holder, []), _listed(text[len(_PARENT) :]))
            continue
        if text.startswith(_INCOMING):
            continue
        declaration = _declaration(text)
        if declaration is None:
            continue
        prop, ranges, nested = declaration
        domains, reaches = properties.setdefault(_property_term(prop, declared), ([], []))
        for holder in holders:
            classes.setdefault(holder, [])
            _merge(domains, [_class_term(holder)])
        _merge(reaches, ranges)
        if nested:
            owners[indent + _NESTED_INDENT] = nested


def _declaration(text: str) -> tuple[str, list[str], tuple[str, ...]] | None:
    """One line as a property, what it ranges over, and what it embeds.

    ``None`` for a line that declares nothing, which is a class description,
    a blank or anything else prose can be. Both halves have to agree: a line
    naming an identifier and carrying no reading is a sentence that begins
    with one word, and a reading with no name in front of it is a bracket in
    a description.
    """
    named = _PROPERTY_LINE.match(text)
    if named is None:
        return None
    found = list(_READING.finditer(text))
    if not found:
        return None
    kind, relation, reaches, arrow = found[-1].groups()
    if kind:
        return named.group(1), [_short(XSD[_LITERAL_RANGES[kind]])], ()
    ranges = tuple(_listed(reaches if reaches is not None else arrow or ""))
    return named.group(1), [_class_term(one) for one in ranges], ranges if relation == "nested" else ()


def _class_statement(name: str, parents: Sequence[str]) -> str:
    """One class, and what it is under where an entry said so.

    Every class at the head of an entry, and every class an embedded object
    stands for. `HowToSupply` is one of the second kind: never offered as a
    class to choose, and what the graph types the node between a recipe and an
    ingredient as, so a query that cannot name it cannot ask the question.
    """
    said = f"{_class_term(name)} a rdfs:Class"
    if parents:
        said += " ; rdfs:subClassOf " + ", ".join(_class_term(one) for one in parents)
    return said + " ."


def _property_statement(term: str, domains: Sequence[str], ranges: Sequence[str]) -> str:
    """One property, every class it is declared on and everything it reaches.

    ``schema:domainIncludes`` and ``schema:rangeIncludes`` rather than
    ``rdfs:domain`` and ``rdfs:range``. schema.org declares its own two for
    the reason this catalogue needs them: in the demonstration set `item` is
    declared on four classes and ranges over nine, and under RDFS semantics
    that would make every subject of `item` an instance of all four and every
    object an instance of all nine.
    """
    said: list[str] = []
    if domains:
        said.append(f"schema:domainIncludes {', '.join(domains)}")
    if ranges:
        said.append(f"schema:rangeIncludes {', '.join(ranges)}")
    return f"{term} " + " ; ".join(said) + " ." if said else ""


def _listed(text: str) -> list[str]:
    return [one.strip() for one in text.split(",") if one.strip()]


def _merge(held: list[str], found: Sequence[str]) -> None:
    """Append what is not there, keeping the order the entries wrote it in."""
    held.extend(one for one in found if one not in held)


def _class_term(name: str) -> str:
    return _short(SCHEMA[quote(name, safe="")])


def _property_term(name: str, declared: Mapping[str, str]) -> str:
    """One declared property as the graph holds it.

    Through the same two steps the projection mints a term with, so the list
    cannot say one spelling while the store holds another: the name is folded
    the way the graph keys it, then given back whatever the vocabulary
    declares for that key.
    """
    return _short(_property(normalise_property(name), declared))


def ask(
    question: str,
    state: GraphState,
    client: ChatClient,
    *,
    enforcement: Any = None,
    history: Sequence[Asked] = (),
    vocabulary: Mapping[str, str] | None = None,
    max_rounds: int = MAX_ROUNDS,
    max_rows: int = MAX_ROWS,
    max_history: int = MAX_HISTORY,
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

    ``history`` is what this chat asked before, and is read and never written:
    a question is one exchange and whoever is holding the conversation decides
    what becomes of it. The round budget is this question's own, so a
    follow-up gets its own six queries rather than inheriting a spent chain.

    ``vocabulary`` is what the projection names a property by, and what the
    catalogue in the prompt is listed in: the two are one argument because a
    prompt naming terms the store does not hold is the failure this exists to
    prevent. Without one the graph holds the keys the grader folded, and the
    catalogue says so.
    """
    graph = project(state, vocabulary)
    asked = Asked(question=question)
    seen: set[str] = set()

    while len(asked.rounds) < max_rounds:
        messages = build_messages(
            question,
            asked.rounds,
            enforcement=enforcement,
            history=history,
            vocabulary=vocabulary,
            max_rounds=max_rounds,
            max_rows=max_rows,
            max_history=max_history,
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
