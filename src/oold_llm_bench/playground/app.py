"""The interface: a document goes in, a graph and four read-outs come out.

The graph is the part a person looks at and the read-outs are the part that
makes this an evaluation tool rather than a demo. An answer that looks right
in a picture can still have been scored against a schema a quarter of which
never reached the model, repaired twice, and still be invalid; none of that is
visible in the answer and all of it is visible here.

Panel and panelini are imported inside the functions that use them and never
at module scope, so importing this module costs nothing and the benchmark
stays installable without either. This is the only module in the package that
needs them at all.

The app publishes its own state into the DOM under ``data-testid``. A test
that read pixels could only say that something rendered; reading the node and
edge sets back out is what lets it say that the right thing rendered.
"""

from __future__ import annotations

import asyncio
import html
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from oold_llm_bench.config.models import entry_for
from oold_llm_bench.playground.ask import CLIENT_FAILED, Asked, ask
from oold_llm_bench.playground.corpora import (
    ALL_CLASSES,
    CORPORA,
    DEMO_CLASSES,
    SchemaCorpus,
    TaskLibrary,
    catalogue_sets,
    declared_properties,
    is_scoreable,
    load_schemaorg,
)
from oold_llm_bench.playground.graph import VIS_OPTIONS, Diff, GraphState, build_graph, links_of
from oold_llm_bench.playground.identity import DEFER, MERGE, Judge, ModelJudge, action_for
from oold_llm_bench.playground.panels import (
    cost_rows,
    cost_total,
    document_yaml,
    plain_identity,
    plain_summary,
    schema_rows,
    score_rows,
    session_call_rows,
    validation_rows,
)
from oold_llm_bench.playground.replay import ReplayClient
from oold_llm_bench.playground.session import (
    ORCHESTRATIONS,
    Options,
    Outcome,
    RunProgress,
    arm_names,
    build_cell,
    model_names,
    run_once,
)
from oold_llm_bench.runner.adapter import build_enforcement
from oold_llm_bench.runner.arms import UNION_STRICT_ARM
from oold_llm_bench.tasks.models import TaskRecord

if TYPE_CHECKING:
    from oold.agent.client import ChatClient

__all__ = ["Playground", "build_app", "serve", "zen_requested"]

REPLAY = "replay (offline)"
PROVIDER = "provider (calls the model)"

NO_JUDGE = "none (only exact agreement merges)"

EXAMPLE = (
    "The entry is an image file named Harbour At Dusk, 2.4 MB in size, "
    "and its caption refers to the record of Calder Wynn, a video file "
    "of 00:04:12 uploaded on 2024-03-18."
)

QUESTION_EXAMPLE = "Which file does the caption refer to, and how long is it?"
"""What the question box offers, which is a question about the example.

The two boxes are read together: one holds a document and the other holds
something to ask about what that document drew, so a placeholder about an
unrelated subject would read as a second task rather than as the next step.
"""

NOTHING_TO_ASK = (
    "Nothing has been extracted yet, so there is nothing to query. "
    "Send a document on the other tab first, then ask about what it drew."
)
"""Said instead of asking, where the graph holds nothing.

A question against an empty projection is answerable: every query returns no
rows and the model concludes the graph is empty, for the price of a call. The
reader is owed the sentence rather than the bill.
"""

ASK_UNDER_REPLAY = (
    "Offline replay answers from a task's own ground truth and has no answer to a question. "
    "Choose the provider client to ask the graph."
)
"""Said instead of asking, where the client answers from a recording.

:class:`~oold_llm_bench.playground.replay.ReplayClient` reads a prompt for
which extraction step it is and answers that step from the expectation. Handed
the action shape a question is asked under it matches none of them and returns
an object with no action in it, which the loop reports as an unreadable reply:
a stop reason about the model, for a question nothing was wrong with.
"""

STATE_PANE_HEIGHT = 220
STATE_STYLE = "display:block;white-space:pre;overflow:auto;max-height:190px;font-size:11px;line-height:1.35;tab-size:2"
"""The read-out's own box, written on the element.

Inline because the interface ships no stylesheet: every other read-out is
plain HTML with a class on it for the tests, and one rule in a file of its own
would be a second place to look for the look of one element.
"""

DESCRIBABLE_CLASSES = 60
"""How many classes may be described before the catalogue is listed instead.

A describing catalogue states each class and the properties it declares, and
schema.org's larger classes run to well over a thousand tokens apiece. Every
class described is the whole collection: 906 classes measured 3.8 million
characters, near a million tokens, against a 200,000 ceiling. The same 906
listed by name is 16,000 characters. Sixty described is 73,000.

A paste is never trimmed, deliberately, because which classes a pasted
document needs cannot be known from a placeholder expectation and a count is
the wrong control for that: the named sets are. So the two defaults meet at a
request no provider will take, and the honest way out is to keep every class
on offer and stop describing them, rather than to drop classes the document
may be about.
"""

DEMO_ARM = UNION_STRICT_ARM
"""The arm zen mode runs, which is the one that can express a relation.

The flat form enumerates every property of every offered class into a single
object, so a value belongs to no class in particular and an object-valued
property has nowhere to put its object. Asked for a procedure and the things
it consumes, it answered four entities and no edges at all. The union gives
each class its own branch, which is what `supply -> HowToSupply{item,
requiredQuantity}` needs in order to exist, and it is the arm every graph
figure in this repository was measured under.

Zen and not everywhere: a union constraint needs one branch per offered class
and refuses the request where the task carries none, which several of the
corpora this interface can load do.

Strict, and that half was found the hard way. Under the hinted form the
schema goes in the request and nothing rejects an answer outside it: one
pancake recipe came back with `material` and `item` on the procedure, neither
in its branch and neither offered to the property step, so a `HowTo` was
declared to be made of flour and to be an ingredient of itself. The strict
rung is registered beside the hinted one rather than replacing it, so no
recorded cell changes meaning.
"""

DEMO_MODEL = "DeepSeek-V4.1-Flash"
"""The model zen mode runs: the fastest that builds the relation, and open.

Eleven models, one pasted recipe, same catalogue, arm and orchestration.
Seconds for the whole three-call orchestration, and the supplies, items and
amounts each graph carried:

    DeepSeek-V4.1-Flash       7.0   3 / 3 / 3
    claude-sonnet-5-5         7.9   3 / 3 / 3
    gpt-6.1-sol               8.1   3 / 3 / 3
    claude-haiku-5-5         11.9   3 / 3 / 3
    gpt-5-mini               41.6   3 / 3 / 3
    gpt-5-nano               44.4   3 / 3 / 0
    gpt-6-luna               12.5   0 / 0 / 0
    claude-haiku-4-5          9.6   0 / 0 / 0
    llama-3.3-70b-instruct    9.3   0 / 0 / 0
    claude-sonnet-5         375.6   timed out
    mistral-small-2603      181.0   timed out

The split is the generation and not the vendor: every 5-5, 6.1 and V4.1 model
builds the relation and the older ones draw the ingredients with nothing
joining them. It also corrects what was recorded here before, that both
Claude models assert no edges under a binding grammar. That holds for
`claude-haiku-4-5` and `claude-sonnet-5` and not for their successors.

A demonstration waits on this, so speed is a property of it and not a detail:
the four that work are five times faster than the model this used to name.
Open weights beside that, because a demonstration someone can run themselves
is worth more than one tied to an account.

One document per model, so this separates "builds the relation" from "does
not" and nothing finer. `gpt-5-nano` returned 0 supplies on one run of the
identical call and 3 on the next, which is what one sample is worth.
"""

ASK_MODEL = "gpt-5-mini"
"""The model the ask tab queries with, which is not the one that extracts.

Writing SPARQL over the graph and reading a document into one are different
jobs, and the models are not ranked the same way on them. One graph of 19
nodes, one question, one prompt, five askers:

    gpt-5-mini            1 round   no string scan, traversed supply   right
    claude-sonnet-5-5     2 rounds  1 scan                             right
    gpt-6.1-sol           2 rounds  1 scan                             right
    claude-haiku-5-5      2 rounds  2 scans                            right
    DeepSeek-V4.1-Flash   3 rounds  2 scans, 1 syntax error            wrong

`gpt-5-mini` answered in a single query by following `schema:supply` and
`schema:item`, where the rest found their way by matching strings.
`DeepSeek-V4.1-Flash` is the fastest extractor there is here and the weakest
asker of the five: it reported that the graph holds no recipes, and it holds
two. So the two steps take different models.

Not part of a condition. A question is an affordance of this interface and
never a cell of a grid, so this is a constant here rather than a field on
``Options``: nothing a run records depends on it.

One question against one graph, like every other figure in this file, so it
separates right from wrong and nothing finer.
"""

DEMO_SETS = (DEMO_CLASSES,)
"""The named sets zen mode offers a pasted document.

Not `all`, which is 906 classes and cannot be described, and not the branch
sets either: Person with Organization, Place and CreativeWork is 427 classes,
and capping that to twenty-five takes them in alphabetical order and holds
none of the seven a demonstration needs. Measured.
"""

PROGRESS_MS = 300
"""How often the status line asks the run which step it is on.

Fast enough that a step is on screen for most of the time it runs and slow
enough that a document held open all afternoon is not redrawing the one
element four times a second. The question is a set lookup over a list in
memory, so the cost is the republish and not the asking.
"""


def _table(rows: list[dict[str, Any]], *, empty: str) -> str:
    """One read-out as a table, escaped, with no dependency on pandas."""
    if not rows:
        return f'<p class="pg-empty">{html.escape(empty)}</p>'
    columns = list(rows[0])
    head = "".join(f"<th>{html.escape(str(name))}</th>" for name in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row.get(name, '')))}</td>" for name in columns) + "</tr>"
        for row in rows
    )
    return f"<table class='pg-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def state_html(state: GraphState) -> str:
    """The graph as data, so a test asserts on it instead of on pixels.

    The turn count is an attribute of its own. A second submission leaves the
    status at ``done`` from the first one, so a test waiting on the status
    alone would read the previous answer back and pass on it.

    Indented and scrolled rather than handed to a JSON widget. The payload has
    to stay inside this element, because the attributes here and the text in
    it are what the end-to-end test reads the graph out of and a widget of its
    own would carry neither. On one line it ran off the panel with nothing in
    the graph at all, so the box is bounded in both directions and scrolls.
    """
    payload = json.dumps(state.describe(), indent=2, sort_keys=True)
    return (
        f'<div data-testid="graph-state" data-nodes="{len(state.nodes)}" '
        f'data-edges="{len(state.edges)}" data-turns="{state.turn}">'
        f'<code style="{STATE_STYLE}">{html.escape(payload)}</code></div>'
    )


class Playground:
    """One session: the widgets, the graph state, and the last outcome."""

    def __init__(
        self,
        corpus: SchemaCorpus,
        *,
        options: Options | None = None,
        client_for: Any = None,
        task_count: int = 12,
        zen: bool = False,
        library: TaskLibrary | None = None,
    ) -> None:
        import panel as pn

        self.pn = pn
        self.corpus = corpus
        self.library = library if library is not None else TaskLibrary(corpus, count=task_count)
        """Where the documents the selector offers are drawn and kept.

        Handed in by :func:`serve`, which draws them before the server accepts
        a connection, and built here for a caller that has only this session.
        It owns ``task_count``, so a shared library and a session asking for a
        different number cannot disagree about how long the list is."""
        self.options = options or Options()
        self.client_for = client_for or default_client
        self.value_classes = frozenset(cls.name for cls in corpus.classes if cls.written_inside)
        """What the loaded profile says is written inside something else.

        Read from the corpus the session was built with, so the judge is held
        to the same entity boundary the extraction was offered. A second
        profile moves both together or neither."""
        self.vocabulary = declared_properties(corpus.classes)
        """The declared name of every property, by the key the graph holds it under.

        Read from the same corpus for the same reason: what a question is
        answered against is the vocabulary the extraction was offered, and a
        name from another collection would be a term this graph has no triple
        under.

        One map for the two places a property is read rather than a key. A
        question is put in schema.org's own spelling and the picture draws the
        same spelling on the edge, so a reader who asks about `requiredQuantity`
        asks about the line they can see."""
        self.state = GraphState(value_classes=self.value_classes, vocabulary=self.vocabulary)
        self.tasks: list[TaskRecord] = []
        self.loaded: TaskRecord | None = None
        """The corpus task whose document is in the box.

        Kept so a document that was loaded rather than typed keeps its ground
        truth. A submission that no longer matches it is a pasted document,
        and a pasted document has no answer to score against."""
        self.outcome: Outcome | None = None
        self.task_count = self.library.count
        self.call_log: list[dict[str, Any]] = []
        """Every call made this session, oldest first, across every turn.

        Appended to and never replaced, unlike the cost table beside it: that
        one is one turn's bill, and this is the session's history of what was
        asked, so a reader can scroll back through it after the turn that made
        a call is no longer the current one.
        """
        self.asked: list[Asked] = []
        """Every question this session put to the graph, oldest first.

        Here and not in :mod:`~oold_llm_bench.playground.ask`, because a
        conversation belongs to the tab it is held in: that module is a pure
        loop a test drives without a server, and a store of its own would be
        one history for every browser tab the server is holding. Here and not
        on the chat widget either, because what the widget keeps is rendered
        markdown, and reading a question back out of its own table of rows
        would be parsing what was written for a reader.

        Apart from :attr:`chat`, which holds the documents. The two tabs are
        two conversations about one graph, and a document is not an answer to
        a question about it.
        """
        self._build_widgets(zen=zen_requested(zen))
        self._load_tasks()

    def _build_widgets(self, *, zen: bool = False) -> None:
        pn = self.pn
        from panelini.panels.visnetwork import VisNetwork

        # Zen is a demonstration, and the choices a demonstration needs are
        # not the ones a reader comparing arms needs. Three of them differ,
        # and all three are hidden, so a default that is wrong here is wrong
        # with nothing on screen to say so.
        #
        # The client calls the model, because a graph drawn from a recorded
        # answer is a picture of a past run. The judge is asked, because
        # whether two entities are one is the question the second turn of a
        # conversation raises and the only answer offline is "no". And the
        # orchestration is the whole pipeline, because the status line names
        # the step it is on and `segmented` has no steps to name.
        #
        # An explicit `--orchestration` still wins: only the dataclass default
        # is replaced, so a caller who asked for one gets it.
        chosen = self.options.orchestration
        if zen and chosen == _default_orchestration():
            chosen = "multi_step"
        self.orchestration = pn.widgets.Select(
            name="Orchestration",
            options=list(ORCHESTRATIONS),
            value=chosen,
            css_classes=["pg-orchestration"],
        )
        arm = DEMO_ARM if zen and self.options.arm == _default_arm() else self.options.arm
        self.arm = pn.widgets.Select(name="Arm", options=list(arm_names()), value=arm)
        offered_models = list(model_names())
        model = self.options.model
        if zen and model == _declared("model") and DEMO_MODEL in offered_models:
            model = DEMO_MODEL
        self.model = pn.widgets.Select(name="Model", options=offered_models, value=model, css_classes=["pg-model"])
        # Named sets and not a count. Twenty-five of 122 leaves the answer in
        # or out by accident; the sets are the ontology's own branches, so a
        # reader asks for Person and Organization rather than for a number.
        # Several at once, because a sentence does not stay inside one branch.
        self.sets = catalogue_sets(self.corpus)
        # Zen replaces `all` and nothing else: a caller who named sets gets
        # them. `all` is 906 classes, which is the one choice a described
        # catalogue cannot carry, and zen hides the picker that would fix it.
        offered = self.options.catalogue_set
        if zen and tuple(offered) == (ALL_CLASSES,):
            offered = DEMO_SETS
        self.catalogue_choice = pn.widgets.MultiSelect(
            name="Catalogue (pasted documents)",
            options=[f"{name} ({len(members)})" for name, members in self.sets.items()],
            value=[self._set_label(name) for name in offered if name in self.sets],
            size=8,
            css_classes=["pg-catalogue"],
        )
        self.shortlist_k = pn.widgets.IntInput(name="Shortlist k", value=self.options.shortlist_k, start=1, end=10)
        self.client_choice = pn.widgets.Select(
            name="Client",
            options=[REPLAY, PROVIDER],
            value=PROVIDER if zen else REPLAY,
            css_classes=["pg-client"],
        )
        self.judge_choice = pn.widgets.Select(
            name="Identity judge",
            options=[NO_JUDGE, *model_names()],
            # The extraction model, where zen asked for a judge and the
            # options named none: one configured provider then serves both,
            # and a demonstration that needs a second key is a demonstration
            # that does not start.
            value=self.options.judge_model or (self.options.model if zen else NO_JUDGE),
            css_classes=["pg-judge"],
        )
        self.show_classes = pn.widgets.Checkbox(name="Draw class nodes", value=False)
        self.auto_merge_toggle = pn.widgets.Checkbox(
            name="Auto-merge exact match",
            value=True,
            css_classes=["pg-auto-merge-exact-match"],
        )
        self.embed_nested_toggle = pn.widgets.Checkbox(
            name="Offer object slots",
            value=False,
            css_classes=["pg-embed-nested"],
        )

        self.corpus_choice = pn.widgets.Select(
            name="Corpus", options=list(CORPORA), value=CORPORA[0], css_classes=["pg-corpus"]
        )
        self.task_choice = pn.widgets.Select(name="Task", options=[], css_classes=["pg-task"])
        self.load_button = pn.widgets.Button(name="Load task", button_type="primary", css_classes=["pg-load"])
        self.reset_button = pn.widgets.Button(name="Clear graph", css_classes=["pg-reset"])
        # Beside the chat and not with the other buttons, because zen mode
        # hides that column whole and this is the one control a demo still
        # reaches for once the condition is settled.
        self.zen_toggle = pn.widgets.Checkbox(name="Zen mode", value=zen, css_classes=["pg-zen"])
        self.corpus_choice.param.watch(lambda event: self._load_tasks(), "value")
        self.zen_toggle.param.watch(lambda event: self._apply_zen(), "value")
        self.load_button.on_click(self._on_load)
        self.reset_button.on_click(self._on_reset)

        self.vis = VisNetwork(nodes=[], edges=[], options=VIS_OPTIONS, sizing_mode="stretch_both", min_height=420)

        self.chat = pn.chat.ChatInterface(
            callback=self._on_message,
            user="You",
            show_rerun=False,
            show_undo=False,
            show_timestamp=False,
            show_reaction_icons=False,
            show_button_name=True,
            callback_exception="verbose",
            widgets=pn.widgets.TextAreaInput(placeholder=EXAMPLE, auto_grow=True, rows=3),
            sizing_mode="stretch_both",
            min_height=320,
        )
        self.ask_chat = pn.chat.ChatInterface(
            callback=self._on_question,
            user="You",
            show_rerun=False,
            show_undo=False,
            show_timestamp=False,
            show_reaction_icons=False,
            show_button_name=True,
            callback_exception="verbose",
            widgets=pn.widgets.TextAreaInput(placeholder=QUESTION_EXAMPLE, auto_grow=True, rows=3),
            sizing_mode="stretch_both",
            min_height=320,
        )
        # A container of its own and not a tenth read-out tab. The read-outs
        # are hidden in zen, where this is the one thing a demonstration is
        # still read out of: the picture says a graph was drawn and a question
        # answered from rows is what says the graph can be used.
        self.chats = pn.Tabs(
            ("Document", self.chat),
            ("Ask the graph", self.ask_chat),
            css_classes=["pg-ask"],
            sizing_mode="stretch_both",
        )

        # A class per read-out. Panel keeps every tab in the document and only
        # hides the inactive ones, so a selector that names the table alone
        # reads whichever pane happens to come first.
        self.score_pane = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["pg-score"])
        self.cost_pane = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["pg-cost"])
        self.schema_pane = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["pg-schema"])
        self.validation_pane = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["pg-validation"])
        self.corpus_pane = pn.pane.HTML(self._corpus_html(), sizing_mode="stretch_width", css_classes=["pg-corpus"])
        self.identity_pane = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["pg-identity"])
        self.calls_pane = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["pg-calls"])
        self.documents_pane = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["pg-documents"])
        self.state_pane = pn.pane.HTML(state_html(self.state), sizing_mode="stretch_width", height=STATE_PANE_HEIGHT)
        self.status_pane = pn.pane.HTML(self._status_html("idle", ""), sizing_mode="stretch_width", height=40)
        # The condition the next submission will run, republished on every
        # change. A reader sees what is about to be sent rather than inferring
        # it from seven controls, and a test can wait for a choice to have
        # reached the server instead of clicking Send into a race.
        self.condition_pane = pn.pane.HTML(self._condition_html(), sizing_mode="stretch_width", height=56)
        for control in (
            self.orchestration,
            self.arm,
            self.model,
            self.catalogue_choice,
            self.shortlist_k,
            self.client_choice,
            self.judge_choice,
            self.auto_merge_toggle,
            self.embed_nested_toggle,
        ):
            control.param.watch(lambda event: self._publish_condition(), "value")

        self.tabs = pn.Tabs(
            ("Score", self.score_pane),
            ("Cost", self.cost_pane),
            ("Schema sent", self.schema_pane),
            ("Validation", self.validation_pane),
            ("Identity", self.identity_pane),
            ("Calls", self.calls_pane),
            ("Documents", self.documents_pane),
            ("Graph state", self.state_pane),
            ("Corpus", self.corpus_pane),
            sizing_mode="stretch_width",
        )
        # Composed here and not in `layout`, because zen mode hides this
        # column and a column that only exists once the interface has been
        # assembled cannot be hidden from the constructor, which is where a
        # URL asking for the mode is read.
        self.controls = pn.Column(
            pn.pane.Markdown("### Condition"),
            self.orchestration,
            self.arm,
            self.model,
            self.catalogue_choice,
            self.shortlist_k,
            self.client_choice,
            self.judge_choice,
            self.show_classes,
            self.auto_merge_toggle,
            self.embed_nested_toggle,
            self.condition_pane,
            pn.layout.Divider(),
            pn.pane.Markdown("### Document"),
            self.corpus_choice,
            self.task_choice,
            self.load_button,
            width=300,
        )
        self._apply_zen()
        self._render_readouts()

    def _apply_zen(self) -> None:
        """Leave a demo the chats, the graph, Clear graph and the status line.

        The two chats stay because they are the demonstration: one draws the
        graph and the other reads it back. The nine read-outs go, because what
        they answer is how this answer compares with the last one.

        Hidden and never unbuilt. Every read-out of the condition reads the
        widgets as they stand rather than a stored copy, so a control taken
        out of the layout to tidy the view would be a control the next
        submission can no longer read, and the same document would run
        differently in the two views. `visible` keeps the widget in the
        document and out of the picture.

        The condition pane is named even though it sits inside the column
        being hidden, because what it is is a read-out and not a control, and
        the rule a reader needs is that the read-outs go with the controls.
        """
        shown = not bool(self.zen_toggle.value)
        self.controls.visible = shown
        self.tabs.visible = shown
        self.condition_pane.visible = shown

    def _set_label(self, name: str) -> str:
        return f"{name} ({len(self.sets[name])})"

    def chosen_sets(self) -> tuple[str, ...]:
        """The named class sets ticked, falling back to every describable one."""
        chosen = tuple(label.rsplit(" (", 1)[0] for label in self.catalogue_choice.value or ())
        return tuple(name for name in chosen if name in self.sets) or (ALL_CLASSES,)

    def current_options(self) -> Options:
        """The choices as they stand, read off the widgets rather than stored."""
        judge = self.judge_choice.value
        return replace(
            self.options,
            orchestration=self.orchestration.value,
            arm=self.arm.value,
            model=self.model.value,
            catalogue_set=self.chosen_sets(),
            shortlist_k=int(self.shortlist_k.value or 1),
            judge_model=None if judge == NO_JUDGE else judge,
            embed_nested=bool(self.embed_nested_toggle.value),
        )

    def effective_options(self, task: TaskRecord | None = None) -> Options:
        """The choices as a submission will actually use them.

        Three of the choices are settled past the widget and every read-out of
        them has to say so, or the interface reports a condition nothing ran.
        A judge is a call, so offline replay never asks one. A catalogue past
        :data:`DESCRIBABLE_CLASSES` is listed rather than described, for the
        reason that constant gives.

        And the trim: it keeps the classes an expectation names, and a pasted
        document's expectation is a placeholder, so for a paste asking for
        every class the count is the wrong control and is dropped. The named
        sets are the right one. Where a paste names sets, the count is a
        bound inside a choice somebody made rather than a cut across all 906,
        so it stands: without it the six demonstration sets come to 427
        classes, which is past what can be described.

        Without a task the trim is left as chosen, because which of the two a
        document is cannot be decided before there is one.
        """
        options = self.current_options()
        if task is not None and not is_scoreable(task) and tuple(options.catalogue_set) == (ALL_CLASSES,):
            options = replace(options, catalogue_size=None)
        if self.client_choice.value == REPLAY:
            options = replace(options, judge_model=None)
        if options.describe_catalogue and self._offered_count(options, task) > DESCRIBABLE_CLASSES:
            options = replace(options, describe_catalogue=False)
        return options

    def _offered_count(self, options: Options, task: TaskRecord | None) -> int:
        """How many classes this submission puts in front of the model."""
        if task is not None and is_scoreable(task):
            held = len(task.catalogue or ())
        else:
            held = len({name for chosen in options.catalogue_set for name in self.sets.get(chosen, ())})
        limit = options.catalogue_size
        return held if limit is None else min(held, limit)

    def typed(self) -> str:
        """Whatever is in the chat box, which may be nothing at all."""
        return str(getattr(self.chat.active_widget, "value", "") or "")

    def _load_tasks(self) -> None:
        """Fill the task selector from the library, which draws at most once.

        A draw of twelve schema.org documents is 38 seconds and a session is
        built per browser tab, so this ran on every tab and every reload. The
        library holds what it drew, and the session holds the list it was
        handed: the records are frozen and shared, the list is this session's.
        """
        self.tasks = self.library.tasks(self.corpus_choice.value)
        self.task_choice.options = [task.id for task in self.tasks]
        if self.tasks:
            self.task_choice.value = self.tasks[0].id

    def _task_by_id(self, task_id: str) -> TaskRecord | None:
        return next((task for task in self.tasks if task.id == task_id), None)

    def _on_load(self, _event: Any) -> None:
        task = self._task_by_id(self.task_choice.value)
        if task is None:
            return
        self.loaded = task
        self.chat.active_widget.value = task.document
        # The document is half the condition, so loading one changes what the
        # next submission runs and the pane has to say so.
        self._publish_condition()
        self.status_pane.object = self._status_html("loaded", task.id)

    def _on_reset(self, _event: Any) -> None:
        """Put the session back to where a new one starts.

        The question history goes with the graph. What it holds is rows out of
        a graph that no longer exists, and a follow-up answered in the context
        of entities nothing on screen still shows would be answering about the
        previous document.
        """
        self.state.clear()
        self.vis.clear()
        self.outcome = None
        self.call_log.clear()
        self.asked.clear()
        self.state_pane.object = state_html(self.state)
        self.status_pane.object = self._status_html("idle", "")
        self._render_readouts()

    async def _on_message(self, contents: str, user: str, instance: Any) -> Any:
        """Call the model off the event loop, and touch the interface on it.

        The split is not a nicety. Panel resolves which document a widget
        belongs to from the running context, and a worker thread has none, so
        a pane written from inside the thread reaches whichever session Panel
        guessed. With one session open that guess is right and nothing looks
        wrong; with two, the second one submits and never hears back.
        """
        self.status_pane.object = self._status_html("running", "")
        progress = RunProgress()
        polling = self._poll_progress(progress)
        try:
            outcome = await asyncio.to_thread(self.extract, contents, progress)
        finally:
            if polling is not None:
                polling.stop()
        # Folding goes off the loop as well, because deciding that two
        # entities are one may call a model, and a call made on the loop
        # freezes every session the server is holding.
        # Guarded, because folding may call a judge and every other provider
        # call in this file promises a failure is shown rather than raised.
        # Unguarded it left the status pane on "running" for good, with the
        # previous turn's read-outs beside a traceback and a turn counter that
        # had advanced for a turn that folded nothing.
        try:
            diff = await asyncio.to_thread(self.fold, outcome)
        except Exception as exc:
            import panel as pn

            self.render(None)
            return pn.chat.ChatMessage(
                f"Extracted, but the graph could not be updated: {type(exc).__name__}: {exc}",
                user="Playground",
                show_timestamp=False,
            )
        self.render(diff)
        return self._message_for(outcome, diff)

    def _poll_progress(self, progress: RunProgress) -> Any:
        """Republish the status while the run is off the loop, or do nothing.

        A periodic callback and not a thread of its own: it runs on the loop,
        where Panel can resolve which document the status pane belongs to,
        which is the same reason the run itself is not on the loop. A
        Playground driven without a server has no loop to put one on, and
        there the status stays at ``running`` rather than the submission
        failing over a progress line.
        """

        def tick() -> None:
            step = progress.step()
            if step:
                self.status_pane.object = self._status_html("running", "", step)

        try:
            return self.pn.state.add_periodic_callback(tick, period=PROGRESS_MS)
        except Exception:
            return None

    async def _on_question(self, contents: str, user: str, instance: Any = None) -> Any:
        """Put one question to the graph, off the loop, and show its turns on it.

        Split for the reason :meth:`_on_message` is: answering spends one
        provider call per query, and a call made on the event loop freezes
        every session the server is holding.

        Each query is its own message rather than a line of the answer. A
        question is answered out of rows, and the rows are what says the
        answer came from the graph instead of from what the model knows about
        the subject.
        """
        pn = self.pn
        refused = self._question_refusal()
        if refused:
            return pn.chat.ChatMessage(refused, user="Graph", show_timestamp=False)
        asked = await asyncio.to_thread(self.question, contents)
        chat = instance if instance is not None else self.ask_chat
        for round_ in asked.rounds:
            chat.send(round_.render(), user="Query", respond=False)
        return self._answer_message(asked)

    def _question_refusal(self) -> str:
        """Why a question cannot be put at all, or ``""`` where it can.

        Both refusals are cheap to state and expensive to find out: one costs
        a call to learn the graph is empty, the other reports a client that
        cannot be asked as a model that answered badly.
        """
        if not self.state.nodes:
            return NOTHING_TO_ASK
        if self.client_choice.value == REPLAY:
            return ASK_UNDER_REPLAY
        return ""

    def question(self, text: str) -> Asked:
        """Ask the graph as it stands. Touches no widget and changes no node.

        The condition is the one the last answer ran under and not the one the
        widgets hold: the catalogue a question is told about is the catalogue
        the extraction was offered, and a control moved since then describes a
        run nobody made. Where nothing has run there is no condition to take,
        and the question is asked without a catalogue section rather than with
        a guessed one.

        A client that cannot be built comes back as the stop reason a client
        that raised comes back as. Both are the same finding for a reader, and
        :func:`~oold_llm_bench.playground.ask.ask` owns the vocabulary for it.

        What it does change is :attr:`asked`, which is the conversation this
        tab is holding: a question nobody could ask is not in it, and every
        question that reached the graph is, answered or not. Which of them the
        next prompt replays is
        :func:`~oold_llm_bench.playground.ask.build_messages`'s to decide.
        """
        task = self._task_for(self.typed())
        ran = self.outcome.cell if self.outcome is not None else None
        try:
            # The client is built for :data:`ASK_MODEL` and the catalogue is
            # taken from the run, which is why these are two cells. Asking and
            # extracting are different jobs and the models are not ranked the
            # same way on them; what the question is told it may name is still
            # what the extraction was offered.
            asking = build_cell(task, replace(self.effective_options(task), model=ASK_MODEL))
            client = self.client_for(asking, task, self.client_choice.value)
            enforcement = build_enforcement(ran) if ran is not None else None
        except Exception as exc:
            return Asked(question=text, stop=CLIENT_FAILED, error=f"{type(exc).__name__}: {exc}")
        asked = ask(
            text,
            self.state,
            client,
            enforcement=enforcement,
            history=self.asked,
            vocabulary=self.vocabulary,
        )
        self.asked.append(asked)
        return asked

    def _answer_message(self, asked: Asked) -> Any:
        """The answer, or where the loop stopped instead of reaching one.

        A stop reason is reported as itself and never as an answer. The loop
        returns ``None`` wherever it gave up, and a reader shown the last
        thing the model said would be reading a half-finished thought as the
        graph's answer.
        """
        if asked.answer is not None:
            return self.pn.chat.ChatMessage(asked.answer, user="Graph", show_timestamp=False)
        lines = [f"No answer: {asked.stop}."]
        if asked.error:
            lines.append(asked.error)
        return self.pn.chat.ChatMessage("\n\n".join(lines), user="Graph", show_timestamp=False)

    def run(self, document: str) -> Outcome:
        """Extract and fold the result in, for a caller with no event loop."""
        outcome = self.extract(document)
        self.apply(outcome)
        return outcome

    def extract(self, document: str, progress: RunProgress | None = None) -> Outcome:
        """Run one document under the current choices. Touches no widget.

        A provider failure is returned on the outcome rather than raised, so
        the interface can show it beside the graph that is already on screen.

        ``progress`` is passed on to the run and never read here: this method
        is the half that runs off the event loop, and the status line is a
        widget.
        """
        if not document.strip() and self.loaded is None:
            return Outcome(cell=None, error="no document: type or paste something, or load a corpus task")
        task = self._task_for(document)
        options = self.effective_options(task)
        cell = build_cell(task, options)
        try:
            client = self.client_for(cell, task, self.client_choice.value)
            outcome = run_once(cell, client, attempts=options.attempts, progress=progress)
        except Exception as exc:
            return Outcome(cell=cell, error=f"{type(exc).__name__}: {exc}")

        # Logged here and not in `fold`, so a call is on the record even where
        # the document carried nothing to draw or the fold that follows fails.
        self.call_log.extend(session_call_rows(getattr(outcome.result, "calls", None), turn=self.state.turn + 1))

        if outcome.produced is not None:
            links, dangling = links_of(outcome.result)
            # Rebuilt rather than taken from the outcome, because `show_classes`
            # is a choice this interface owns and the session knows nothing
            # about. Every other input has to be passed again for that, the
            # mentions included: without them an entity no property named is
            # drawn under a stand-in even though the plan step read its name.
            outcome.graph = build_graph(
                outcome.produced,
                links=links,
                dangling=dangling,
                mentions=getattr(outcome.result, "mentions", None) or {},
                show_classes=bool(self.show_classes.value),
            )
        return outcome

    def judge(self) -> Judge | None:
        """Whatever decides the identities exact agreement did not, or ``None``.

        Built per answer, from the choice as it stands, so a reader can turn a
        judge on between two turns and see the next comparison change route.
        Offline replay drops it, decided in :meth:`effective_options` so that
        what is reported as the judge is what is asked. ``None`` is a real
        choice and not a placeholder: :func:`~oold_llm_bench.playground.identity.decide`
        reads it as no judge configured and defers through
        :class:`~oold_llm_bench.dedup.Resolver` the same way a graded run with
        no judge does.
        """
        name = self.effective_options().judge_model
        if not name:
            return None
        from oold_llm_bench.clients.azure import Credentials, build_client

        return ModelJudge(client=build_client(entry_for(name), Credentials.from_env()), name=name)

    def fold(self, outcome: Outcome) -> Diff | None:
        """Decide identity and fold one answer into the graph. No widget.

        Separate from :meth:`render` because this is the half that can call a
        model, and the other half is the one that has to run where Panel can
        resolve which document it belongs to.
        """
        self.outcome = outcome
        if outcome.graph is None:
            return None
        self.state.judge = self.judge()
        self.state.auto_merge_exact_match = bool(self.auto_merge_toggle.value)
        return self.state.update(outcome.graph)

    def render(self, diff: Diff | None) -> None:
        """Write the folded state into the interface, and nothing else.

        The status is written last, after everything it describes, so a reader
        waiting for it is waiting for a finished view and not for a running
        one.
        """
        outcome = self.outcome
        if diff is not None:
            if diff.actions:
                self.vis.execute_step({"actions": diff.actions})
            overlays = self.state.overlays()
            if overlays:
                self.vis.update_nodes(overlays)
            for overlay in self.state.edge_overlays():
                self.vis.update_edge(overlay)

        self._render_readouts()
        self.state_pane.object = state_html(self.state)
        if outcome is not None:
            self.status_pane.object = self._status_html("error" if outcome.error else "done", self._detail_for(outcome))

    def _detail_for(self, outcome: Outcome) -> str:
        """The counts beside the status, in the words the view uses for them.

        The status line is the one read-out zen keeps, so it sits under a chat
        saying things and relations. Left as it is it would say entities and
        links in the same breath, which is two names for one picture and one
        of them unexplained.

        A failure keeps the technical summary in both views, because what it
        carries is the error and not a count.
        """
        if outcome.error or not self.zen_toggle.value:
            return outcome.summary()
        return plain_summary(outcome.graph.describe() if outcome.graph else {})

    def apply(self, outcome: Outcome) -> Diff | None:
        """Fold and render, for a caller with no event loop to split them on."""
        diff = self.fold(outcome)
        self.render(diff)
        return diff

    def _task_for(self, document: str) -> TaskRecord:
        """The loaded task when the text is still its document, a paste otherwise.

        Editing a loaded document makes it a pasted one. The expectation
        belongs to the words that were generated from it, and keeping it
        across an edit would score an answer against a document nobody sent.

        Through the library, because the condition pane reads this on every
        control change and the catalogue shape under a paste took 6 seconds to
        build. The text is not part of what is kept: the shape is a function
        of the offered classes, and the document is swapped into it.
        """
        text = document.strip()
        if self.loaded is not None and text == self.loaded.document.strip():
            return self.loaded
        # The example stands in where a task is built to *describe* the
        # condition and no document has been typed yet. Submitting an empty
        # box is refused in `extract`, because running the example and
        # drawing its graph as the user's answer is the one case where the
        # picture is about a document nobody submitted.
        return self.library.paste(text.strip() or EXAMPLE, catalogue_set=self.chosen_sets())

    def _message_for(self, outcome: Outcome, diff: Diff | None = None) -> Any:
        """One answer as the chat reports it, in the view it is reported in.

        The two views are asking different questions of the same answer. A
        reader comparing arms needs the arm, the condition, the model and
        every way this answer is malformed, because those are what the next
        answer differs in. A demonstration has no next answer to differ from,
        and the identifiers in front of the picture are read by nobody.

        A failure is the one part both views carry whole. It is not a measure
        of this answer against another one, it is the reason there is no
        answer, and a shortened one would have a reader guessing at it.
        """
        pn = self.pn
        if outcome.error or outcome.cell is None:
            # A refusal before a cell is built carries the reason and nothing
            # else, so it reports as a failure rather than as a blank answer.
            return pn.chat.ChatMessage(f"Failed: {outcome.error}", user="Playground", show_timestamp=False)
        counts = outcome.graph.describe() if outcome.graph else {}
        # This answer's decisions and not the session's. The ledger is only
        # cleared by `clear()`, so reading it here re-listed turn one's merges
        # on turn five and printed a closeMatch count that grows with the
        # square of the entities. `Diff.decisions` is written for exactly this
        # and was never read.
        # Read through `action_for` and not `d.merges`: the toggle can leave a
        # decision the resolver called `exactMatch` undrawn as a merge, and a
        # message that reported it merged regardless would describe a node
        # the graph never folded.
        decisions = diff.decisions if diff is not None else []
        actions = [(d, action_for(d, auto_merge_exact_match=self.state.auto_merge_exact_match)) for d in decisions]
        merged = [d for d, action in actions if action == MERGE]
        deferred = [d for d, action in actions if action == DEFER]
        if self.zen_toggle.value:
            plain = [plain_summary(counts)]
            left_open = plain_identity(len(deferred))
            if left_open:
                plain.append(left_open)
            return pn.chat.ChatMessage("\n\n".join(plain), user="Playground", show_timestamp=False)

        lines = [f"**{outcome.cell.condition.key}** on `{outcome.cell.model.model}`", "", outcome.summary()]
        if counts.get("dangling"):
            lines.append(f"{counts['dangling']} edge(s) point at an entity that was never reported.")
        if counts.get("self_loops"):
            lines.append(f"{counts['self_loops']} edge(s) point an entity at itself, which asserts nothing.")
        if merged:
            lines.append("Merged as one entity: " + "; ".join(f"{d.right} and {d.left} ({d.route})" for d in merged))
        if deferred:
            lines.append(f"{len(deferred)} pair(s) left as skos:closeMatch for a person to resolve.")
        if diff is not None and diff.resolved_placeholders:
            lines.append(f"{len(diff.resolved_placeholders)} entity(ies) a link had only named are now reported.")
        if outcome.shortlist:
            lines.append(f"Shortlist pooled over the fill calls: {', '.join(outcome.shortlist)}")
        return pn.chat.ChatMessage("\n\n".join(lines), user="Playground", show_timestamp=False)

    def _render_readouts(self) -> None:
        outcome = self.outcome
        self.identity_pane.object = self._identity_html()
        self.calls_pane.object = _table(self.call_log, empty="No call has been made yet.")
        self.documents_pane.object = self._documents_html()
        if outcome is None or outcome.cell is None:
            empty = "<p class='pg-empty'>Nothing has been run yet.</p>"
            self.score_pane.object = empty
            self.cost_pane.object = empty
            self.schema_pane.object = empty
            self.validation_pane.object = empty
            return

        if outcome.score is not None:
            heading = f"<p class='pg-primary'>Primary value F1 <b>{outcome.score.primary:.3f}</b></p>"
            self.score_pane.object = heading + _table(score_rows(outcome.score), empty="No dimension was scored.")
        else:
            self.score_pane.object = (
                "<p class='pg-empty'>Pasted documents have no ground truth, so nothing is scored. "
                "Load a corpus task to see the score.</p>"
            )

        rows = cost_rows(getattr(outcome.result, "calls", None))
        note = ""
        if self.client_choice.value == REPLAY:
            note = "<p class='pg-empty'>Offline replay: token counts are a length estimate, not a provider count.</p>"
        self.cost_pane.object = (
            _table(rows, empty="No call was made.") + _table([cost_total(rows) | {"step": "total"}], empty="") + note
        )

        entry = entry_for(outcome.cell.model.model)
        self.schema_pane.object = _table(
            schema_rows(
                getattr(outcome.result, "degradation", None),
                declared=outcome.declared_schema,
                sent=outcome.sent_schema,
                profile=_profile(entry.provider_profile),
            ),
            empty="The arm sent no schema, so nothing was prepared.",
        )
        self.validation_pane.object = _table(
            validation_rows(outcome.result), empty="The condition did not validate the answer."
        )

    def _identity_html(self) -> str:
        """Which entities were compared, what was decided, and by whom.

        A merge that happens silently is indistinguishable from an extractor
        that reported one entity where there were two, so the decision and its
        evidence are on screen rather than in a log.

        The judge named here is the one that will be asked and not the one the
        widget holds. Offline replay drops it, and reporting the dropped
        choice as the judge would credit a deduplication nothing performed.
        """
        ledger = self.state.ledger
        options = self.effective_options()
        judge = options.judge_model
        chosen = self.current_options().judge_model
        notes = []
        if judge and judge == options.model:
            notes.append(
                f"<p class='pg-empty'>The judge and the extractor are both <b>{html.escape(judge)}</b>, "
                "so deduplication and extraction are not separable in this run.</p>"
            )
        if chosen and not judge:
            notes.append(
                f"<p class='pg-empty'>Offline replay makes no call, so <b>{html.escape(chosen)}</b> decides "
                "nothing here. Choose the provider client to put it to work.</p>"
            )
        if not chosen:
            notes.append(
                "<p class='pg-empty'>No judge is configured, so only exact agreement merges and "
                "everything else is left for a person as a closeMatch.</p>"
            )
        summary = ledger.describe()
        counts = summary["counts"]
        heading = (
            f"<p class='pg-primary'>{counts.get('agreement', 0)} decided by agreement, "
            f"{counts.get('judge', 0)} by judge, coverage <b>{summary['coverage']:.2f}</b></p>"
        )
        rows = [
            {
                "a": decision.left,
                "b": decision.right,
                "outcome": decision.outcome,
                "route": decision.route,
                "judge": decision.judge or "",
                "conflicts": ", ".join(decision.conflicts),
                "evidence": decision.evidence,
            }
            for decision in ledger.decisions
        ]
        return heading + "".join(notes) + _table(rows, empty="No two entities have been compared yet.")

    def _documents_html(self) -> str:
        """The entities drawn so far, one YAML document per entity.

        Read off the session's own state and not off the last outcome: the
        graph is the running fold of every turn, and a reader here wants what
        the graph currently holds, not what one answer added.
        """
        text = document_yaml(self.state.documents())
        if not text:
            return "<p class='pg-empty'>No entity has been extracted yet.</p>"
        return f'<pre data-testid="documents" style="{STATE_STYLE}">{html.escape(text)}</pre>'

    def _corpus_html(self) -> str:
        return _table(
            [{"measure": key, "value": value} for key, value in self.corpus.describe().items()],
            empty="No schema collection.",
        )

    def _publish_condition(self) -> None:
        self.condition_pane.object = self._condition_html()

    def _condition_html(self) -> str:
        """The condition the next submission runs under, as data and as words.

        The document decides part of it, so it is read out of the box as it
        stands: a corpus task is trimmed to its catalogue and a paste is not,
        and the pane said ``n25`` over a paste that ran untrimmed.

        Republished when a control moves and when a task is loaded, which is
        every way the condition changes except typing. A paste typed over a
        loaded document therefore still reads as that document until one of
        those happens. The submission is not caught out by it: it resolves the
        document again and runs what it resolves.
        """
        options = self.effective_options(self._task_for(self.typed()))
        sets = ",".join(sorted(options.catalogue_set))
        judge = options.judge_model or "none"
        auto_merge = "true" if self.auto_merge_toggle.value else "false"
        return (
            f'<div data-testid="condition" data-sets="{html.escape(sets)}" '
            f'data-judge="{html.escape(judge)}" data-model="{html.escape(options.model)}" '
            f'data-orchestration="{html.escape(options.orchestration)}" '
            f'data-auto-merge="{auto_merge}">'
            f"{html.escape(options.label())} on {html.escape(options.model)}<br>"
            f"catalogue {html.escape(sets)}, judge {html.escape(judge)}, "
            f"auto-merge exact match {auto_merge}</div>"
        )

    def _status_html(self, status: str, detail: str, step: str = "") -> str:
        """Where the run is, and under a multi-call orchestration which step.

        The step is an attribute of its own rather than part of the status. A
        reader waits for ``loaded``, ``done`` or ``error`` and an orchestration
        is free to grow a step, so folding one into the other would make every
        waiter learn the pipeline to keep waiting.

        The step is named the way the agent names it in its own call log, so
        the word here and the row in the cost table are the same step under
        the same name.
        """
        running = f"{status} {step}" if step else status
        return (
            f'<div data-testid="run-status" data-status="{html.escape(status)}" '
            f'data-step="{html.escape(step)}">'
            f"<b>{html.escape(running)}</b> {html.escape(detail)}</div>"
        )

    def layout(self) -> Any:
        pn = self.pn
        # Clear graph and the zen switch sit under the chats, which are the
        # part of the interface both views keep. In the column with the other
        # buttons they would be hidden by the mode they exist to leave.
        left = pn.Column(
            self.chats,
            pn.Row(self.reset_button, self.zen_toggle, sizing_mode="stretch_width", height=46),
            self.status_pane,
            sizing_mode="stretch_both",
            min_width=380,
        )
        right = pn.Column(
            pn.pane.Markdown("### Extracted graph"),
            pn.Column(self.vis, css_classes=["pg-graph"], sizing_mode="stretch_both", min_height=420),
            # "Graph state" is a tab and not a band under the picture: it is
            # the graph as data, wanted when checking what the picture claims
            # and not while reading the picture itself.
            self.tabs,
            sizing_mode="stretch_both",
            min_width=460,
        )
        return pn.Row(self.controls, left, right, sizing_mode="stretch_both")

    def view(self) -> Any:
        """The whole interface, ready to be served.

        Returned unmarked rather than through ``Panelini.servable()``. That
        method marks the panel on the current document and returns it, so a
        server handed the return value adds a second copy, and every selector
        on the page then matches twice.
        """
        from panelini import Panelini

        app = Panelini(title="oold-llm-bench playground", sidebar_enabled=False)
        app.main_set(objects=[self.layout()])
        return app


def _declared(name: str) -> str:
    """What ``Options`` declares for a field, so an explicit choice can be
    told from none.

    Zen replaces a default and never a choice. The widget is handed a value
    and cannot see where it came from, so the only way to tell a caller who
    asked for the default from one who said nothing is to compare against the
    dataclass.
    """
    from dataclasses import fields

    return str(next(field for field in fields(Options) if field.name == name).default)


def _default_arm() -> str:
    return _declared("arm")


def _default_orchestration() -> str:
    """What ``Options`` declares, so an explicit choice can be told from none.

    Zen replaces the orchestration only where nobody asked for one. Comparing
    against the dataclass default is the only way to see that from here: the
    widget is handed a value and cannot tell a caller's `segmented` from the
    one it would have had anyway.
    """
    from dataclasses import fields

    return str(next(field for field in fields(Options) if field.name == "orchestration").default)


def zen_requested(default: bool = False) -> bool:
    """Whether the URL that opened this session asked for zen mode.

    Read in the constructor, which is where it can be read. ``pn.serve``
    builds one Playground per session inside that session's document, and
    ``pn.state.location`` is built from the request that opened it, so the
    query string is already there and no round trip to the browser is waited
    on. Outside a session there is no location at all, which is what leaves a
    Playground built in a test in whatever mode its caller asked for.

    ``?zen=0`` and ``?zen=false`` switch it off again. Panel parses the value
    rather than handing over the string, so the test is the parsed truth and
    not the characters; a reader who can turn the mode on from the address
    bar expects to turn it off there too.
    """
    import panel as pn

    params = getattr(pn.state.location, "query_params", None) or {}
    if "zen" not in params:
        return default
    return bool(params["zen"])


def _profile(name: str) -> Any:
    from oold.agent.provider import profile_for

    return profile_for(name)


def default_client(cell: Any, task: TaskRecord, choice: str) -> ChatClient:
    """The client a choice names.

    Replay is the default, because a playground that spent a call on every
    keystroke would be a poor way to look at a condition and a good way to
    spend a grid's budget.
    """
    if choice == REPLAY:
        return ReplayClient(task)
    from oold_llm_bench.clients.azure import Credentials, build_client

    return build_client(entry_for(cell.model.model), Credentials.from_env(), temperature=cell.model.temperature)


def build_app(
    *,
    schemas: str | None = None,
    options: Options | None = None,
    client_for: Any = None,
    task_count: int = 12,
    zen: bool = False,
) -> Playground:
    """Read the schema collection and assemble the interface."""
    return Playground(
        load_schemaorg(schemas),
        options=options,
        client_for=client_for,
        task_count=task_count,
        zen=zen,
    )


def serve(
    *,
    schemas: str | None = None,
    port: int = 5011,
    show: bool = True,
    options: Options | None = None,
    address: str = "localhost",
    threaded: bool = False,
    task_count: int = 12,
    zen: bool = False,
) -> Any:
    """Run the interface on a local server.

    The schema collection is read once, before the server starts, so a missing
    one is reported at the command line instead of in a browser tab. The
    documents the selector offers are drawn there too, for the same reason and
    one more: drawing them is 38 of the 42 seconds the first page took, and a
    session is built per browser tab, so every tab and every reload paid it
    again. Done here it is paid once by whoever started the server, which is
    also the only person who is waiting at the time.

    ``task_count`` is how many documents the task selector offers, for every
    corpus it is pointed at. Raised past the default it reaches further into a
    corpus ordered by file position rather than balanced across classes, which
    is how a particular entity a caller wants on screen (a sequence's own
    steps, or a linked article whose target is also worth loading on its own)
    gets to be a choice in the dropdown rather than a day's draw away from it.

    ``zen`` is the mode a session starts in where its URL says nothing. The
    query parameter decides per tab, so a server started for a demo can still
    be opened on ``?zen=0`` to set the condition up before anyone watches.
    """
    import panel as pn

    pn.extension(design="material")
    # Read once and shared. Every browser tab is its own session with its own
    # graph, but re-reading the whole module per tab would make opening one
    # slow for no gain: the collection is frozen and nothing writes to it.
    corpus = load_schemaorg(schemas)
    library = TaskLibrary(corpus, count=task_count).warm()
    # The second thing a session builds for itself. The condition pane reads
    # the catalogue shape a pasted document would be offered, which over all
    # 906 classes is six seconds, and the document that goes into it is not
    # part of what is kept, so an empty one warms the same shape the example
    # in the box will use.
    library.paste("", catalogue_set=(options or Options()).catalogue_set)
    return pn.serve(
        lambda: Playground(corpus, options=options, zen=zen, library=library).view(),
        port=port,
        show=show,
        address=address,
        threaded=threaded,
        # Bokeh refuses a websocket whose Origin it was not told about, and a
        # page opened on the other spelling of the same host then renders an
        # empty shell with no error in it.
        websocket_origin=[f"{address}:{port}", f"localhost:{port}", f"127.0.0.1:{port}"],
    )
