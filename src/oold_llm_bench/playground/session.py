"""One run of the playground, from a choice of condition to a scored answer.

The orchestration is the thing this exists to make selectable, so it is a
value on :class:`Options` and never a branch in this module. What an option
builds is decided by :func:`~oold_llm_bench.runner.adapter.build_agent`, which
is where provider knowledge lives; instantiating an agent here would put a
second copy of that knowledge in a tool whose whole point is to show what the
first one does.

Scoring mirrors :func:`~oold_llm_bench.runner.execute.run_cell` rather than
calling it, because a cell outcome keeps the score and drops the result, and
the result is what carries the links, the per-step cost and the degradation
this view is built to show.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from oold_llm_bench.config.models import entry_for, spec_for
from oold_llm_bench.grading.compare import UnitMatch
from oold_llm_bench.grading.score import TaskScore, score_task
from oold_llm_bench.grading.triples import TripleSet
from oold_llm_bench.playground.corpora import ALL_CLASSES, is_scoreable
from oold_llm_bench.playground.graph import Graph, build_graph, links_of
from oold_llm_bench.runner.adapter import build_agent, build_request
from oold_llm_bench.runner.arms import UNION_ENFORCED_ARM, register_union_arms
from oold_llm_bench.runner.config import Cell, Condition
from oold_llm_bench.runner.execute import read_answer
from oold_llm_bench.tasks.models import TaskRecord

if TYPE_CHECKING:
    from oold.agent.client import ChatClient

__all__ = [
    "ARM_ORDER",
    "ORCHESTRATIONS",
    "STEP_CALLS",
    "Options",
    "Outcome",
    "RunProgress",
    "arm_names",
    "build_cell",
    "model_names",
    "run_once",
]

ORCHESTRATIONS = ("single_shot", "select_then_fill", "segmented", "multi_step")
"""The four that are implemented.

``recursive`` is declared in the agent package and refuses to be built, so
offering it would be offering a choice that raises.
"""

ARM_ORDER = (
    UNION_ENFORCED_ARM,
    "catalog-flat-enforced",
    "schema-dump-catalog-flat-enforced",
    "schema-dump-catalog-enforced",
    "schema-dump-catalog-not-enforced-gated",
    "schema-dump-catalog-flat-enforced-grounded",
    "no-catalog-not-enforced",
    "no-catalog-not-enforced-prose",
)
"""Arms in the order a person picking one wants them.

The flat-enforced arm first because it is the decode-time arm most cells run.
Its blind form and the union follow because they are the two contrasts
against it: one removes the
prompt copy of the schema, the other replaces the enum with a union, and both
are easier to read off a picture than off a table.
"""


def arm_names() -> tuple[str, ...]:
    """Every arm, preferred order first, then whatever else is declared.

    The union arms are registered here rather than assumed. They are added to
    the library's registry by a call and not by an import, so a playground
    that never made it offered a picker the union arms were missing from and
    a default naming one would have failed to resolve.
    """
    from oold.agent.enforcement import ARMS

    from oold_llm_bench.runner.arms import register_union_arms

    register_union_arms()
    known = [name for name in ARM_ORDER if name in ARMS]
    return tuple(known + sorted(set(ARMS) - set(known)))


def model_names() -> tuple[str, ...]:
    """The ladder, as the study names it."""
    from oold_llm_bench.config.models import LADDER

    return tuple(entry.model for entry in LADDER)


@dataclass(frozen=True)
class Options:
    """What a person chose, in the vocabulary the condition already has."""

    orchestration: str = "segmented"
    arm: str = "schema-dump-catalog-flat-enforced-strict"
    """The strict form by default.

    Without it the decode constraint is a hint: the schema is sent, no grammar
    is applied, and an arm that pinned a slot to an enum gets an answer
    outside it. 589 recorded cells answered outside an enum their arm had
    pinned, and one recipe filled an array-valued `recipeIngredient` with
    seventeen ids where the enum offered four. A view built to show what
    enforcement does should enforce.

    Flat and not the union, which is the arm that can express a relation, and
    deliberately. A union constraint needs one branch per offered class and
    refuses the request outright where the task carries none, so it cannot be
    the default for every task this interface can load. Zen mode takes it,
    because a pasted document is built with branches and a demonstration whose
    graph has no edges is demonstrating nothing. See
    :data:`~oold_llm_bench.playground.app.DEMO_ARM`."""
    model: str = "claude-haiku-4-5"
    shortlist_k: int = 3
    catalogue_set: tuple[str, ...] = (ALL_CLASSES,)
    """The named class sets a pasted document is offered.

    The union of the sets, and never a count. Trimming to a number leaves the
    answer in or out by accident, which is how "Andrea works at ExampleCorp" came
    to be shown 25 classes holding neither Person nor Organization."""
    catalogue_size: int | None = 25
    """How far a corpus task's own catalogue is trimmed.

    Twenty-five because that is what a schema.org cell offers, and a playground
    that silently ran a wider catalogue than the grid would give a reading
    nothing in the grid can be compared to.

    It applies to a corpus task and never to a paste. A trim keeps the classes
    an expectation names and fills the rest from the front, which is right
    where the answer is known; a pasted document's expectation is a
    placeholder, so the trim would cut :attr:`catalogue_set` back to an
    arbitrary 25 and the choice of sets would mean nothing."""
    judge_model: str | None = None
    """The model asked whether two entities are one, or ``None`` for no judge.

    Separate from :attr:`model` on purpose. A judge that is the model under
    test confounds deduplication with extraction, so the two are chosen apart
    and the interface says when they are the same."""
    describe_catalogue: bool = True
    pin_units: bool = False
    """Off, because schema.org declares no unit enumeration. A quantity task
    turns it on, and the condition refuses it where there is nothing to pin."""
    unit_match: str = "exact"
    property_flags: bool = False
    """Whether the property step answers a boolean per property.

    Off, because the form the results were taken against enumerates names. It
    carries no enumeration, which is what a provider refuses to compile on a
    wide class, and costs roughly twenty times the answer for it."""
    embed_nested: bool = False
    """Whether an object-valued property is offered as an object to fill.

    Off, as the condition is off: a `Person` has nowhere to put a
    `PostalAddress`, so a plan that finds one produces an entity nothing
    reaches. On, the picture should show the address inside the person who
    lives there rather than beside them, which is the one thing this toggle
    is for looking at.

    On also narrows the catalogue, `PostalAddress` and the 16 other classes
    the schema only ever embeds dropping out of it. Left in, the plan writes
    the address as a top-level entity and the slot stays empty, which is the
    picture this toggle was meant to change."""
    attempts: int = 1

    def condition(self) -> Condition:
        """The condition these choices are, refusing an impossible pairing."""
        if self.orchestration not in ORCHESTRATIONS:
            raise ValueError(f"unknown orchestration {self.orchestration!r}, expected one of {list(ORCHESTRATIONS)}")
        return Condition(
            arm=self.arm,
            catalogue_size=self.catalogue_size,
            orchestration=self.orchestration,
            shortlist_k=self.shortlist_k,
            describe_catalogue=self.describe_catalogue,
            pin_units=self.pin_units,
            unit_match=self.unit_match,
            property_flags=self.property_flags,
            embed_nested=self.embed_nested,
            output_form="prose" if self.arm == "no-catalog-not-enforced-prose" else "json",
        )

    def label(self) -> str:
        return self.condition().key

    def with_orchestration(self, orchestration: str) -> Options:
        return replace(self, orchestration=orchestration)


def build_cell(task: TaskRecord, options: Options, *, repetition: int = 1) -> Cell:
    """One cell: this condition, this model, this document."""
    return Cell(
        condition=options.condition(),
        model=spec_for(entry_for(options.model)),
        task=task,
        repetition=repetition,
    )


@dataclass
class Outcome:
    """One answer, and everything the view reports beside it."""

    cell: Cell | None
    """None when the interface refused before building one, which is how an
    empty document is reported without raising at the widget."""
    result: Any = None
    produced: TripleSet | None = None
    score: TaskScore | None = None
    graph: Graph | None = None
    sent_schema: dict[str, Any] | None = None
    """The schema the request carried, after the catalogue trim and before the
    provider subset. The subset's own loss is in the degradation."""
    declared_schema: dict[str, Any] | None = None
    shortlist: list[str] | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def primary(self) -> float | None:
        return self.score.primary if self.score else None

    def summary(self) -> str:
        if self.error:
            return f"failed: {self.error}"
        counts = self.graph.describe() if self.graph else {}
        parts = [
            f"{counts.get('entities', 0)} entities",
            f"{counts.get('links', 0)} links",
            f"{counts.get('dangling', 0)} dangling",
            f"{counts.get('self_loops', 0)} self-loops",
            f"{counts.get('isolated', 0)} isolated",
        ]
        if self.primary is not None:
            parts.insert(0, f"F1 {self.primary:.3f}")
        return ", ".join(parts)


STEP_CALLS: dict[str, tuple[str, ...]] = {"multi_step": ("detect", "properties", "extract")}
"""What an orchestration calls, in the order it calls them.

The names are the agent's own: they are the labels it hands
:meth:`oold.agent.client.CallLog.timed`, and the cost read-out already prints
them, so a second vocabulary here would put two words on screen for one step.
The first of the three is ``detect`` and not ``identify``, which is what the
method that asks it is called.

Only the one orchestration. The other three label their calls the same way,
but a sequence written down here is a claim about an order this package does
not decide, and the one pipeline whose progress a reader cannot guess from the
picture is the one that makes three calls before drawing anything.
"""


class RunProgress:
    """Which step a run is on, read off the call log the run is writing into.

    The agent labels every call it makes and that label is the only name
    either package has for a step. The log is made inside
    :meth:`oold.agent.extraction.ExtractionAgent.run` and handed down as an
    argument, so the only way to see it from outside is to catch it going
    past: the first thing a multi-step run does is ask which classes each
    entity could be, and it hands the log to that step. The entry it hands it
    to is private, so a release that renames it leaves the status line saying
    ``running`` and nothing else rather than failing the run.

    A call is recorded when it returns and not when it is made, which is why
    the step reported is the first one the log holds nothing for and not the
    last one it holds something for. Reading the log the other way round names
    the step that has just finished while the next one is already waiting on a
    model, which is the one reading a progress line must not give.
    """

    def __init__(self) -> None:
        self.steps: tuple[str, ...] = ()
        self._log: Any = None

    def watch(self, orchestration: str, agent: Any) -> None:
        """Take the step order from the condition and the log from the agent."""
        steps = STEP_CALLS.get(orchestration, ())
        select = getattr(agent, "_select", None)
        if not steps or select is None:
            return
        self.steps = steps

        def observed(request: Any, log: Any, **named: Any) -> Any:
            self._log = log
            return select(request, log, **named)

        agent._select = observed

    def step(self) -> str:
        """The step that has not reported a call yet, or nothing where none is named."""
        if not self.steps:
            return ""
        reported = {call.step for call in self._log} if self._log is not None else set()
        return next((name for name in self.steps if name not in reported), self.steps[-1])


def run_once(
    cell: Cell,
    client: ChatClient,
    *,
    attempts: int = 1,
    progress: RunProgress | None = None,
) -> Outcome:
    """Run one cell against one client and reduce what came back.

    A failure is returned rather than raised. A playground that dies on a
    provider error loses the graph that was already on screen, and the error
    is usually the more interesting of the two.

    ``progress`` is shown the agent before it runs, so a caller on another
    thread can ask which step the run is on while it is still running.
    """
    outcome = Outcome(cell=cell, declared_schema=cell.task.answer_schema)
    try:
        # Before the agent, because the arm is resolved out of the registry
        # and a union arm is put there by a call. A caller that built a cell
        # without going through `arm_names` would otherwise get a KeyError
        # naming an arm the interface had just offered it.
        register_union_arms()
        request = build_request(cell)
        outcome.sent_schema = request.schema
        agent = build_agent(cell, client, attempts=attempts)
        if progress is not None:
            progress.watch(cell.condition.orchestration, agent)
        outcome.result = agent.run(request)
    except Exception as exc:
        outcome.error = f"{type(exc).__name__}: {exc}"
        return outcome

    outcome.produced = read_answer(cell, outcome.result)
    links, dangling = links_of(outcome.result)
    # Read off the result and not scored. The mention is what the plan step
    # read the entity from, and it is the only designator there is for an
    # entity whose property step declined `name`, which is the usual answer:
    # a document saying "Jane works at ExampleCorp" does not state that Jane
    # is named Jane. Empty for an orchestration with no plan step.
    mentions = getattr(outcome.result, "mentions", None) or {}
    outcome.graph = build_graph(outcome.produced, links=links, dangling=dangling, mentions=mentions)

    selected = getattr(outcome.result, "selected", None) or {}
    pooled = sorted({name for names in selected.values() for name in names})
    outcome.shortlist = pooled or None
    if is_scoreable(cell.task):
        outcome.score = score_task(
            cell.task,
            outcome.produced,
            unit_match=UnitMatch(cell.condition.unit_match),
            shortlist=outcome.shortlist,
        )
    return outcome
