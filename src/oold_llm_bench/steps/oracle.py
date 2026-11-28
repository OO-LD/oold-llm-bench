"""The answer each step should have given, read off the task record.

Every stage of the pipeline is already in the corpus: it generated the
entities, so it knows their classes, which slots it filled, and what it called
them. These functions name those stages, so a step can be handed the one
before it without a model having produced it.

An oracle is the point, not a convenience. A step fed real upstream output is
measured together with every mistake made before it, and a chain of four such
measurements cannot say which step lost the entity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from oold_llm_bench.tasks.models import TaskRecord

__all__ = ["chosen", "fillable_of", "mentions_of", "plan_of", "shortlist_of"]


def chosen(task: TaskRecord) -> tuple[Any, ...]:
    """The expected instances a step is ever asked about.

    An instance marked :attr:`~oold_llm_bench.tasks.models.ExpectedInstance.written_inside`
    is not one of them. It is reached through the slot that holds it, so no
    step names it, no step chooses its class, and no step answers for it. An
    oracle that handed it over as an entity would make a correct run report a
    missing entity for every reified relation in the document.
    """
    return tuple(instance for instance in task.expected if not instance.written_inside)


def shortlist_of(task: TaskRecord) -> dict[str, tuple[str, ...]]:
    """Step one's answer: the class of each expected entity.

    A shortlist of one. The step may keep k, and the corpus knows the right
    one, so handing it a longer list would be inventing distractors the
    document does not support.
    """
    return {instance.key: (instance.class_path,) for instance in chosen(task)}


def mentions_of(task: TaskRecord) -> dict[str, str]:
    """Step one's other answer: the words each entity was written from.

    Falls back to the key where the corpus recorded nothing, so a step given
    the oracle is never handed an empty string. A corpus with no mentions
    should not silently become a corpus whose mentions are blank.
    """
    out: dict[str, str] = {}
    for instance in chosen(task):
        mentions = getattr(instance, "mentions", ()) or ()
        out[instance.key] = mentions[0] if mentions else instance.key
    return out


def _held(value: Any, inside: dict[str, Any]) -> list[Any]:
    """The written-inside instances a field's value points at."""
    items = value if isinstance(value, (list, tuple)) else [value]
    keys = [getattr(item, "key", None) or (item.get("key") if isinstance(item, dict) else None) for item in items]
    return [inside[key] for key in keys if key is not None and key in inside]


def _paths(instance: Any, inside: dict[str, Any], prefix: str = "") -> list[str]:
    """One instance's slots, as the dotted leaf paths the offer is made of.

    A nested object is offered by its leaves and never by the slot that holds
    it: the step is shown ``supply.item`` and ``supply.requiredQuantity.value``,
    not ``supply``. Ground truth records the same object as its own instance
    with a reference standing in the holder's field, so the path is recovered
    by following the reference rather than by reading the holder alone.
    """
    out: list[str] = []
    for name, value in instance.fields.items():
        below = _held(value, inside)
        if below:
            for one in below:
                out += _paths(one, inside, f"{prefix}{name}.")
        else:
            out.append(f"{prefix}{name}")
    return list(dict.fromkeys(out))


def fillable_of(task: TaskRecord, *, optional: bool = False) -> dict[str, tuple[str, ...]]:
    """Step two's answer: the slots the document states for each entity.

    In the vocabulary the step is offered, which is dotted leaf paths. A
    corpus that reifies a relation records the object as its own instance, so
    an expectation read off ``fields`` alone names ``supply`` where the offer
    named ``supply.item``, and a perfect answer scores nothing against it.

    ``optional`` adds the slots that are scored when present and not counted
    as missing when absent. Off by default, because the step is asked which
    properties the document fills and an optional slot that the document did
    not fill is not one of them.
    """
    inside = {instance.key: instance for instance in task.expected if instance.written_inside}
    out: dict[str, tuple[str, ...]] = {}
    for instance in chosen(task):
        names = _paths(instance, inside)
        if optional:
            names += [name for name in instance.optional_fields if name not in names]
        out[instance.key] = tuple(names)
    return out


def plan_of(task: TaskRecord, *, mentions: dict[str, str] | None = None) -> tuple[Any, ...]:
    """The plan steps two and three take as input, from the oracle.

    Built here rather than in each caller so the key, the class and the
    mention always travel together: a plan whose keys do not match the
    expected keys makes every edge read as dangling, which would look like a
    finding about links.
    """
    from oold.agent.extraction import PlannedEntity

    said = mentions if mentions is not None else mentions_of(task)
    return tuple(
        PlannedEntity(key=instance.key, classes=(instance.class_path,), mention=said.get(instance.key, instance.key))
        for instance in chosen(task)
    )
