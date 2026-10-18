"""Matching expected instances to produced ones.

A reified relation carries no content of its own: it says which entity it is
about and what qualifies it, both references. Until the entities it points at
are matched there is nothing to match it on.
"""

from oold_llm_bench.grading.triples import Triple
from oold_llm_bench.tasks.models import ExpectedInstance


class TestAReifiedRelationIsAligned:
    """An instance whose whole content is references cannot be matched on its
    content until the entities it points at are matched. A supply is that
    instance: it carries the item it is for and how much of it.
    """

    def _task(self):
        from oold_llm_bench.grading.triples import Reference

        return [
            ExpectedInstance(key="e2", class_path="Product", fields={"name": "flour"}),
            ExpectedInstance(key="e3", class_path="Product", fields={"name": "beer"}),
            ExpectedInstance(key="s1", class_path="HowToSupply", fields={"item": Reference(key="e2")}),
            ExpectedInstance(key="s2", class_path="HowToSupply", fields={"item": Reference(key="e3")}),
        ]

    def _produced(self):
        from oold_llm_bench.grading.triples import Reference

        return {
            "p9": frozenset({Triple(entity="p9", prop="name", value="beer")}),
            "p8": frozenset({Triple(entity="p8", prop="name", value="flour")}),
            "p2": frozenset({Triple(entity="p2", prop="item", value=Reference(key="p8"))}),
            "p1": frozenset({Triple(entity="p1", prop="item", value=Reference(key="p9"))}),
        }

    def _resolve(self, by_entity, matched):
        from oold_llm_bench.grading.score import _resolve_references

        return _resolve_references(by_entity, matched)

    def test_the_supply_is_matched_by_what_it_points_at(self):
        from oold_llm_bench.grading.align import align

        matched = align(self._task(), self._produced(), resolve=self._resolve).matched()
        assert matched["s1"] == "p2"
        assert matched["s2"] == "p1"

    def test_without_the_resolver_it_cannot_be(self):
        """Nothing distinguishes the two supplies before their targets are
        matched, so the assignment falls to the sort order."""
        from oold_llm_bench.grading.align import align

        matched = align(self._task(), self._produced()).matched()
        assert matched.get("s1") != "p2" or matched.get("s2") != "p1"

    def test_the_entities_that_state_a_value_are_matched_too(self):
        from oold_llm_bench.grading.align import align

        matched = align(self._task(), self._produced(), resolve=self._resolve).matched()
        assert matched["e2"] == "p8"
        assert matched["e3"] == "p9"
