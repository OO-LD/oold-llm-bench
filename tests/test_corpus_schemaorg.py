"""Round-trip task generation from the schema.org corpus."""

import hashlib
import json
import os
import random
from pathlib import Path
from typing import ClassVar

import pytest

from oold_llm_bench.corpus import schemaorg
from oold_llm_bench.corpus.quantities import readable_kind
from oold_llm_bench.corpus.schemaorg import (
    CATALOGUE_SLOTS,
    DECLINED,
    FRAME_COUNT,
    IMPLIED_FRAME_COUNT,
    Form,
    Kind,
    Labelling,
    Link,
    Nested,
    Notation,
    SchemaClass,
    Slot,
    answer_schema,
    branches_for,
    canonical_date,
    canonical_duration,
    canonical_time,
    canonical_value,
    class_identifier,
    describable_classes,
    designating_slots,
    draw,
    draw_linked,
    embedded_for,
    form_of,
    generate_pair,
    generate_task,
    identifying_sets,
    implied_classes,
    legible_slots,
    linked_classes,
    load_classes,
    mentions_for,
    nested_schema,
    opaque_name,
    property_identifier,
    rename_map,
    render,
    render_class,
    resolvable_links,
    seed_values,
    spell,
    value_object_classes,
    written_value,
)
from oold_llm_bench.extract.json_answer import extract_json
from oold_llm_bench.grading import Dimension, Reference, TripleSet, make_triples
from oold_llm_bench.grading.compare import same_value
from oold_llm_bench.grading.score import score_task
from oold_llm_bench.tasks import Difficulty, Split
from oold_llm_bench.tasks.models import CorpusRef, ExpectedInstance, Source, TaskRecord, Variant

BOOK = SchemaClass(
    name="Book",
    parents=("CreativeWork",),
    label="Book",
    description="A book.",
    links=(Link(name="author", ranges=("Person",)),),
    slots=(
        Slot(name="isbn", kind=Kind.TEXT),
        Slot(name="bookEdition", kind=Kind.TEXT),
        Slot(name="numberOfPages", kind=Kind.INTEGER),
        Slot(name="abridged", kind=Kind.BOOLEAN),
        Slot(name="bookFormat", kind=Kind.ENUM, choices=("Hardcover", "Paperback", "EBook")),
        Slot(name="name", kind=Kind.TEXT, inherited=True),
        Slot(name="datePublished", kind=Kind.DATE, inherited=True),
    ),
)

PERSON = SchemaClass(
    name="Person",
    parents=("Thing",),
    label="Person",
    description="A person.",
    links=(Link(name="worksFor", ranges=("Organization",)),),
    slots=(
        Slot(name="familyName", kind=Kind.TEXT),
        Slot(name="givenName", kind=Kind.TEXT),
        Slot(name="birthDate", kind=Kind.DATE),
        Slot(name="email", kind=Kind.EMAIL),
        Slot(name="height", kind=Kind.NUMBER),
        Slot(name="name", kind=Kind.TEXT, inherited=True),
    ),
)

EVENT = SchemaClass(
    name="Event",
    parents=("Thing",),
    label="Event",
    description="An event.",
    links=(Link(name="superEvent", ranges=("Event",)),),
    slots=(
        Slot(name="startDate", kind=Kind.DATE),
        Slot(name="maximumAttendeeCapacity", kind=Kind.INTEGER),
        Slot(name="isAccessibleForFree", kind=Kind.BOOLEAN),
        Slot(name="eventStatus", kind=Kind.ENUM, choices=("EventScheduled", "EventPostponed")),
        Slot(name="duration", kind=Kind.DURATION),
        Slot(name="name", kind=Kind.TEXT, inherited=True),
    ),
)

PROPERTY_VALUE = SchemaClass(
    name="PropertyValue",
    parents=("Thing",),
    label="Property value",
    description="A property-value pair.",
    slots=(
        Slot(name="value", kind=Kind.NUMBER),
        Slot(name="unitCode", kind=Kind.TEXT),
        Slot(name="propertyID", kind=Kind.TEXT),
        Slot(name="name", kind=Kind.TEXT, inherited=True),
    ),
)
"""The real class, copied because the collision is in these two slot names."""

CLASSES = [BOOK, PERSON, EVENT]

SERVICE_PERIOD = SchemaClass(
    name="ServicePeriod",
    parents=("Thing",),
    label="Service period",
    description="A service period.",
    slots=(
        Slot(name="businessDays", kind=Kind.ENUM, choices=("Monday", "Tuesday", "Wednesday")),
        Slot(name="cutoffTime", kind=Kind.TIME),
        Slot(name="duration", kind=Kind.DURATION),
        Slot(name="name", kind=Kind.TEXT, inherited=True),
    ),
)

DELIVERY_EVENT = SchemaClass(
    name="DeliveryEvent",
    parents=("Thing",),
    label="Delivery event",
    description="A delivery event.",
    slots=(
        Slot(name="accessCode", kind=Kind.TEXT),
        Slot(name="availableFrom", kind=Kind.DATETIME),
        Slot(name="hasDeliveryMethod", kind=Kind.ENUM, choices=("ParcelService", "OnSitePickup")),
        Slot(name="name", kind=Kind.TEXT, inherited=True),
    ),
)

WRITTEN_CLASSES = [*CLASSES, SERVICE_PERIOD, DELIVERY_EVENT]
"""The three above plus the two real classes that carry a clock.

``ServicePeriod`` and ``DeliveryEvent`` are copied out of the corpus for the
same reason ``PropertyValue`` is: schema.org declares 3 time slots and 22
datetime slots over the describable classes, none of them on a Book, a Person
or an Event, and a written grid without either would leave the two forms that
carry a clock untested. The three above stay as they are, because the pinned
grid is what every measured result rests on.
"""


def perfect_answer(task) -> TripleSet:
    """What a model that read the document correctly would produce."""
    triples = frozenset()
    classes = {}
    for instance in task.expected:
        triples |= make_triples(instance.key, instance.fields)
        classes[instance.key] = instance.class_path
    return TripleSet(triples=triples, classes=classes, provenance={})


def write_corpus(directory) -> None:
    """A miniature corpus with every shape the real one uses.

    Written to disk rather than mocked, because what is being tested is that
    the loader reads the projection schema.org was translated into, and a
    mock would only restate the loader's own assumptions.
    """
    files = {
        "Text": {"title": "Text", "type": "string"},
        "Number": {"title": "Number", "type": "number"},
        "Integer": {"title": "Integer", "$ref": "Number.schema.json", "type": "integer"},
        "Boolean": {"title": "Boolean", "type": "boolean"},
        "Date": {"title": "Date", "type": "string", "format": "date"},
        "Email": {"title": "Email", "$ref": "Text.schema.json", "format": "email"},
        "Thing": {
            "title": "Thing",
            "type": "object",
            "properties": {
                "type": {"type": "array", "items": {"type": "string"}},
                "identifier": {"type": "array", "items": {"$ref": "Text.schema.json"}},
                "name": {"title": "Name", "type": "array", "items": {"$ref": "Text.schema.json"}},
            },
        },
        "Organization": {
            "title": "Organization",
            "description": "An organization.",
            "allOf": [{"$ref": "Thing.schema.json"}],
            "properties": {
                "email": {"type": "array", "items": {"$ref": "Email.schema.json"}},
                "duns": {"type": "array", "items": {"$ref": "Text.schema.json"}},
            },
        },
        "Place": {
            "title": "Place",
            "allOf": [{"$ref": "Thing.schema.json"}],
            "properties": {
                "branchCode": {"type": "array", "items": {"$ref": "Text.schema.json"}},
                "maximumAttendeeCapacity": {"type": "array", "items": {"$ref": "Integer.schema.json"}},
            },
        },
        "LocalBusiness": {
            "title": "LocalBusiness",
            "allOf": [{"$ref": "Organization.schema.json"}, {"$ref": "Place.schema.json"}],
            "properties": {"priceRange": {"type": "array", "items": {"$ref": "Text.schema.json"}}},
        },
        "BookFormatType": {
            "title": "BookFormatType",
            "allOf": [{"$ref": "Thing.schema.json"}],
            "$defs": {
                "member": {
                    "type": "string",
                    "format": "iri-reference",
                    "enum": ["schema:Hardcover", "schema:Paperback"],
                    "x-oold-ui-enum-titles": ["Hardcover", "Paperback"],
                }
            },
        },
        "Book": {
            "title": "Book",
            "description": "A book.",
            "allOf": [{"$ref": "Thing.schema.json"}],
            "properties": {
                "isbn": {"type": "array", "items": {"$ref": "Text.schema.json"}},
                "numberOfPages": {"type": "array", "items": {"$ref": "Integer.schema.json"}},
                "abridged": {"type": "array", "items": {"$ref": "Boolean.schema.json"}},
                "bookFormat": {
                    "type": "array",
                    "items": {"$ref": "BookFormatType.schema.json#/$defs/member"},
                },
                "author": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "format": "iri-reference",
                        "x-oold-range": "Organization.schema.json",
                    },
                },
            },
        },
        "Ticket": {
            "title": "Ticket",
            "allOf": [{"$ref": "Thing.schema.json"}],
            "properties": {
                "issuedBy": {
                    "type": "array",
                    "items": {"type": "string", "format": "iri-reference", "x-oold-range": "Organization.schema.json"},
                },
                "issuedBy_text": {"type": "array", "items": {"$ref": "Text.schema.json"}},
                "totalPrice": {
                    "type": "array",
                    "items": {
                        "anyOf": [{"$ref": "Number.schema.json"}, {"$ref": "Organization.schema.json"}],
                    },
                },
                "status": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "format": "iri-reference",
                        "enum": ["schema:Valid", "schema:Void"],
                        "x-oold-ui-enum-titles": ["Valid", "Void"],
                    },
                },
            },
        },
        "Duration": {"title": "Duration", "$ref": "Text.schema.json", "format": "duration"},
        "PostalAddress": {
            "title": "PostalAddress",
            "allOf": [{"$ref": "Thing.schema.json"}],
            "properties": {
                "streetAddress": {"type": "array", "items": {"$ref": "Text.schema.json"}},
                "postalCode": {"type": "array", "items": {"$ref": "Text.schema.json"}},
            },
        },
        "QuantitativeValue": {
            "title": "QuantitativeValue",
            "allOf": [{"$ref": "Thing.schema.json"}],
            "properties": {
                "value": {"type": "array", "items": {"$ref": "Number.schema.json"}},
                "unitText": {"type": "array", "items": {"$ref": "Text.schema.json"}},
            },
        },
        "Residence": {
            "title": "Residence",
            "allOf": [{"$ref": "Thing.schema.json"}],
            "properties": {
                "address": {
                    "description": "Physical address of the item.",
                    "type": "array",
                    "items": {"anyOf": [{"$ref": "Text.schema.json"}, {"$ref": "PostalAddress.schema.json"}]},
                },
                "address_text": {"type": "array", "items": {"$ref": "Text.schema.json"}},
                "floorSize": {"$ref": "QuantitativeValue.schema.json"},
                "amenityFeature": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"$ref": "PostalAddress.schema.json"},
                            {"$ref": "QuantitativeValue.schema.json"},
                        ]
                    },
                },
                "location": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"type": "string", "format": "iri-reference", "x-oold-range": "Place.schema.json"},
                            {"$ref": "PostalAddress.schema.json"},
                        ]
                    },
                },
                "logo": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"$ref": "Text.schema.json"},
                            {"type": "string", "format": "iri-reference", "x-oold-range": "Organization.schema.json"},
                        ]
                    },
                },
                "hasMeasurement": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"$ref": "Text.schema.json"},
                            {"type": "string", "format": "iri-reference", "x-oold-range": "Organization.schema.json"},
                            {"$ref": "QuantitativeValue.schema.json"},
                        ]
                    },
                },
                "leaseLength": {"type": "array", "items": {"$ref": "Duration.schema.json"}},
            },
        },
        "SingleFamilyResidence": {
            "title": "SingleFamilyResidence",
            "allOf": [{"$ref": "Residence.schema.json"}],
            "properties": {
                "numberOfRooms": {
                    "type": "array",
                    "items": {"anyOf": [{"$ref": "Number.schema.json"}, {"$ref": "QuantitativeValue.schema.json"}]},
                }
            },
        },
    }
    for name, schema in files.items():
        (directory / f"{name}.schema.json").write_text(json.dumps(schema), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path):
    write_corpus(tmp_path)
    return {cls.name: cls for cls in load_classes(tmp_path)}


class TestLoadClasses:
    def test_a_datatype_leaf_is_not_a_class(self, corpus):
        """Text and Integer are what properties hold, not what they describe."""
        assert "Text" not in corpus
        assert "Integer" not in corpus
        assert "Book" in corpus

    def test_the_parent_comes_from_all_of(self, corpus):
        assert corpus["Organization"].parents == ("Thing",)
        assert corpus["Organization"].parent == "Thing"

    def test_both_parents_of_a_multiply_inherited_class_are_kept(self, corpus):
        """LocalBusiness is an Organization and a Place, and needs both."""
        business = corpus["LocalBusiness"]
        assert business.parents == ("Organization", "Place")
        names = {slot.name for slot in business.slots}
        assert {"email", "duns", "branchCode", "maximumAttendeeCapacity"} <= names

    def test_an_inherited_slot_is_marked_as_one(self, corpus):
        book = corpus["Book"]
        assert {slot.name for slot in book.own_slots} == {"isbn", "numberOfPages", "abridged", "bookFormat"}
        assert next(slot for slot in book.slots if slot.name == "name").inherited is True

    def test_a_refined_datatype_resolves_to_what_it_refines(self, corpus):
        """Email is Text with a format, and reading only its type finds nothing."""
        email = next(slot for slot in corpus["Organization"].slots if slot.name == "email")
        assert email.kind is Kind.EMAIL

    def test_an_integer_is_not_a_plain_number(self, corpus):
        pages = next(slot for slot in corpus["Book"].slots if slot.name == "numberOfPages")
        assert pages.kind is Kind.INTEGER

    def test_an_enumerated_slot_carries_its_members(self, corpus):
        book_format = next(slot for slot in corpus["Book"].slots if slot.name == "bookFormat")
        assert book_format.kind is Kind.ENUM
        assert book_format.choices == ("Hardcover", "Paperback")

    def test_an_inline_enumeration_is_read_too(self, corpus):
        """A range spanning several enumerations inlines the union instead."""
        status = next(slot for slot in corpus["Ticket"].slots if slot.name == "status")
        assert status.kind is Kind.ENUM
        assert status.choices == ("Valid", "Void")

    def test_a_node_reference_is_not_a_slot(self, corpus):
        """An author is another entity, and no prose writes down its IRI."""
        assert "author" not in {slot.name for slot in corpus["Book"].slots}
        assert "issuedBy" not in {slot.name for slot in corpus["Ticket"].slots}

    def test_a_node_reference_is_a_link(self, corpus):
        """The same property, read as the edge it is rather than dropped."""
        author = next(link for link in corpus["Book"].links if link.name == "author")
        assert author.ranges == ("Organization",)
        assert {link.name for link in corpus["Ticket"].own_links} == {"issuedBy"}

    def test_a_property_that_resolves_to_a_literal_is_never_a_link(self, corpus):
        """``logo`` is a Text or a reference to an Organization, and text wins."""
        assert "logo" not in {link.name for link in corpus["Residence"].links}
        assert "logo" in {slot.name for slot in corpus["Residence"].slots}

    def test_an_enumeration_member_stays_a_closed_list(self, corpus):
        """schema.org models it as a node, and reading it as one would take
        the enumerations out of the slots that make them worth asking about."""
        assert "bookFormat" not in {link.name for link in corpus["Book"].links}
        assert "status" not in {link.name for link in corpus["Ticket"].links}

    def test_the_projection_companion_key_is_not_a_link_either(self, corpus):
        assert "issuedBy_text" not in {link.name for link in corpus["Ticket"].links}

    def test_the_projection_companion_key_is_left_out(self, corpus):
        """``issuedBy_text`` is an artefact of the projection, not vocabulary."""
        assert "issuedBy_text" not in {slot.name for slot in corpus["Ticket"].slots}

    def test_a_range_that_mixes_a_literal_with_a_reference_keeps_the_literal(self, corpus):
        logo = next(slot for slot in corpus["Residence"].slots if slot.name == "logo")
        assert logo.kind is Kind.TEXT

    def test_serialisation_properties_are_never_slots(self, corpus):
        names = {slot.name for cls in corpus.values() for slot in cls.slots}
        assert "type" not in names
        assert "identifier" not in names

    def test_a_class_carries_its_label_and_description(self, corpus):
        assert corpus["Book"].label == "Book"
        assert corpus["Book"].description == "A book."


class TestNestedObjects:
    """The third thing a property can hold, beside a literal and a reference."""

    def test_an_object_valued_property_is_read_as_nested(self, corpus):
        """``floorSize`` is a QuantitativeValue written where the property is."""
        floor_size = next(item for item in corpus["Residence"].nested if item.name == "floorSize")
        assert floor_size.ranges == ("QuantitativeValue",)

    def test_an_object_valued_property_is_neither_a_slot_nor_a_link(self, corpus):
        residence = corpus["Residence"]
        assert "floorSize" not in {slot.name for slot in residence.slots}
        assert "floorSize" not in {link.name for link in residence.links}

    def test_a_literal_beside_an_object_is_read_as_the_object(self, corpus):
        """``address`` is Text or a PostalAddress, and counting it among the
        literals puts it down as an array of strings with the address nowhere."""
        residence = corpus["Residence"]
        assert "address" not in {slot.name for slot in residence.slots}
        assert next(item for item in residence.nested if item.name == "address").ranges == ("PostalAddress",)

    def test_the_same_rule_holds_for_a_number_beside_an_object(self, corpus):
        """``totalPrice`` is a Number or an Organization, and the object wins."""
        assert "totalPrice" not in {slot.name for slot in corpus["Ticket"].slots}
        assert "totalPrice" in {item.name for item in corpus["Ticket"].nested}

    def test_a_reference_outranks_an_embedding(self, corpus):
        """``location`` offers an IRI to a Place beside an embedded address.

        Reading it as the embedding would take the relation out of the links
        the linked corpus draws its pairs from.
        """
        residence = corpus["Residence"]
        assert "location" in {link.name for link in residence.links}
        assert "location" not in {item.name for item in residence.nested}

    def test_a_property_offering_all_three_readings_is_embedded(self, corpus):
        """``hasMeasurement`` is a Text, a reference and an object at once.

        The three pairwise rules close on each other there, and the embedding
        is what breaks the cycle: the literal has already ruled the reference
        out, so nothing is taken from the links.
        """
        residence = corpus["Residence"]
        assert "hasMeasurement" in {item.name for item in residence.nested}
        assert "hasMeasurement" not in {slot.name for slot in residence.slots}
        assert "hasMeasurement" not in {link.name for link in residence.links}

    def test_an_embedding_keeps_every_class_it_may_hold(self, corpus):
        """A union range is several shapes, and the first is not all of them."""
        amenity = next(item for item in corpus["Residence"].nested if item.name == "amenityFeature")
        assert amenity.ranges == ("PostalAddress", "QuantitativeValue")

    def test_an_embedding_carries_the_description_the_schema_gives_it(self, corpus):
        address = next(item for item in corpus["Residence"].nested if item.name == "address")
        assert address.description == "Physical address of the item."

    def test_a_datatype_modelled_as_a_class_is_still_a_literal(self, corpus):
        """``Duration`` is a schema.org class that bottoms out at a string.

        Deciding what a leaf is by a list of names rather than by the
        datatype walk would read ``leaseLength`` as an object.
        """
        residence = corpus["Residence"]
        assert next(slot for slot in residence.slots if slot.name == "leaseLength").kind is Kind.DURATION
        assert "leaseLength" not in {item.name for item in residence.nested}

    def test_an_enumeration_member_is_not_an_embedding(self, corpus):
        """The reference carries a fragment, which is a member and not a class."""
        assert "bookFormat" not in {item.name for item in corpus["Book"].nested}

    def test_the_projection_companion_key_is_not_embedded_either(self, corpus):
        assert "address_text" not in {item.name for item in corpus["Residence"].nested}

    def test_an_inherited_embedding_is_marked_as_one(self, corpus):
        house = corpus["SingleFamilyResidence"]
        assert {item.name for item in house.own_nested} == {"numberOfRooms"}
        assert next(item for item in house.nested if item.name == "address").inherited is True

    def test_a_class_declares_the_embeddings_it_adds_and_inherits_the_rest(self, corpus):
        house = corpus["SingleFamilyResidence"]
        assert {item.name for item in house.nested} >= {"numberOfRooms", "address", "floorSize"}

    def test_the_three_readings_are_disjoint(self, corpus):
        """A property is a literal, a reference or an object, never two.

        Asserted over every class the corpus holds rather than over the one
        that motivated the reading, because the rule that settles the order is
        a rule about the collection and not about a worked example.
        """
        for cls in corpus.values():
            slots = {slot.name for slot in cls.slots}
            links = {link.name for link in cls.links}
            nested = {item.name for item in cls.nested}
            assert not slots & links, cls.name
            assert not slots & nested, cls.name
            assert not links & nested, cls.name

    def test_no_property_the_schema_declares_falls_between_the_three(self, corpus):
        """Every property of the class that carries all four shapes is read."""
        residence = corpus["Residence"]
        read = (
            {slot.name for slot in residence.own_slots}
            | {link.name for link in residence.own_links}
            | {item.name for item in residence.own_nested}
        )
        assert read == {
            "address",
            "amenityFeature",
            "floorSize",
            "hasMeasurement",
            "leaseLength",
            "location",
            "logo",
        }


class TestDescribableClasses:
    def test_a_class_with_too_few_declared_slots_is_left_out(self):
        """It would be described by Thing's properties and by nothing else."""
        thin = SchemaClass(name="Thin", slots=(Slot(name="name", kind=Kind.TEXT, inherited=True),))
        assert describable_classes([*CLASSES, thin], 3) == CLASSES


class TestSeedValues:
    def test_declared_slots_are_taken_before_inherited_ones(self):
        chosen = {slot.name for slot, _ in seed_values(BOOK, random.Random(3), 5)}  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        assert chosen == {slot.name for slot in BOOK.own_slots}

    def test_a_seed_reproduces_the_values(self):
        first = seed_values(PERSON, random.Random(7), 4)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        second = seed_values(PERSON, random.Random(7), 4)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        assert first == second

    def test_every_value_matches_the_kind_of_its_slot(self):
        for seed in range(20):
            for slot, value in seed_values(EVENT, random.Random(seed), 5):  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
                if slot.kind is Kind.INTEGER:
                    assert isinstance(value, int) and not isinstance(value, bool)
                elif slot.kind is Kind.BOOLEAN:
                    assert isinstance(value, bool)
                elif slot.kind is Kind.ENUM:
                    assert value in slot.choices
                else:
                    assert isinstance(value, str)

    def test_an_email_value_looks_like_one(self):
        values = seed_values(PERSON, random.Random(1), 5)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        email = next(value for slot, value in values if slot.kind is Kind.EMAIL)
        assert "@" in str(email)

    def test_asking_for_more_slots_than_a_class_has_is_refused(self):
        with pytest.raises(ValueError, match="asked for"):
            seed_values(BOOK, random.Random(1), 99)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one


class TestRender:
    def test_the_corpus_writes_from_more_frames_than_the_quantity_one(self):
        """Sixteen frames over thousands of documents are learnable."""
        assert FRAME_COUNT > 40

    def test_every_value_reaches_the_prose(self):
        entity = draw(CLASSES, random.Random(4), 1, 4)[0]  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        text = render(entity, Difficulty.EASY, random.Random(4))  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        for _, value in entity.values:
            assert spell(value) in text

    def test_a_boolean_is_written_as_a_document_writes_it(self):
        assert spell(True) == "true"
        assert spell(False) == "false"

    def test_a_class_name_reads_as_prose(self):
        entity = draw([BOOK], random.Random(1), 1, 3)[0]  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        text = render(entity, Difficulty.EASY, random.Random(1))  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        assert "book" in text
        assert "Book" not in text

    def test_the_catalogue_entry_of_a_renamed_class_carries_no_english(self):
        """Its description would hand back the vocabulary the rename removed."""
        entry = render_class(BOOK, Variant.RENAMED)
        assert "A book." not in entry
        assert "isbn" not in entry
        assert "Hardcover" in entry


class TestVariants:
    """The pretraining-exposure contrast, which is why documents come in pairs."""

    def test_a_renamed_document_contains_no_schema_org_name(self):
        for seed in range(20):
            entities = draw(CLASSES, random.Random(seed), 1, 4)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
            _, renamed = generate_pair(CLASSES, task_id="t", seed=seed)
            for entity in entities:
                assert readable_kind(entity.cls.name) not in renamed.document
                for slot, _ in entity.values:
                    assert readable_kind(slot.name) not in renamed.document

    def test_both_variants_carry_the_same_values(self):
        native, renamed = generate_pair(CLASSES, task_id="t", seed=5)
        assert sorted(map(str, native.expected[0].fields.values())) == sorted(
            map(str, renamed.expected[0].fields.values())
        )

    def test_both_variants_use_the_same_sentences(self):
        """A pair that drifted would look like a vocabulary effect by accident."""
        seed = 11
        entity = draw(CLASSES, random.Random(seed), 1, 4)[0]  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        native, renamed = generate_pair(CLASSES, task_id="t", seed=seed)
        back = renamed.document.replace(
            class_identifier(entity.cls.name, Variant.RENAMED), readable_kind(entity.cls.name)
        )
        for slot, _ in entity.values:
            back = back.replace(property_identifier(slot.name, Variant.RENAMED), readable_kind(slot.name))
        assert back == native.document

    def test_the_variant_is_recorded_on_the_task(self):
        native, renamed = generate_pair(CLASSES, task_id="t", seed=2)
        assert native.variant is Variant.NATIVE
        assert renamed.variant is Variant.RENAMED
        assert native.id.endswith("-native")
        assert renamed.id.endswith("-renamed")

    def test_an_opaque_identifier_does_not_move_between_runs(self):
        """A per-task renaming would make a shared catalogue impossible."""
        assert opaque_name("Book", "Q") == opaque_name("Book", "Q")
        assert opaque_name("Book", "Q") != opaque_name("Person", "Q")

    def test_a_class_and_a_property_of_the_same_name_stay_apart(self):
        assert class_identifier("name", Variant.RENAMED) != property_identifier("name", Variant.RENAMED)

    def test_the_renamed_class_is_what_the_answer_is_graded_against(self):
        _, renamed = generate_pair(CLASSES, task_id="t", seed=3)
        assert renamed.expected[0].class_path.startswith("Q")

    def test_a_collision_is_refused_rather_than_merged(self, monkeypatch):
        """Two names folded onto one identifier would look like a class error.

        Forced, because forty bits over a corpus of this size will not collide
        on its own, which is exactly why the guard has to be exercised rather
        than trusted.
        """
        monkeypatch.setattr(schemaorg, "opaque_name", lambda name, prefix, salt="": f"{prefix}0")
        with pytest.raises(ValueError, match="claimed by both"):
            rename_map(["Book", "Person"], "Q")

    def test_renaming_the_whole_corpus_produces_no_collision(self):
        names = [cls.name for cls in CLASSES]
        assert len(set(rename_map(names, "Q").values())) == len(names)


class TestGenerateTask:
    def test_a_seed_reproduces_the_document_exactly(self):
        first = generate_task(CLASSES, task_id="t1", seed=9)
        second = generate_task(CLASSES, task_id="t1", seed=9)
        assert first.document == second.document
        assert first.corpus.content_hash == second.corpus.content_hash

    def test_a_different_seed_gives_a_different_document(self):
        first = generate_task(CLASSES, task_id="t1", seed=9)
        second = generate_task(CLASSES, task_id="t1", seed=10)
        assert first.document != second.document

    def test_the_content_hash_covers_the_document(self):
        task = generate_task(CLASSES, task_id="t1", seed=2)
        assert task.corpus.content_hash == hashlib.sha256(task.document.encode("utf-8")).hexdigest()

    @pytest.mark.parametrize("difficulty", [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD])
    def test_every_difficulty_still_contains_its_answer(self, difficulty):
        task = generate_task(CLASSES, task_id="t1", seed=4, difficulty=difficulty, n_entities=2)
        assert task.difficulty is difficulty
        for instance in task.expected:
            for value in instance.fields.values():
                assert spell(value) in task.document

    def test_harder_prose_is_longer_than_plain_prose(self):
        plain = generate_task(CLASSES, task_id="t1", seed=6, difficulty=Difficulty.EASY)
        separated = generate_task(CLASSES, task_id="t1", seed=6, difficulty=Difficulty.MEDIUM)
        embedded = generate_task(CLASSES, task_id="t1", seed=6, difficulty=Difficulty.HARD)
        assert len(plain.document) < len(separated.document) < len(embedded.document)

    def test_the_split_label_is_carried(self):
        task = generate_task(CLASSES, task_id="t1", seed=1, split=Split.TEST)
        assert task.split is Split.TEST

    def test_entity_keys_are_unique(self):
        task = generate_task(CLASSES, task_id="t1", seed=8, n_entities=3)
        keys = [instance.key for instance in task.expected]
        assert len(set(keys)) == len(keys)

    def test_the_class_each_entity_came_from_is_recorded(self):
        """A renamed task's class path is opaque, so a report needs this."""
        task = generate_task(CLASSES, task_id="t1", seed=1)
        assert task.notes is not None
        assert task.notes.startswith("variant=native,classes=")

    def test_asking_for_more_entities_than_exist_is_refused(self):
        with pytest.raises(ValueError, match="corpus offers"):
            generate_task(CLASSES, task_id="t1", seed=1, n_entities=99)

    def test_a_corpus_with_no_usable_class_is_refused(self):
        with pytest.raises(ValueError, match=r"no schema\.org class"):
            generate_task([SchemaClass(name="Bare", slots=())], task_id="t1", seed=1)

    def test_a_catalogue_that_omits_the_answer_is_refused(self):
        with pytest.raises(ValueError, match="catalogue omits"):
            generate_task(CLASSES, task_id="t1", seed=1, catalogue=("Nothing",))

    def test_a_described_catalogue_reaches_the_task(self):
        task = generate_task(
            CLASSES,
            task_id="t1",
            seed=1,
            catalogue=tuple(cls.name for cls in CLASSES),
            describe_catalogue=True,
        )
        assert task.catalogue_text is not None
        assert "A book." in task.catalogue_text["Book"]


class TestMultipleEntities:
    """Several records are a list, and each one names the class it belongs to.

    With more than one subject on the page a value that is not attached to one
    is unattributable, which is the failure the quantity corpus sidesteps by
    having no subjects at all.
    """

    def test_several_entities_render_as_a_list(self):
        task = generate_task(CLASSES, task_id="t", seed=5, n_entities=3)
        assert task.document.startswith("Records:")
        assert task.document.count("\n- ") == 3

    def test_one_entity_stays_a_paragraph(self):
        task = generate_task(CLASSES, task_id="t", seed=5)
        assert "Records:" not in task.document

    def test_each_entity_keeps_its_own_values(self):
        task = generate_task(CLASSES, task_id="t", seed=5, n_entities=3)
        for instance in task.expected:
            for value in instance.fields.values():
                assert spell(value) in task.document


class TestTheSeamCloses:
    """Corpus to task to score, with no model involved.

    A generator that emits an answer the grader cannot recognise would look
    fine on both sides and score every arm at zero.
    """

    @pytest.mark.parametrize("difficulty", [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD])
    @pytest.mark.parametrize("variant", [Variant.NATIVE, Variant.RENAMED])
    def test_a_perfect_answer_scores_one(self, difficulty, variant):
        task = generate_task(CLASSES, task_id="t1", seed=11, difficulty=difficulty, n_entities=3, variant=variant)
        result = score_task(task, perfect_answer(task))
        assert result.primary == pytest.approx(1.0)
        assert result.dimensions[Dimension.CLASS].f1 == pytest.approx(1.0)
        assert result.dimensions[Dimension.PROPERTY].f1 == pytest.approx(1.0)

    def test_an_answer_from_a_different_document_scores_zero(self):
        task = generate_task(CLASSES, task_id="t1", seed=12, n_entities=2)
        other = generate_task(CLASSES, task_id="t2", seed=9999, n_entities=2)
        assert score_task(task, perfect_answer(other)).primary == 0.0

    def test_an_empty_answer_scores_zero(self):
        task = generate_task(CLASSES, task_id="t1", seed=13, n_entities=2)
        empty = TripleSet(triples=frozenset(), classes={}, provenance={})
        assert score_task(task, empty).primary == 0.0

    def test_the_native_answer_does_not_pass_for_the_renamed_task(self):
        """The two vocabularies are different answers to the same facts."""
        native, renamed = generate_pair(CLASSES, task_id="t1", seed=14)
        assert score_task(renamed, perfect_answer(native)).dimensions[Dimension.CLASS].f1 == 0.0

    @pytest.mark.parametrize("difficulty", [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD])
    def test_a_perfect_answer_scores_one_through_the_extractor(self, difficulty):
        """The same check, but down the path a model's answer takes.

        The test above hands the grader triples built straight from the task,
        so the extractor never runs and an extractor that mangles a shape the
        generator emits stays invisible. That gap hid a real ceiling: see
        :class:`TestValueAndUnitOnOneEntity`.
        """
        task = generate_task(CLASSES, task_id="t1", seed=11, difficulty=difficulty, n_entities=3)
        result = score_task(task, extract_json(json.loads(_as_json_answer(task))))
        assert result.primary == pytest.approx(1.0)


def _as_json_answer(task) -> str:
    """The task's own answer, written the way a perfect model would write it."""
    return json.dumps(
        [{"type": instance.class_path, **instance.fields} for instance in task.expected],
        default=str,
    )


class TestValueAndUnitOnOneEntity:
    """A class whose own properties are named ``value`` and ``unitCode``.

    The extractor folds any value and unit found together into one quantity
    triple, which is what an unconstrained arm's ``{"amount": 1.75, "units":
    "m"}`` has to become. schema.org has classes that declare those two as
    ordinary properties, and for those the folding is wrong: three expected
    triples arrive as one and the task cannot score above 0.67.

    It is left in rather than fixed, and the reason is that the extractor is
    deliberately blind to the schema. One extractor reads every arm, so it
    cannot consult the class to decide whether a value and a unit belong
    together. Excluding these classes from the pool is the fix, and it has to
    wait for a grid that runs native and renamed together, because changing
    the pool under one half of that pair makes the contrast unreadable.

    Measured on the 120 tasks of ``g3b``: two are affected, both
    ``PropertyValue``, so the ceiling is 0.9945 rather than 1.00. It applies
    to every arm and model equally and the design is paired, so it shifts no
    comparison.
    """

    def test_value_and_unit_collapse_into_one_triple(self):
        task = generate_task([PROPERTY_VALUE], task_id="t1", seed=3, difficulty=Difficulty.HARD, n_entities=1)
        result = score_task(task, extract_json(json.loads(_as_json_answer(task))))
        assert result.primary < 1.0

    def test_the_triples_the_task_declares_are_still_three(self):
        """The loss is the extractor's, not the generator's."""
        task = generate_task([PROPERTY_VALUE], task_id="t1", seed=3, difficulty=Difficulty.HARD, n_entities=1)
        assert score_task(task, perfect_answer(task)).primary == pytest.approx(1.0)


class TestTheCatalogueFollowsTheVariant:
    """A caller builds one catalogue and gets both variants back."""

    def pool(self):
        return [
            SchemaClass(
                name=name,
                slots=(
                    Slot(name=f"{name.lower()}A", kind=Kind.TEXT),
                    Slot(name=f"{name.lower()}B", kind=Kind.NUMBER),
                    Slot(name=f"{name.lower()}C", kind=Kind.TEXT),
                    Slot(name=f"{name.lower()}D", kind=Kind.NUMBER),
                ),
            )
            for name in ("Alpha", "Beta", "Gamma")
        ]

    def catalogue(self, pool):
        return tuple(class_identifier(cls.name, Variant.NATIVE) for cls in pool)

    def test_the_renamed_task_is_offered_renamed_classes(self):
        """Otherwise its answer is opaque and its catalogue is not."""
        pool = self.pool()
        _, renamed = generate_pair(pool, task_id="t", seed=1, n_slots=3, catalogue=self.catalogue(pool))
        assert all(name.startswith("Q") for name in renamed.catalogue or [])

    def test_each_variant_holds_its_own_answer(self):
        pool = self.pool()
        for seed in range(12):
            for task in generate_pair(pool, task_id=f"t{seed}", seed=seed, n_slots=3, catalogue=self.catalogue(pool)):
                assert task.expected[0].class_path in (task.catalogue or [])

    def test_both_catalogues_are_the_same_size(self):
        """The pair differs in the names and in nothing else."""
        pool = self.pool()
        native, renamed = generate_pair(pool, task_id="t", seed=1, n_slots=3, catalogue=self.catalogue(pool))
        assert len(native.catalogue or []) == len(renamed.catalogue or []) == 3

    def test_a_renamed_entry_keeps_no_english(self):
        """Describing it with the label would hand back what renaming removed."""
        pool = self.pool()
        _, renamed = generate_pair(
            pool, task_id="t", seed=1, n_slots=3, catalogue=self.catalogue(pool), describe_catalogue=True
        )
        text = " ".join((renamed.catalogue_text or {}).values())
        assert "Alpha" not in text
        assert "alphaA" not in text


TWIN = SchemaClass(
    name="Twin",
    slots=(
        Slot(name="pages", kind=Kind.INTEGER),
        Slot(name="short", kind=Kind.BOOLEAN),
        Slot(name="format", kind=Kind.ENUM, choices=("Hardcover", "Paperback")),
    ),
)
"""A class Book cannot be told apart from by the forms of its values."""


class TestTheLabelledCorpusDoesNotMove:
    """Every measured result rests on these exact sentences.

    A generator that drifted would leave the runs behind it incomparable
    without any other test failing, so the documents are pinned rather than
    described.
    """

    @pytest.mark.parametrize(
        ("difficulty", "document"),
        [
            (
                Difficulty.EASY,
                "The sheet covers a single entry of type event. The maximum attendee capacity was noted as 8852. "
                "The is accessible for free is given as false. Under event status the sheet has EventScheduled. "
                "It carries the duration PT1H16M.",
            ),
            (
                Difficulty.MEDIUM,
                "The sheet covers a single entry of type event. The value 8852 was entered. Its label, further "
                "down, is maximum attendee capacity. The is accessible for free is given as false. There is "
                "EventScheduled on the sheet. The event status field is where it goes. It carries the duration "
                "PT1H16M.",
            ),
            (
                Difficulty.HARD,
                "The sheet covers a single entry of type event. The value 8852 was entered. Its label, further "
                "down, is maximum attendee capacity. The is accessible for free is given as false. The entry was "
                "copied into the ledger unchanged. Someone noted EventScheduled. Which field that was is given "
                "below as event status. It was stamped PT1H16M for duration. No correction was made afterwards.",
            ),
        ],
    )
    def test_a_fixed_seed_writes_what_it_wrote(self, difficulty, document):
        assert generate_task(CLASSES, task_id="t", seed=17, difficulty=difficulty).document == document

    def test_the_whole_grid_of_documents_hashes_as_it_did(self):
        """720 documents, both variants, so drift anywhere is caught."""
        digest = hashlib.sha256()
        for seed in range(40):
            for difficulty in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
                for n_entities in (1, 2, 3):
                    pair = generate_pair(
                        CLASSES, task_id=f"t{seed}", seed=seed, difficulty=difficulty, n_entities=n_entities
                    )
                    for task in pair:
                        digest.update(task.document.encode("utf-8"))
        assert digest.hexdigest() == "cc4b2a506336db3570957fa0b319346e60af3db58da4c175bcdee6fa09c84e46"


class TestLegibleSlots:
    """Which slots a value can point at when nothing names it."""

    def test_two_slots_of_one_form_are_both_dropped(self):
        """Which of the pair a text value belongs to would be a coin toss."""
        assert {slot.name for slot in legible_slots(BOOK)} == {"numberOfPages", "abridged", "bookFormat"}

    def test_an_integer_and_a_number_are_one_form(self):
        """An integer satisfies a number slot, so it rules neither out."""
        assert form_of(Slot(name="pages", kind=Kind.INTEGER)) is Form.NUMERIC
        assert form_of(Slot(name="height", kind=Kind.NUMBER)) is Form.NUMERIC
        mixed = SchemaClass(
            name="Mixed",
            slots=(
                Slot(name="count", kind=Kind.INTEGER),
                Slot(name="size", kind=Kind.NUMBER),
                Slot(name="when", kind=Kind.DATE),
            ),
        )
        assert {slot.name for slot in legible_slots(mixed)} == {"when"}

    def test_enumerations_that_never_meet_both_stay(self):
        """A member of a closed list points at the one list that holds it."""
        assert len(legible_slots(EVENT)) == 5

    def test_enumerations_that_share_a_member_both_go(self):
        overlapping = SchemaClass(
            name="Overlapping",
            slots=(
                Slot(name="first", kind=Kind.ENUM, choices=("Red", "Blue")),
                Slot(name="second", kind=Kind.ENUM, choices=("Blue", "Green")),
                Slot(name="third", kind=Kind.BOOLEAN),
            ),
        )
        assert {slot.name for slot in legible_slots(overlapping)} == {"third"}

    def test_a_text_slot_does_not_contest_an_enumeration(self):
        """Otherwise no closed list is legible and the mode has no signal left."""
        assert "bookFormat" in {slot.name for slot in legible_slots(BOOK)}

    def test_an_inherited_slot_is_never_drawn_from(self):
        """A document made of Thing's properties points at no class at all."""
        assert all(not slot.inherited for cls in CLASSES for slot in legible_slots(cls))


class TestIdentifyingSets:
    """A document that names no class has to be told apart by its values."""

    def test_a_set_another_class_could_take_is_not_offered(self):
        assert identifying_sets(BOOK, [BOOK, TWIN], 3) == ()
        assert identifying_sets(BOOK, CLASSES, 3) != ()

    def test_a_class_no_set_identifies_is_not_in_the_pool(self):
        assert implied_classes([BOOK, TWIN], 3) == []

    def test_the_pool_thins_as_a_document_asks_for_more_slots(self):
        """Stated because it is the price of the mode, not a defect of it."""
        assert [cls.name for cls in implied_classes(CLASSES, 3)] == ["Book", "Person", "Event"]
        assert [cls.name for cls in implied_classes(CLASSES, 4)] == ["Event"]

    def test_a_held_out_class_is_told_apart_from_the_catalogue_and_not_the_pool(self):
        assert implied_classes([BOOK], 3) == [BOOK]
        assert implied_classes([BOOK], 3, against=[BOOK, TWIN]) == []


class TestImpliedDocuments:
    """Prose that states its values and names neither class nor property."""

    def implied(self, seed, difficulty=Difficulty.HARD, n_entities=1):
        return generate_task(
            CLASSES,
            task_id=f"t{seed}",
            seed=seed,
            difficulty=difficulty,
            n_entities=n_entities,
            n_slots=3,
            labelling=Labelling.IMPLIED,
        )

    def test_no_property_name_reaches_the_prose(self):
        for seed in range(30):
            task = self.implied(seed)
            for name in task.expected[0].fields:
                assert readable_kind(name) not in task.document

    def test_no_class_name_reaches_the_prose(self):
        for seed in range(30):
            task = self.implied(seed)
            assert readable_kind(task.expected[0].class_path) not in task.document

    def test_every_value_still_reaches_the_prose(self):
        for seed in range(30):
            task = self.implied(seed)
            for value in task.expected[0].fields.values():
                assert spell(value) in task.document

    def test_the_two_variants_are_the_same_document(self):
        """With no vocabulary on the page the pair differs in the catalogue alone."""
        native, renamed = generate_pair(CLASSES, task_id="t", seed=5, n_slots=3, labelling=Labelling.IMPLIED)
        assert native.document == renamed.document
        assert native.expected[0].class_path != renamed.expected[0].class_path

    def test_the_answer_surface_is_what_the_class_declares(self):
        """``name`` takes any text, so offering it makes every text value arguable."""
        catalogue = tuple(class_identifier(cls.name, Variant.NATIVE) for cls in CLASSES)
        task = generate_task(
            CLASSES,
            task_id="t",
            seed=5,
            n_slots=3,
            catalogue=catalogue,
            describe_catalogue=True,
            labelling=Labelling.IMPLIED,
        )
        assert set((task.branches or {})["Book"]) == {slot.name for slot in BOOK.own_slots}
        assert task.class_parents is None

    def test_a_catalogue_the_model_cannot_read_is_refused(self):
        with pytest.raises(ValueError, match="describe_catalogue"):
            generate_task(CLASSES, task_id="t", seed=1, n_slots=3, catalogue=("Book",), labelling=Labelling.IMPLIED)

    def test_a_corpus_no_document_can_be_built_from_is_refused(self):
        with pytest.raises(ValueError, match="its values alone identify"):
            generate_task([BOOK, TWIN], task_id="t", seed=1, n_slots=3, labelling=Labelling.IMPLIED)

    def test_asking_for_more_entities_than_the_thinned_pool_holds_is_refused(self):
        with pytest.raises(ValueError, match="corpus offers"):
            generate_task(CLASSES, task_id="t", seed=1, n_slots=3, n_entities=9, labelling=Labelling.IMPLIED)

    def test_a_class_with_no_identifying_set_cannot_be_filled(self):
        """Reached when a caller draws from a pool wider than the catalogue."""
        with pytest.raises(ValueError, match="tell it apart"):
            schemaorg.implied_values(BOOK, random.Random(1), 3, [BOOK, TWIN])  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one

    def test_harder_prose_is_longer_than_plain_prose(self):
        plain = self.implied(6, Difficulty.EASY)
        separated = self.implied(6, Difficulty.MEDIUM)
        embedded = self.implied(6, Difficulty.HARD)
        assert len(plain.document) < len(separated.document) < len(embedded.document)

    def test_the_corpus_writes_from_more_frames_than_the_quantity_one(self):
        assert IMPLIED_FRAME_COUNT > 40
        assert IMPLIED_FRAME_COUNT < FRAME_COUNT

    def test_several_entities_carry_no_class_line(self):
        task = self.implied(5, n_entities=3)
        assert task.document.startswith("Records:")
        assert task.document.count("\n- ") == 3
        for cls in CLASSES:
            assert readable_kind(cls.name) not in task.document

    def test_a_boolean_gets_a_frame_that_can_hold_one(self):
        """A bare "the sheet has true on it" reads as a generation artefact."""
        entity = draw(CLASSES, random.Random(5), 1, 3, Labelling.IMPLIED)[0]  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        text = render(entity, Difficulty.EASY, random.Random(5), labelling=Labelling.IMPLIED)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        assert "has true on it" not in text
        assert "has false on it" not in text


class TestTheImpliedSeamCloses:
    """Corpus to task to score, for a document that names nothing."""

    def implied(self, seed, difficulty=Difficulty.HARD, n_entities=1):
        return generate_task(
            CLASSES,
            task_id=f"t{seed}",
            seed=seed,
            difficulty=difficulty,
            n_entities=n_entities,
            n_slots=3,
            labelling=Labelling.IMPLIED,
        )

    @pytest.mark.parametrize("difficulty", [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD])
    @pytest.mark.parametrize("variant", [Variant.NATIVE, Variant.RENAMED])
    def test_a_perfect_answer_scores_one(self, difficulty, variant):
        """What the ambiguity decision buys: no slot is drawn that form cannot place."""
        pair = generate_pair(
            CLASSES, task_id="t", seed=11, difficulty=difficulty, n_entities=3, n_slots=3, labelling=Labelling.IMPLIED
        )
        task = pair[0] if variant is Variant.NATIVE else pair[1]
        result = score_task(task, perfect_answer(task))
        assert result.primary == pytest.approx(1.0)
        assert result.dimensions[Dimension.CLASS].f1 == pytest.approx(1.0)
        assert result.dimensions[Dimension.PROPERTY].f1 == pytest.approx(1.0)

    @pytest.mark.parametrize("difficulty", [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD])
    def test_a_perfect_answer_scores_one_through_the_extractor(self, difficulty):
        task = self.implied(11, difficulty, n_entities=3)
        assert score_task(task, extract_json(json.loads(_as_json_answer(task)))).primary == pytest.approx(1.0)

    def test_an_empty_answer_scores_zero(self):
        empty = TripleSet(triples=frozenset(), classes={}, provenance={})
        assert score_task(self.implied(13, n_entities=2), empty).primary == 0.0

    def test_an_answer_from_a_different_document_scores_zero(self):
        task = self.implied(12, n_entities=2)
        other = self.implied(1012, n_entities=2)
        assert score_task(task, perfect_answer(other)).primary == 0.0

    def test_the_floor_two_documents_share_is_the_value_space(self):
        """A booleans-and-enumerations pool agrees by accident now and then.

        Measured rather than engineered away, the way the labelled corpus
        states its own floor: the slots that make this happen are the closed
        lists, which are most of what this mode has left to draw from.
        """
        scores = [
            score_task(self.implied(seed), perfect_answer(self.implied(1000 + seed))).primary for seed in range(200)
        ]
        assert sum(score == 0.0 for score in scores) == 177
        assert max(scores) == pytest.approx(2 / 3)


RESPELLED = {Kind.DATE, Kind.DATETIME, Kind.TIME, Kind.DURATION, Kind.BOOLEAN, Kind.NUMBER, Kind.INTEGER}
"""The kinds the written notation gives a second form to."""


def _answered(instance, variant):
    """The slot behind each field of one expected instance, and its value.

    A renamed task carries opaque class and property identifiers, so the slot a
    field came from has to be looked up under the variant the task was written
    in and not by its schema.org name.
    """
    by_identifier = {class_identifier(cls.name, variant): cls for cls in WRITTEN_CLASSES}
    cls = by_identifier[instance.class_path]
    slots = {property_identifier(slot.name, variant): slot for slot in cls.slots}
    return [(slots[name], value) for name, value in instance.fields.items()]


def grid(classes=None, **overrides):
    """Every task the notation guard and the round trip walk.

    1,440 records: forty seeds, three difficulties, one to three entities, both
    labellings, both variants. Wide enough that drift in any frame, any pool or
    any field of the record shows up.
    """
    for seed in range(40):
        for difficulty in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
            for n_entities in (1, 2, 3):
                for labelling in (Labelling.NAMED, Labelling.IMPLIED):
                    yield from generate_pair(
                        classes if classes is not None else CLASSES,
                        task_id=f"t{seed}",
                        seed=seed,
                        difficulty=difficulty,
                        n_entities=n_entities,
                        n_slots=3,
                        labelling=labelling,
                        **overrides,
                    )


class TestTheDefaultNotationHasNotMoved:
    """The guard every measured result rests on.

    The grid above pins the documents. This pins the whole record, so a change
    to the catalogue, the branches, the answer schema or the notes is caught
    too, and none of those is visible in the prose.
    """

    def test_the_whole_grid_of_records_hashes_as_it_did(self):
        """Defaults excluded, so a field added to the record with a default
        cannot move this. The guard is about what the corpus says, and a slot
        nothing fills says nothing: re-pinning a digest for a schema addition
        is how a guard stops guarding.

        It does move when the corpus starts saying something it did not, which
        is what recording a mention per entity did. That is a different event
        from a rendering change, and only the second makes two scores
        incomparable, so read this digest with what moved it rather than as a
        comparability verdict on its own."""
        digest = hashlib.sha256()
        for task in grid():
            digest.update(task.model_dump_json(exclude_defaults=True).encode("utf-8"))
        # Moved 2026-10-04 because TaskRecord gained catalogue_enums, which
        # every record serialises. schema.org declares no unit slot, so
        # nothing it shows a model changed; only the shape of the record did.
        # The quantity pin moved for a different and larger reason, which is
        # recorded there.
        assert digest.hexdigest() == "631c9449224bdc622a0944e3f7dda268e46114cadbb57c5063061649e8f5fe29"

    def test_canonical_is_what_a_caller_gets_without_asking(self):
        assert generate_task(CLASSES, task_id="t", seed=3) == generate_task(
            CLASSES, task_id="t", seed=3, notation=Notation.CANONICAL
        )

    def test_the_schema_form_still_reaches_the_page(self):
        """The fault the written notation exists to fix, stated as a test."""
        task = generate_task(CLASSES, task_id="t", seed=17)
        assert "PT1H16M" in task.document
        assert "false" in task.document


class TestWrittenValues:
    """One slot kind at a time, with the inverse asserted beside the form."""

    @pytest.mark.parametrize(
        ("kind", "value", "written"),
        [
            (Kind.DATE, "2008-11-05", "5 November 2008"),
            (Kind.DATE, "1998-01-31", "31 January 1998"),
            (Kind.DATETIME, "2000-05-13T22:55:18Z", "13 May 2000 at 10:55:18 pm UTC"),
            (Kind.TIME, "22:55:18", "10:55:18 pm"),
            (Kind.TIME, "00:00:00", "12:00:00 am"),
            (Kind.TIME, "12:00:00", "12:00:00 pm"),
            (Kind.DURATION, "PT3H18M", "3 h 18 min"),
            (Kind.DURATION, "PT45M", "45 min"),
            (Kind.DURATION, "P1M", "1 mo"),
            (Kind.BOOLEAN, True, "yes"),
            (Kind.BOOLEAN, False, "no"),
            (Kind.NUMBER, 76037.1179, "76,037.1179"),
            (Kind.INTEGER, 8852, "8,852"),
            (Kind.INTEGER, 42, "42"),
        ],
    )
    def test_a_value_is_written_as_a_document_writes_it(self, kind, value, written):
        assert written_value(kind, value) == written

    @pytest.mark.parametrize(
        ("kind", "value"),
        [
            (Kind.DATE, "2008-11-05"),
            (Kind.DATETIME, "2000-05-13T22:55:18Z"),
            (Kind.TIME, "00:00:00"),
            (Kind.TIME, "12:00:00"),
            (Kind.DURATION, "PT3H18M"),
            (Kind.BOOLEAN, True),
            (Kind.NUMBER, 76037.1179),
            (Kind.INTEGER, 8852),
        ],
    )
    def test_the_inverse_returns_the_value_and_its_type(self, kind, value):
        back = canonical_value(kind, written_value(kind, value))
        assert back == value
        assert type(back) is type(value)

    @pytest.mark.parametrize("kind", [Kind.TEXT, Kind.URL, Kind.EMAIL, Kind.ENUM])
    def test_a_kind_a_document_already_writes_is_left_alone(self, kind):
        """Rewriting these would invent a convention instead of following one."""
        assert written_value(kind, "Calder Wynn") == "Calder Wynn"
        assert canonical_value(kind, "Calder Wynn") == "Calder Wynn"

    def test_every_hour_of_the_day_survives_the_twelve_hour_clock(self):
        """Midnight and noon are the two a twelve-hour clock usually loses."""
        clocks = [f"{hour:02d}:17:04" for hour in range(24)]
        assert len({written_value(Kind.TIME, clock) for clock in clocks}) == 24
        assert [canonical_value(Kind.TIME, written_value(Kind.TIME, clock)) for clock in clocks] == clocks

    def test_a_duration_no_document_can_write_is_refused(self):
        with pytest.raises(ValueError, match="no document could write"):
            written_value(Kind.DURATION, "P")

    def test_a_written_value_needs_the_kind_of_its_slot(self):
        """A mode that fell back to the canonical form would report the fallback."""
        with pytest.raises(ValueError, match="needs the kind"):
            spell("2008-11-05", None, Notation.WRITTEN)


class TestWhyTheOtherFormsAreDeclined:
    """Each entry of :data:`DECLINED` is a collision, not a preference."""

    def test_the_table_gives_a_reason_for_every_form(self):
        assert len(DECLINED) == 7
        assert all(form and reason for form, reason in DECLINED)

    def test_a_slash_separated_date_is_two_dates(self):
        """The reason a long form is used, spelled as the ambiguity it avoids."""
        assert canonical_date("5 November 2008") != canonical_date("11 May 2008")
        assert "05/11/2008" in dict(DECLINED)

    def test_a_bare_clock_duration_is_two_durations(self):
        """``3:18`` is three hours and eighteen minutes, and three minutes and
        eighteen seconds, and it is also how this module writes a time."""
        assert canonical_duration("3 h 18 min") == "PT3H18M"
        assert canonical_duration("3 min 18 s") == "PT3M18S"
        assert canonical_time("3:18:00 am") == "03:18:00"

    def test_a_month_and_a_minute_stay_apart(self):
        """ISO 8601 spells both ``M`` and tells them apart by position."""
        assert canonical_duration("1 mo") == "P1M"
        assert canonical_duration("1 min") == "PT1M"

    def test_dropping_the_seconds_would_lose_a_third_of_the_answer(self):
        assert written_value(Kind.DATETIME, "2000-05-13T22:55:18Z").endswith(":18 pm UTC")


class TestRecoveringTheAnswerFromTheText:
    """Every written document has to be readable back to its own answer.

    Not spot-checked: the whole grid, every field, by the documented rule and
    nothing else. An expected value no rule reaches from the page is a task
    with no correct answer.
    """

    def test_every_field_reads_back_to_what_it_was(self):
        checked = 0
        for task in grid(WRITTEN_CLASSES, notation=Notation.WRITTEN):
            for instance in task.expected:
                for slot, value in _answered(instance, task.variant):
                    written = written_value(slot.kind, value)
                    assert written in task.document
                    assert canonical_value(slot.kind, written) == value
                    checked += 1
        assert checked == 8640

    def test_the_grid_exercises_every_kind_the_mode_respells(self):
        """A round trip that never saw a clock would vouch for nothing."""
        drawn = {
            slot.kind
            for task in grid(WRITTEN_CLASSES, notation=Notation.WRITTEN)
            for instance in task.expected
            for slot, _ in _answered(instance, task.variant)
        }
        assert drawn >= RESPELLED


class TestWrittenDocuments:
    def test_a_fixed_seed_writes_the_form_where_it_wrote_the_schema(self):
        canonical = generate_task(CLASSES, task_id="t", seed=17)
        written = generate_task(CLASSES, task_id="t", seed=17, notation=Notation.WRITTEN)
        assert canonical.document == (
            "The sheet covers a single entry of type event. The maximum attendee capacity was noted as 8852. "
            "The is accessible for free is given as false. Under event status the sheet has EventScheduled. "
            "It carries the duration PT1H16M."
        )
        assert written.document == (
            "The sheet covers a single entry of type event. The maximum attendee capacity was noted as 8,852. "
            "The is accessible for free is given as no. Under event status the sheet has EventScheduled. "
            "It carries the duration 1 h 16 min."
        )
        assert canonical.expected == written.expected

    def test_the_notation_is_recorded_on_the_task(self):
        task = generate_task(CLASSES, task_id="t", seed=1, notation=Notation.WRITTEN)
        assert task.notes is not None
        assert task.notes.endswith(",notation=written")

    def test_most_of_the_grid_moves_and_the_rest_is_counted(self):
        """The documents that stay are the draws with no respelled slot in them.

        Reported rather than engineered away. A class whose declared properties
        are text, a URL and an enumeration is written the same either way, and
        the alternative is to stop drawing those slots, which would narrow the
        corpus to buy a number.
        """
        moved = sum(
            1
            for old, new in zip(grid(WRITTEN_CLASSES), grid(WRITTEN_CLASSES, notation=Notation.WRITTEN), strict=True)
            if old.document != new.document
        )
        assert moved == 1422

    def test_an_enumeration_member_is_left_canonical(self):
        """Out of scope on purpose: nothing deterministic publishes a phrase
        for ``EventScheduled``, so inventing one would be authoring."""
        task = generate_task(CLASSES, task_id="t", seed=17, notation=Notation.WRITTEN)
        assert "EventScheduled" in task.document

    def test_a_catalogue_that_never_states_a_kind_is_refused(self):
        """The form the answer takes is no longer on the page."""
        with pytest.raises(ValueError, match="what form an answer takes"):
            generate_task(CLASSES, task_id="t", seed=1, catalogue=("Book",), notation=Notation.WRITTEN)

    def test_a_described_catalogue_is_accepted(self):
        task = generate_task(
            CLASSES,
            task_id="t",
            seed=1,
            catalogue=tuple(cls.name for cls in CLASSES),
            describe_catalogue=True,
            notation=Notation.WRITTEN,
        )
        assert task.catalogue_text is not None
        assert "(duration)" in task.catalogue_text["Event"]


class TestTheWrittenModeComposesWithTheImplied:
    """The interaction that would have gone wrong quietly.

    An implied document says which class it is by the form of its values, so a
    change to how a value is written could have broken the identification the
    pool promises. It does not, and the reason is that the pool is read off the
    schema while the forms stay pairwise apart on the page.
    """

    def test_the_pool_is_the_same_set_of_classes(self):
        """:func:`legible_slots` reads the schema and never the page."""
        assert [cls.name for cls in implied_classes(WRITTEN_CLASSES, 3)] == [
            "Book",
            "Person",
            "Event",
            "ServicePeriod",
            "DeliveryEvent",
        ]

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            (Kind.DATE, Kind.DATETIME),
            (Kind.TIME, Kind.DATETIME),
            (Kind.TIME, Kind.DURATION),
            (Kind.NUMBER, Kind.DATE),
            (Kind.BOOLEAN, Kind.ENUM),
        ],
    )
    def test_two_forms_a_reader_has_to_tell_apart_stay_apart(self, left, right):
        rng = random.Random(7)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
        slots = {
            Kind.DATE: Slot(name="a", kind=Kind.DATE),
            Kind.DATETIME: Slot(name="b", kind=Kind.DATETIME),
            Kind.TIME: Slot(name="c", kind=Kind.TIME),
            Kind.DURATION: Slot(name="d", kind=Kind.DURATION),
            Kind.NUMBER: Slot(name="e", kind=Kind.NUMBER),
            Kind.BOOLEAN: Slot(name="f", kind=Kind.BOOLEAN),
            Kind.ENUM: Slot(name="g", kind=Kind.ENUM, choices=("Hardcover", "EventScheduled")),
        }
        written = {
            kind: {
                written_value(kind, value)
                for _ in range(40)
                for _, value in seed_values(SchemaClass(name="One", slots=(slots[kind],)), rng, 1)
            }
            for kind in (left, right)
        }
        assert not written[left] & written[right]

    def test_no_enumeration_member_reads_as_a_boolean(self):
        """Measured over the corpus at 530 members, and over the fixture here."""
        members = {m for cls in WRITTEN_CLASSES for s in cls.slots if s.kind is Kind.ENUM for m in s.choices}
        assert not members & {"yes", "no"}

    def test_an_implied_written_document_still_names_nothing(self):
        for seed in range(30):
            task = generate_task(
                WRITTEN_CLASSES,
                task_id="t",
                seed=seed,
                n_slots=3,
                labelling=Labelling.IMPLIED,
                notation=Notation.WRITTEN,
            )
            assert readable_kind(task.expected[0].class_path) not in task.document
            for name in task.expected[0].fields:
                assert readable_kind(name) not in task.document


class TestTheWrittenSeamCloses:
    """Corpus to task to score, for a document that writes its values out."""

    @pytest.mark.parametrize("difficulty", [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD])
    @pytest.mark.parametrize("labelling", [Labelling.NAMED, Labelling.IMPLIED])
    def test_a_perfect_answer_scores_one(self, difficulty, labelling):
        task = generate_task(
            WRITTEN_CLASSES,
            task_id="t",
            seed=11,
            difficulty=difficulty,
            n_entities=3,
            n_slots=3,
            labelling=labelling,
            notation=Notation.WRITTEN,
        )
        result = score_task(task, perfect_answer(task))
        assert result.primary == pytest.approx(1.0)
        assert result.dimensions[Dimension.CLASS].f1 == pytest.approx(1.0)
        assert result.dimensions[Dimension.PROPERTY].f1 == pytest.approx(1.0)

    @pytest.mark.parametrize("difficulty", [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD])
    def test_a_perfect_answer_scores_one_through_the_extractor(self, difficulty):
        task = generate_task(
            WRITTEN_CLASSES,
            task_id="t",
            seed=11,
            difficulty=difficulty,
            n_entities=3,
            n_slots=3,
            notation=Notation.WRITTEN,
        )
        assert score_task(task, extract_json(json.loads(_as_json_answer(task)))).primary == pytest.approx(1.0)

    def test_an_answer_copied_off_the_page_does_not_pass(self):
        """What the mode buys, as a score, and where the grader is lenient.

        Every value is what the document says, which is what an arm that reads
        without normalising produces. Three of the four pass: the enumeration
        member because it was never respelled, the integer because
        :func:`~oold_llm_bench.grading.compare.same_value` strips digit
        separators before comparing numbers, and the duration because the same
        function reads both notations as the interval they state. The boolean
        does not, and that is the slot the mode is still measuring here.
        """
        task = generate_task(CLASSES, task_id="t", seed=17, n_slots=4, notation=Notation.WRITTEN)
        slots = {slot.name: slot for slot in EVENT.slots}
        copied = TripleSet(
            triples=make_triples(
                "e1",
                {name: written_value(slots[name].kind, value) for name, value in task.expected[0].fields.items()},
            ),
            classes={"e1": task.expected[0].class_path},
            provenance={},
        )
        assert score_task(task, copied).primary == pytest.approx(0.75)


def _copied_off_the_page(task, notation):
    """What an arm that transcribes and never normalises would answer.

    The schema.org analogue of
    :class:`~oold_llm_bench.runner.controls.SpellingClient`, which is
    quantity-shaped: it looks for a number and the words beside it and submits
    them as a magnitude and a unit, which is not the shape any answer here
    takes. On this corpus it scores 0.00 under either notation and so says
    nothing about either, and the same goes for the wrong-document control,
    which reads ``fields["value"]`` and finds nothing to read. The control that
    can see the difference is this one, written against the corpus it measures.
    """
    by_name = {cls.name: cls for cls in WRITTEN_CLASSES}
    triples = frozenset()
    classes = {}
    for instance in task.expected:
        slots = {slot.name: slot for slot in by_name[instance.class_path].slots}
        triples |= make_triples(
            instance.key,
            {name: spell(value, slots[name].kind, notation) for name, value in instance.fields.items()},
        )
        classes[instance.key] = instance.class_path
    return TripleSet(triples=triples, classes=classes, provenance={})


class TestWhatCopyingThePageIsWorth:
    """How much of the corpus is answerable without normalising anything.

    The quantity corpus found 115 of 120 and that is why it stopped writing
    units as identifiers. This is the same measurement for schema.org, and the
    canonical number is of the same order: a transcriber that copies each value
    as the document states it is perfect on 88 of 120 labelled documents.

    The written residual is the enumeration decision and the grader's numeric
    leniency, both stated rather than engineered away.
    """

    def scores(self, labelling, notation, n_slots):
        return [
            score_task(
                task := generate_task(
                    WRITTEN_CLASSES,
                    task_id=f"t{seed}",
                    seed=seed,
                    difficulty=Difficulty.HARD,
                    n_slots=n_slots,
                    labelling=labelling,
                    notation=notation,
                ),
                _copied_off_the_page(task, notation),
            ).primary
            for seed in range(120)
        ]

    @pytest.mark.parametrize(
        ("labelling", "n_slots", "notation", "mean", "perfect"),
        [
            (Labelling.NAMED, 4, Notation.CANONICAL, 0.9333, 88),
            (Labelling.NAMED, 4, Notation.WRITTEN, 0.8313, 39),
            (Labelling.IMPLIED, 3, Notation.CANONICAL, 0.9056, 86),
            (Labelling.IMPLIED, 3, Notation.WRITTEN, 0.7694, 37),
        ],
    )
    def test_transcription_stops_being_enough(self, labelling, n_slots, notation, mean, perfect):
        scores = self.scores(labelling, n_slots=n_slots, notation=notation)
        assert sum(scores) / len(scores) == pytest.approx(mean, abs=5e-5)
        assert sum(score == 1.0 for score in scores) == perfect

    def test_the_kinds_a_transcriber_still_gets_right_are_the_ones_left_canonical(self):
        """Three exceptions, and each is worth naming.

        An enumeration member is copied correctly because nothing respells it,
        which is the out-of-scope decision showing up as a number. An integer
        and a number are copied correctly although they are respelled, because
        the grader strips digit separators before comparing. A duration and a
        date are copied correctly because the grader reads both notations as
        the interval or the calendar date they state, so "90 minutes" and
        ``PT1H30M`` are one answer, as are "3 November 1898" and
        ``1898-11-03``.

        The rest of the respelled kinds are normalisation the score depends
        on; these are surface variation and nothing more.
        """
        passes = set()
        for seed in range(120):
            task = generate_task(
                WRITTEN_CLASSES,
                task_id=f"t{seed}",
                seed=seed,
                difficulty=Difficulty.HARD,
                n_slots=4,
                notation=Notation.WRITTEN,
            )
            for slot, value in _answered(task.expected[0], task.variant):
                if same_value(value, written_value(slot.kind, value)):
                    passes.add(slot.kind)
        assert passes == {Kind.TEXT, Kind.EMAIL, Kind.ENUM, Kind.INTEGER, Kind.NUMBER, Kind.DURATION, Kind.DATE}


def _linked(seed, n_entities=2, classes=None, **overrides):
    return generate_task(
        classes if classes is not None else CLASSES,
        task_id=f"t{seed}",
        seed=seed,
        n_entities=n_entities,
        linked=True,
        **overrides,
    )


def _body(instance):
    """One expected instance as JSON, with its links left out."""
    return {
        "type": instance.class_path,
        **{name: value for name, value in instance.fields.items() if not isinstance(value, Reference)},
    }


def _answer(task, *, links=True, points_at=None):
    """What a model writes: a link is the entity it reaches, nested in its source.

    ``points_at`` sends every edge somewhere else. ``"another"`` puts it on a
    different record of the same draw, ``"nothing"`` on a record that is not
    on the page at all.
    """
    by_key = {instance.key: instance for instance in task.expected}
    reached = {v.key for i in task.expected for v in i.fields.values() if isinstance(v, Reference)}
    if not links:
        return json.loads(json.dumps([_body(i) for i in task.expected], default=str))

    written = []
    for instance in task.expected:
        if instance.key in reached:
            continue
        body = _body(instance)
        for name, value in instance.fields.items():
            if not isinstance(value, Reference):
                continue
            if points_at == "nothing":
                body[name] = {"type": "Thing", "name": "Nobody At All"}
                continue
            elsewhere = [key for key in sorted(reached) if key != value.key]
            body[name] = _body(by_key[elsewhere[0] if points_at == "another" and elsewhere else value.key])
        written.append(body)
    return json.loads(json.dumps(written, default=str))


def _emitted(task, *, without=None, invented=False, twice=None):
    """A perfect answer as triples, with one entity moved out of place."""
    triples = frozenset()
    classes = {}
    for instance in task.expected:
        if instance.key == without:
            continue
        triples |= make_triples(instance.key, instance.fields)
        classes[instance.key] = instance.class_path
        if instance.key == twice:
            triples |= make_triples(f"{instance.key}-again", instance.fields)
            classes[f"{instance.key}-again"] = instance.class_path
    if invented:
        triples |= make_triples("ghost", {"name": "Nobody At All"})
        classes["ghost"] = "Thing"
    return TripleSet(triples=triples, classes=classes, provenance={})


class TestWhatCanBeLinked:
    """Only the configurations a reader can resolve, and the cost of saying so."""

    def test_only_text_can_name_an_entry(self):
        """ "The entry filed as 8852" is a record number and not a record."""
        assert {slot.name for slot in designating_slots(PERSON)} == {"familyName", "givenName"}

    def test_a_code_cannot_name_an_entry(self):
        """It reads as the link's own value rather than as another record."""
        assert {slot.name for slot in designating_slots(BOOK)} == {"bookEdition"}

    def test_an_inherited_slot_cannot_name_an_entry(self):
        """Every class has ``name``, so naming entries by it names Things."""
        assert all(not slot.inherited for cls in CLASSES for slot in designating_slots(cls))

    def test_a_range_outside_the_pool_is_not_drawable(self):
        """No Organization is written down, so the link would reach nothing."""
        assert resolvable_links(PERSON, CLASSES) == ()

    def test_a_range_no_document_can_name_is_not_drawable(self):
        """An Event declares no text slot, so nothing on its record designates it."""
        assert resolvable_links(EVENT, CLASSES) == ()

    def test_the_pool_is_what_survives_both_rules(self):
        assert [cls.name for cls in linked_classes(CLASSES)] == ["Book"]
        assert [(link.name, target.name) for link, target in resolvable_links(BOOK, CLASSES)] == [("author", "Person")]


class TestLinkedDocuments:
    """Two entities on the page, and the relation between them in prose."""

    def test_the_document_states_both_entities_and_the_relation(self):
        task = _linked(17)
        assert "type book" in task.document
        assert "person entry" in task.document
        assert "Under author the sheet points at the entry for" in task.document

    def test_the_target_is_named_by_a_value_its_own_record_shows(self):
        """The whole of how a reader resolves the edge."""
        for seed in range(30):
            entities = draw_linked(CLASSES, random.Random(seed), 2, 4)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
            source, target = entities
            edge = source.edges[0]
            assert edge.target == target.key
            assert edge.designator in {spell(value) for _, value in target.values}
            assert edge.designator in _linked(seed).document

    def test_the_name_that_designates_the_target_belongs_to_no_one_else(self):
        """Unshared, which is all the rule asks. Two entries agreeing on a
        page number leaves the edge recoverable and is not interfered with."""
        for seed in range(60):
            entities = draw_linked(CLASSES, random.Random(seed), 4, 4)  # noqa: S311 - a reproducible PRNG is the requirement, not a secure one
            for edge in (edge for entity in entities for edge in entity.edges):
                holders = {e.key for e in entities for _, v in e.values if spell(v) == edge.designator}
                assert holders == {edge.target}

    def test_each_record_is_its_own_paragraph(self):
        """A link sentence says "its" of the subject the paragraph opened with."""
        task = _linked(5, n_entities=4)
        assert len(task.document.split("\n\n")) == 4
        assert "Records:" not in task.document

    def test_the_edge_count_follows_the_entity_count(self):
        counted = [
            sum(isinstance(v, Reference) for i in _linked(3, n).expected for v in i.fields.values())
            for n in range(2, 7)
        ]
        assert counted == [1, 1, 2, 2, 3]

    def test_an_odd_entity_is_drawn_unlinked(self):
        task = _linked(3, n_entities=3)
        assert len(task.expected) == 3
        assert sum(isinstance(v, Reference) for i in task.expected for v in i.fields.values()) == 1

    def test_a_renamed_linked_document_contains_no_schema_org_name(self):
        for seed in range(20):
            _, renamed = generate_pair(CLASSES, task_id="t", seed=seed, n_entities=2, linked=True)
            assert "author" not in renamed.document
            assert readable_kind("Person") not in renamed.document

    def test_the_link_property_is_graded_under_the_variant_that_wrote_it(self):
        native, renamed = generate_pair(CLASSES, task_id="t", seed=4, n_entities=2, linked=True)
        assert native.expected[0].fields["author"] == Reference(key="e2")
        assert renamed.expected[0].fields[property_identifier("author", Variant.RENAMED)] == Reference(key="e2")

    def test_the_catalogue_entry_says_what_a_link_points_at(self):
        task = _linked(1, catalogue=tuple(cls.name for cls in CLASSES), describe_catalogue=True)
        assert "author (link: Person)" in (task.catalogue_text or {})["Book"]
        assert "author" in (task.branches or {})["Book"]

    def test_an_unlinked_task_says_nothing_about_links(self):
        """Every measured result was taken against a catalogue without them."""
        task = generate_task(CLASSES, task_id="t", seed=1, catalogue=("Book",), describe_catalogue=True)
        assert "author" not in (task.catalogue_text or {})["Book"]
        assert "author" not in (task.branches or {})["Book"]

    def test_the_implied_mode_is_refused(self):
        """Nothing on an implied page separates a value an entry holds from a
        value that names another entry, so the edge is not recoverable."""
        with pytest.raises(ValueError, match="the implied mode withholds"):
            _linked(1, n_slots=3, labelling=Labelling.IMPLIED)

    def test_one_entity_cannot_carry_a_link(self):
        with pytest.raises(ValueError, match="a link needs two entities"):
            _linked(1, n_entities=1)

    def test_a_corpus_with_no_drawable_pair_is_refused(self):
        with pytest.raises(ValueError, match="links to a class a document can name"):
            _linked(1, classes=[PERSON, EVENT])

    def test_a_shared_name_is_refused_rather_than_written_down(self, monkeypatch):
        """Forced, because 65,536 appellations will not collide on their own.

        Four entities and not two, because only the slot a draw designates its
        target by takes the appellation form. One link has one such value on
        the page, so a clash needs two links, and forcing the form on a single
        pair no longer reaches the guard it is here to exercise.
        """
        monkeypatch.setattr(schemaorg, "_proper_noun", lambda rng: "Calder Wynn")
        with pytest.raises(ValueError, match="is carried by"):
            _linked(1, n_entities=4)


class TestTheLinkedSeamCloses:
    """Corpus to task to score, for entities that point at one another."""

    def test_a_perfect_answer_scores_one(self):
        for seed in range(30):
            task = _linked(seed, n_entities=4)
            result = score_task(task, perfect_answer(task))
            assert result.primary == pytest.approx(1.0)
            assert result.dimensions[Dimension.ENTITY].f1 == pytest.approx(1.0)

    def test_the_reference_triples_are_what_a_perfect_answer_gets_right(self):
        """Asserted on the edges and not only on the primary number."""
        task = _linked(11, n_entities=4)
        produced = extract_json(_answer(task))
        result = score_task(task, produced)
        assert len([t for t in produced.triples if isinstance(t.value, Reference)]) == 2
        assert result.primary == pytest.approx(1.0)
        assert result.dimensions[Dimension.PROPERTY].f1 == pytest.approx(1.0)

    def test_the_same_entities_without_the_links_score_lower(self):
        """The finding the reference work exists for, on generated tasks.

        The gap is the two edges against the eighteen triples a four-entity
        draw of this pool carries, so it is the same number on every seed.
        """
        for seed in range(60):
            task = _linked(seed, n_entities=4)
            linked = score_task(task, extract_json(_answer(task))).primary
            unlinked = score_task(task, extract_json(_answer(task, links=False))).primary
            assert linked == pytest.approx(1.0)
            assert unlinked == pytest.approx(16 / 17)
            assert linked > unlinked

    def test_a_link_at_the_wrong_record_scores_worse_than_no_link(self):
        """Which way round this falls is a finding and not a requirement."""
        for seed in range(60):
            task = _linked(seed, n_entities=4)
            missing = score_task(task, extract_json(_answer(task, links=False))).primary
            wrong = score_task(task, extract_json(_answer(task, points_at="another"))).primary
            invented = score_task(task, extract_json(_answer(task, points_at="nothing"))).primary
            assert wrong < missing
            assert invented < wrong

    def test_a_missing_entity_moves_recall_and_not_precision(self):
        entity = score_task(_linked(3, 4), _emitted(_linked(3, 4), without="e2")).dimensions[Dimension.ENTITY]
        assert entity.precision == pytest.approx(1.0)
        assert entity.recall == pytest.approx(0.75)

    def test_an_invented_entity_moves_precision_and_not_recall(self):
        entity = score_task(_linked(3, 4), _emitted(_linked(3, 4), invented=True)).dimensions[Dimension.ENTITY]
        assert entity.precision == pytest.approx(0.8)
        assert entity.recall == pytest.approx(1.0)

    def test_an_entity_emitted_twice_moves_the_duplicate_dimension(self):
        task = _linked(3, n_entities=4)
        clean = score_task(task, _emitted(task))
        restated = score_task(task, _emitted(task, twice="e1"))
        assert clean.dimensions[Dimension.DUPLICATE].f1 == pytest.approx(1.0)
        assert restated.dimensions[Dimension.DUPLICATE].f1 == pytest.approx(0.8889, abs=5e-5)
        assert restated.dimensions[Dimension.ENTITY].recall == pytest.approx(1.0)

    def test_a_written_linked_document_still_names_its_target(self):
        """Text is a kind the written notation leaves alone, so the two compose."""
        task = _linked(11, n_entities=4, notation=Notation.WRITTEN)
        assert score_task(task, perfect_answer(task)).primary == pytest.approx(1.0)
        assert score_task(task, extract_json(_answer(task))).primary == pytest.approx(1.0)

    def test_a_task_written_to_json_and_read_back_scores_the_same(self):
        """The reference reaches disk as ``{"key": ...}`` and comes back a link."""
        task = _linked(11, n_entities=4)
        reloaded = TaskRecord.model_validate_json(task.model_dump_json())
        produced = extract_json(_answer(task))
        assert score_task(reloaded, produced).primary == score_task(task, produced).primary

    def test_a_link_at_an_instance_the_task_does_not_hold_is_refused(self):
        """Ground truth that points nowhere has no correct answer."""
        with pytest.raises(ValueError, match="point at no expected instance"):
            TaskRecord(
                id="t",
                document="d",
                expected=[ExpectedInstance(key="e1", class_path="Book", fields={"author": Reference(key="e9")})],
                corpus=CorpusRef(source=Source.SYNTHETIC, document_id="d", content_hash="0" * 64),
                split=Split.DEV,
            )


class TestTheDrawStaysInsideTheCatalogueCap:
    """Every expected field has to be in the schema the arm is given.

    `CATALOGUE_SLOTS` caps the catalogue entry, the union branches and the
    answer schema. The named mode drew from `own_slots` uncapped, so 36 of 480
    expected fields fell outside the schema the arm was sent, 26 of 120 tasks
    were unanswerable under a union before a model saw them, and every named
    A4-against-A2 figure was biased against A4 by 0.060. The implied mode never
    had it: `legible_slots` caps first.

    The two grid digests did not catch this because they are computed over the
    fixtures below, whose classes all declare fewer slots than the cap. They
    pin the renderer, not the corpus.
    """

    WIDE = SchemaClass(
        name="Wide",
        parents=("Thing",),
        label="Wide",
        description="A class declaring more slots than the cap allows.",
        slots=tuple(Slot(name=f"prop{n}", kind=Kind.TEXT) for n in range(CATALOGUE_SLOTS + 8)),
    )

    def test_a_drawn_slot_is_one_the_catalogue_entry_shows(self):
        task = generate_task([self.WIDE], task_id="t1", seed=5, n_slots=4, catalogue=("Wide",))
        shown = {slot.name for slot in self.WIDE.own_slots[:CATALOGUE_SLOTS]}
        for instance in task.expected:
            assert set(instance.fields) <= shown

    def test_every_expected_field_reaches_the_answer_schema(self):
        """The property the fault actually broke."""
        task = generate_task([self.WIDE], task_id="t1", seed=6, n_slots=4, catalogue=("Wide",))
        rendered = json.dumps(answer_schema([self.WIDE], Variant.NATIVE))
        for instance in task.expected:
            for field in instance.fields:
                assert f'"{field}"' in rendered

    def test_a_class_under_the_cap_is_unaffected(self):
        """Which is why the fixtures never saw it."""
        assert len(BOOK.own_slots) < CATALOGUE_SLOTS
        task = generate_task([BOOK], task_id="t1", seed=7, n_slots=3, catalogue=("Book",))
        assert task.expected


class TestWhatAnEntityIsCalled:
    """The step that identifies an entity answers the words it read it from.

    Scored against what the corpus wrote, so the corpus has to record it.
    `designating_slots` already decides which values read as an appellation;
    these pin that every entity gets them and not only link targets.
    """

    def _drawn(self, named: bool, n: int = 20):
        rng = random.Random(7)  # noqa: S311 - a reproducible draw is the requirement
        return [entity for _ in range(n) for entity in draw(CLASSES, rng, 2, 4, named=named)]

    def test_a_mention_is_a_value_the_document_carries(self):
        task = generate_task(CLASSES, task_id="t", seed=5, n_entities=2)
        for instance in task.expected:
            for mention in instance.mentions:
                assert mention in task.document

    def test_naming_the_draw_names_every_entity_that_can_be_named(self):
        unnamed = [entity for entity in self._drawn(named=True) if not mentions_for(entity)]
        assert all(not designating_slots(entity.cls) for entity in unnamed), (
            "an entity went unnamed although its class offers a slot that reads as a name"
        )

    def test_a_class_offering_no_naming_slot_stays_unnamed(self):
        """A property of the vocabulary, not of the draw. Some classes have no
        slot whose value stands in a sentence as the name of an entry, and the
        mention dimension is absent for them rather than zero."""
        assert any(not designating_slots(entity.cls) for entity in self._drawn(named=True))

    def test_the_default_draw_is_unchanged(self):
        """Opt-in, so no corpus already measured moves underneath a run."""
        rng, other = random.Random(3), random.Random(3)  # noqa: S311 - same
        assert draw(CLASSES, rng, 2, 4) == draw(CLASSES, other, 2, 4, named=False)


class TestASlotThatTakesSeveralValues:
    """A document naming two actors has a true answer the schema must admit.

    Declared scalar-only, the slot forbids it: an arm has to join the names
    into one string, and is then scored as having invented one value and
    missed two. 38.5% of the harvested tasks hold at least one such slot.
    """

    def _slot(self):
        return next(slot for cls in CLASSES for slot in cls.slots if slot.kind is not Kind.ENUM)

    def test_a_slot_holds_a_list(self):
        assert schemaorg.slot_schema(self._slot(), Variant.NATIVE) == {
            "type": "array",
            "items": {"type": "string"},
        }

    def test_no_union_keyword_is_used(self):
        """`anyOf` of scalar and array was measured and reverted: claude-sonnet-5
        fell from 0.304 to 0.000 under it, double-encoding the whole answer. A
        union is only free where a grammar enforces it, and this corpus also
        runs against arms whose schema is advisory."""
        built = schemaorg.slot_schema(self._slot(), Variant.NATIVE)
        assert "anyOf" not in built
        assert not isinstance(built["type"], list)

    def test_an_enumeration_stays_closed_inside_the_list(self):
        slot = next(s for cls in CLASSES for s in cls.slots if s.kind is Kind.ENUM and s.choices)
        built = schemaorg.slot_schema(slot, Variant.NATIVE)
        assert built["items"]["enum"] == list(slot.choices)

    def test_a_list_answer_scores_as_two_values_and_not_one(self):
        """The half of the fix that lives in the grader, pinned beside it."""
        produced = make_triples("e1", {"actor": ["Kevin Spacey", "Robin Wright"]})
        assert sorted(str(t.value) for t in produced) == ["Kevin Spacey", "Robin Wright"]

    def test_one_value_in_a_list_scores_as_a_bare_value(self):
        """What makes the uniform array free: `["X"]` and `"X"` score alike."""
        assert [t.value for t in make_triples("e1", {"name": ["X"]})] == [
            t.value for t in make_triples("e1", {"name": "X"})
        ]


class TestALexicalKindCarriesItsForm:
    """`format` is an annotation nobody has to check, so a grammar ignores it.

    A date slot declared only `{"type": "string", "format": "date"}` is an
    unconstrained string at decode time: the corpus expects `1898-11-03` and
    the lead says "3 November 1898", and nothing in the schema prefers either.
    """

    def test_a_date_slot_requires_the_written_form(self):
        import re

        from oold_llm_bench.corpus.schemaorg import _LEXICAL_PATTERN, Kind

        pattern = re.compile(_LEXICAL_PATTERN[Kind.DATE])
        assert pattern.match("1898-11-03")
        assert not pattern.match("3 November 1898")
        assert not pattern.match("1903")

    def test_a_duration_slot_requires_iso_8601(self):
        import re

        from oold_llm_bench.corpus.schemaorg import _LEXICAL_PATTERN, Kind

        pattern = re.compile(_LEXICAL_PATTERN[Kind.DURATION])
        assert pattern.match("PT1H30M")
        assert not pattern.match("90 minutes")

    def test_the_duration_pattern_carries_no_lookaround(self):
        """vLLM's grammar backend cannot compile one, and refused every
        schema.org cell with a duration property outright. The cost is that a
        bare `P` now validates, which the pattern was never the last defence
        against: it is here for the notation."""
        from oold_llm_bench.corpus.schemaorg import _LEXICAL_PATTERN

        for written in _LEXICAL_PATTERN.values():
            assert "(?=" not in written and "(?!" not in written and "(?<" not in written

    def test_a_kind_whose_json_type_already_says_it_carries_none(self):
        from oold_llm_bench.corpus.schemaorg import _LEXICAL_PATTERN, Kind

        for kind in (Kind.TEXT, Kind.NUMBER, Kind.INTEGER, Kind.BOOLEAN, Kind.ENUM):
            assert kind not in _LEXICAL_PATTERN

    def test_the_generated_value_satisfies_the_pattern_it_is_graded_against(self):
        """Or the corpus would ask for an answer its own draw cannot give."""
        import re

        from oold_llm_bench.corpus.schemaorg import _LEXICAL_PATTERN, _VALUE_BY_KIND

        for kind, pattern in _LEXICAL_PATTERN.items():
            drawn = [_VALUE_BY_KIND[kind](random.Random(seed)) for seed in range(40)]  # noqa: S311
            assert all(re.match(pattern, str(value)) for value in drawn), (kind, drawn[:3])


class TestAnEmbeddedObjectIsSomethingAnAnswerCanFill:
    """A link reaches an entity stated elsewhere; an embedding is the entity.

    Nothing emitted the object until now, so ``Person.address`` had no slot a
    ``PostalAddress`` fitted into. Observed on a document naming two people and
    two street addresses: the plan holds two addresses and both arrive with
    nothing pointing at them, because the answer shape had no key to write
    them under.
    """

    def _address(self, corpus):
        return next(item for item in corpus["Residence"].own_nested if item.name == "address")

    def test_an_embedded_object_carries_the_slots_of_the_class_it_holds(self, corpus):
        built = nested_schema(self._address(corpus), list(corpus.values()), Variant.NATIVE)
        assert set(built["items"]["properties"]) >= {"streetAddress", "postalCode"}

    def test_an_embedded_object_carries_no_id(self, corpus):
        """Nothing points at one by key, so it never needed one, and the slot
        was the only place on the object that took an entity key. Told in
        words it was not a reference, the step used it as one anyway: four
        supplies came back carrying the right amounts and no `item`, each
        named after the ingredient it was for. The reader derives the key from
        where the object sits."""
        built = nested_schema(self._address(corpus), list(corpus.values()), Variant.NATIVE)
        assert "id" not in built["items"]["properties"]

    def test_an_embedded_object_says_which_class_it_is(self, corpus):
        built = nested_schema(self._address(corpus), list(corpus.values()), Variant.NATIVE)
        assert built["items"]["required"] == ["type"]

    def test_a_property_taking_two_objects_takes_a_list_of_them(self, corpus):
        """The argument :func:`slot_schema` makes: a page annotating two
        addresses states two, and a slot that forbids the true answer is not a
        stricter slot."""
        built = nested_schema(self._address(corpus), list(corpus.values()), Variant.NATIVE)
        assert built["type"] == "array"

    def test_several_ranges_become_one_object_holding_all_their_slots(self, corpus):
        """Not an ``anyOf`` of one object per range. A union is only free where
        a grammar enforces it and this corpus is also run against arms whose
        schema is advisory, which is what :func:`slot_schema` measured."""
        amenity = next(item for item in corpus["Residence"].own_nested if item.name == "amenityFeature")
        built = nested_schema(amenity, list(corpus.values()), Variant.NATIVE)
        assert amenity.ranges == ("PostalAddress", "QuantitativeValue")
        assert "anyOf" not in built["items"]
        assert set(built["items"]["properties"]) >= {"streetAddress", "value", "unitText"}

    def test_the_target_contributes_an_inherited_slot_too(self, corpus):
        """An embedded object is not a class in a catalogue, where repeating
        `name` would be noise. It is the only place its own literals can go,
        and without the inherited ones a quantity had nowhere to put the name
        of the thing it measured."""
        built = nested_schema(self._address(corpus), list(corpus.values()), Variant.NATIVE)
        assert "name" in {slot.name for slot in corpus["PostalAddress"].slots}
        assert "name" in built["items"]["properties"]

    def test_the_target_carries_every_slot_unless_a_cap_is_asked_for(self):
        """A dump truncates nothing on its own, so an embedded object is the
        whole class and not the part of it that fitted."""
        wide = SchemaClass(
            name="Wide",
            slots=tuple(Slot(name=f"p{n}", kind=Kind.TEXT) for n in range(CATALOGUE_SLOTS + 8)),
        )
        nested = Nested(name="holds", ranges=("Wide",))
        # The slots plus the class slot, which is the only bookkeeping left.
        assert len(nested_schema(nested, [wide], Variant.NATIVE)["items"]["properties"]) == CATALOGUE_SLOTS + 9
        asked = nested_schema(nested, [wide], Variant.NATIVE, CATALOGUE_SLOTS)
        assert len(asked["items"]["properties"]) == CATALOGUE_SLOTS + 1

    def test_a_range_the_collection_does_not_describe_contributes_nothing(self):
        built = nested_schema(Nested(name="holds", ranges=("NobodyDeclaredThis",)), [], Variant.NATIVE)
        assert set(built["items"]["properties"]) == {"type"}

    def test_the_renamed_variant_renames_the_slots_inside_the_object(self, corpus):
        built = nested_schema(self._address(corpus), list(corpus.values()), Variant.RENAMED)
        assert property_identifier("streetAddress", Variant.RENAMED) in built["items"]["properties"]
        assert "streetAddress" not in built["items"]["properties"]


class TestAnEmbeddedObjectCanNameWhatItPointsAt:
    """An entity written in place still points at entities stated elsewhere.

    A supply states how much of something a step needs and names the product
    it needs that much of. With the slots alone that second half exists
    nowhere in the schema, so the product comes out with nothing pointing at
    it.
    """

    SUPPLY = SchemaClass(
        name="HowToSupply",
        slots=(),
        parents=("ListItem",),
        links=(Link(name="item", ranges=("Product",)),),
    )
    PRODUCT = SchemaClass(name="Product", slots=(Slot(name="sku", kind=Kind.TEXT),))
    HOLDER = Nested(name="supply", ranges=("HowToSupply",))

    def _built(self, offered):
        return nested_schema(self.HOLDER, [self.SUPPLY, self.PRODUCT], Variant.NATIVE, None, 1, offered)

    def test_the_object_carries_a_slot_for_what_it_points_at(self):
        built = self._built(["Product"])
        assert "item" in built["items"]["properties"]
        # One target and not an array of one: a link written inside an object
        # says what it points at by its type.
        assert built["items"]["properties"]["item"]["x-oold-range"] == ["Product"]

    def test_a_link_no_offered_class_can_satisfy_is_left_out(self):
        """Offering it would give the object a relation nothing on the page
        can fill, which is the rule :func:`offerable_links` already applies."""
        assert "item" not in self._built(["Recipe"])["items"]["properties"]

    def test_a_caller_naming_no_offered_class_gets_no_link(self):
        """The ids a link points at are the plan's, and nothing here knows
        whether the plan can hold one."""
        assert "item" not in self._built(None)["items"]["properties"]

    def test_a_link_the_target_inherits_counts(self):
        """The slot rule above is about noise, and this is the other case:
        ``HowToSupply`` declares no link at all and takes ``item`` from
        ``ListItem``, so declared-only would leave the object no way to name
        anything."""
        inheriting = SchemaClass(
            name="HowToSupply",
            slots=(),
            parents=("ListItem",),
            links=(Link(name="item", ranges=("Product",), inherited=True),),
        )
        assert inheriting.own_links == ()
        built = nested_schema(self.HOLDER, [inheriting, self.PRODUCT], Variant.NATIVE, None, 1, ["Product"])
        assert "item" in built["items"]["properties"]

    def test_the_range_of_that_link_is_declared_for_the_agent_to_pin(self):
        """A slot the pipeline cannot pin is a free string, and the entity it
        names is outside the plan. The class declaring it is never offered as
        an answer, so the offered set alone does not reach it."""
        from oold_llm_bench.corpus.schemaorg import ranges_of

        holder = SchemaClass(name="HowTo", slots=(), nested=(self.HOLDER,))
        assert ranges_of([holder], [holder, self.SUPPLY, self.PRODUCT])["item"] == ["Product"]


class TestHowDeepAnEmbeddingGoes:
    """The embedding graph has cycles, so the bound has to be structural.

    ``PriceSpecification.eligibleTransactionVolume`` and
    ``ShippingRateSettings.shippingRate`` point at their own class, and the
    longest simple chain in the collection is 7 hops. A walk that stopped at a
    class it had already seen would stop for a reason that depends on where it
    started, so the counter is what ends it.
    """

    LOOP = SchemaClass(
        name="PriceSpecification",
        slots=(Slot(name="price", kind=Kind.NUMBER),),
        nested=(Nested(name="eligibleTransactionVolume", ranges=("PriceSpecification",)),),
    )

    def _levels(self, built) -> int:
        inner = built["items"]["properties"].get("eligibleTransactionVolume")
        return 1 if inner is None else 1 + self._levels(inner)

    def test_one_level_is_the_default(self):
        built = nested_schema(self.LOOP.nested[0], [self.LOOP], Variant.NATIVE)
        assert "price" in built["items"]["properties"]
        assert "eligibleTransactionVolume" not in built["items"]["properties"]

    def test_a_class_embedding_itself_terminates_at_the_depth_asked_for(self):
        for depth in range(1, 6):
            built = nested_schema(self.LOOP.nested[0], [self.LOOP], Variant.NATIVE, depth=depth)
            assert self._levels(built) == depth

    def test_the_second_level_holds_the_slots_of_the_class_below(self, corpus):
        house = corpus["SingleFamilyResidence"]
        rooms = next(item for item in house.own_nested if item.name == "numberOfRooms")
        built = nested_schema(rooms, list(corpus.values()), Variant.NATIVE, depth=2)
        assert "value" in built["items"]["properties"]


class TestTheAnswerShapeIsUnchangedWithTheAxisOff:
    """The claim that keeps every earlier result comparable.

    A silent change to the answer shape would make the numbers taken before it
    and the numbers taken after it two populations under one name, with nothing
    in the record saying which was which. So the default is pinned by its bytes
    rather than described.
    """

    def _digest(self, built) -> str:
        return hashlib.sha256(json.dumps(built).encode("utf-8")).hexdigest()

    @pytest.mark.parametrize(
        ("variant", "digest"),
        [
            (Variant.NATIVE, "2013bef0272abbb43595c9045e918bf95c638a028a52e455227cd3ba6adb6438"),
            (Variant.RENAMED, "8f8980b84fea5b6b05e0d39ad505555f731b045b121d376555ff40488562f03a"),
        ],
    )
    def test_the_answer_schema_hashes_as_it_did(self, tmp_path, variant, digest):
        """Repinned when the profile declared a quantity's value and unit
        functional: they are now the value itself rather than an array of
        one, which is a deliberate change to the shape and is what this
        guard is for catching when nobody asked for it."""
        write_corpus(tmp_path)
        assert self._digest(answer_schema(load_classes(tmp_path), variant)) == digest

    @pytest.mark.parametrize(
        ("variant", "digest"),
        [
            (Variant.NATIVE, "e646ea3fda3886af259287f2e26a1e9c18679e23fca2f8c4b524308c597ade03"),
            (Variant.RENAMED, "e2879badb19d42a4b61cd7a844ee456d061e0785f12b54df21fd8b70412f0a46"),
        ],
    )
    def test_the_branches_hash_as_they_did(self, tmp_path, variant, digest):
        """Repinned when the profile began describing `Product`: the patch
        applies on a name match to any collection, this fixture included, so
        a deliberate change to what a class means moves the shape. The guard
        is for a change nobody asked for, and it caught this one as it should."""
        write_corpus(tmp_path)
        assert self._digest(branches_for(load_classes(tmp_path), variant)) == digest

    def test_asking_for_no_depth_asks_for_nothing(self, corpus):
        """Zero is off and not a degenerate object, so the parameter means one
        thing whether a caller passes it or leaves it alone."""
        classes = list(corpus.values())
        assert answer_schema(classes, Variant.NATIVE, embed_nested=0) == answer_schema(classes, Variant.NATIVE)
        assert branches_for(classes, Variant.NATIVE, embed_nested=0) == branches_for(classes, Variant.NATIVE)


class TestTheStricterReadingIsOffByDefault:
    """The same claim for the rule that decides how a property is read.

    Every result taken so far was measured against the loose reading, so the
    default has to be the loose one down to the bytes. The digests above say
    what those bytes are; these say that asking for the default and asking for
    the rule to be off are the same question.
    """

    def _bytes(self, built) -> bytes:
        return json.dumps(built, sort_keys=True).encode("utf-8")

    @pytest.mark.parametrize("variant", [Variant.NATIVE, Variant.RENAMED])
    def test_the_answer_schema_is_byte_identical_with_the_rule_off(self, tmp_path, variant):
        write_corpus(tmp_path)
        loose = answer_schema(load_classes(tmp_path), variant)
        declared = answer_schema(load_classes(tmp_path, strict_readings=False), variant)
        assert self._bytes(loose) == self._bytes(declared)

    @pytest.mark.parametrize("variant", [Variant.NATIVE, Variant.RENAMED])
    def test_the_branches_are_byte_identical_with_the_rule_off(self, tmp_path, variant):
        write_corpus(tmp_path)
        loose = branches_for(load_classes(tmp_path), variant)
        declared = branches_for(load_classes(tmp_path, strict_readings=False), variant)
        assert self._bytes(loose) == self._bytes(declared)

    @pytest.mark.skipif(
        not (os.environ.get("OOLD_BENCH_SCHEMAS") and Path(os.environ["OOLD_BENCH_SCHEMAS"]).is_dir()),
        reason="set OOLD_BENCH_SCHEMAS to the generated schema.org module",
    )
    def test_the_rule_moves_something_when_it_is_on(self):
        """Or the pair above would hold for a rule that does nothing at all.

        Read against the collection rather than the fixture, because what the
        gates catch is a container target and a target that is the holder's
        own ancestor, and the property that demonstrates it is a real one:
        `recipeInstructions` offers a container.

        `QuantitativeValue.value` used to demonstrate the second half and no
        longer can: the profile states its range, so both readings make it a
        number. That is the point of stating it, and a test that wanted the
        gate to be the only route would be pinning the defect.
        """
        from oold_llm_bench.playground.corpora import schemas_directory

        loose = {cls.name: cls for cls in load_classes(schemas_directory())}
        strict = {cls.name: cls for cls in load_classes(schemas_directory(), strict_readings=True)}
        assert "recipeInstructions" in {link.name for link in loose["Recipe"].own_links}
        assert "recipeInstructions" in {item.name for item in strict["Recipe"].own_nested}


class TestTheStricterReadingOfAnAmbiguousProperty:
    """Which of the readings a range offers the property is read as.

    The gates run on a range that offers a choice and nowhere else, so what a
    property with one reading comes out as is the same under both rules.
    """

    def _reading(self, corpus, cls, prop):
        found = corpus[cls]
        for slot in found.own_slots:
            if slot.name == prop:
                return "literal", slot.kind.value
        for link in found.own_links:
            if link.name == prop:
                return "link", link.ranges
        for item in found.own_nested:
            if item.name == prop:
                return "embed", item.ranges
        return "absent", ()

    @pytest.fixture
    def strict(self, tmp_path):
        write_corpus(tmp_path)
        return {cls.name: cls for cls in load_classes(tmp_path, strict_readings=True)}

    def test_a_literal_beside_a_reference_keeps_the_literal(self, corpus, strict):
        """`logo` is a URL or a reference to an Organization, and a page
        carries the URL. Neither gate touches the pair, so the stricter rule
        reads it as the looser one does: reordering the two would move 57
        declarations on no evidence."""
        assert self._reading(corpus, "Residence", "logo") == ("literal", "text")
        assert self._reading(strict, "Residence", "logo") == ("literal", "text")

    def test_all_three_readings_at_once_come_out_as_the_embedding(self, corpus, strict):
        """The gates remove a container and an ancestor. What is left is read
        as the loose rule reads it, and an embedding carries the value in
        place rather than asking for an entity nobody planned."""
        assert self._reading(corpus, "Residence", "hasMeasurement") == ("embed", ("QuantitativeValue",))
        assert self._reading(strict, "Residence", "hasMeasurement") == ("embed", ("QuantitativeValue",))

    def test_a_property_offering_one_reading_keeps_it(self, corpus, strict):
        """`floorSize` embeds and nothing else, `author` points and nothing
        else, and neither is a choice for a gate to make."""
        for cls, prop in (("Residence", "floorSize"), ("Book", "author"), ("Book", "isbn")):
            assert self._reading(corpus, cls, prop) == self._reading(strict, cls, prop)


class TestTheAnswerShapeWithTheAxisOn:
    def test_the_answer_schema_gains_the_object_valued_properties(self, corpus):
        classes = list(corpus.values())
        built = answer_schema(classes, Variant.NATIVE, embed_nested=1)
        properties = built["properties"]["entities"]["items"]["properties"]
        assert properties["address"]["items"]["properties"]["streetAddress"]

    def test_a_branch_gains_the_embeddings_its_class_declares(self, corpus):
        narrowed = branches_for(list(corpus.values()), Variant.NATIVE, embed_nested=1)
        assert "address" in narrowed["Residence"]
        assert "address" not in narrowed["Book"]

    def test_an_inherited_embedding_stays_out_of_the_branch(self, corpus):
        """The preference :attr:`SchemaClass.own_nested` states: inheritance
        turns 159 declarations into 309, and a class described by the addresses
        an ancestor admits is described by its ancestor."""
        narrowed = branches_for(list(corpus.values()), Variant.NATIVE, embed_nested=1)
        assert "numberOfRooms" in narrowed["SingleFamilyResidence"]
        assert "address" not in narrowed["SingleFamilyResidence"]

    def test_a_range_is_resolved_against_the_collection_and_not_the_offered_set(self, corpus):
        """``PostalAddress`` is a range no catalogue offers as an answer, so
        resolving against the offered classes alone would attach an object with
        an id, a type and no slots."""
        offered = [corpus["Residence"]]
        alone = embedded_for(offered, Variant.NATIVE)
        wider = embedded_for(offered, Variant.NATIVE, targets=list(corpus.values()))
        assert set(alone["Residence"]["address"]["items"]["properties"]) == {"type"}
        assert "streetAddress" in wider["Residence"]["address"]["items"]["properties"]

    def test_a_class_declaring_no_embedding_is_left_out_of_the_delta(self, corpus):
        assert "Book" not in embedded_for(list(corpus.values()), Variant.NATIVE)


class TestAGeneratedTaskCarriesTheEmbeddingItDoesNotOffer:
    """Worked out when the task is written, because a range resolves against
    the whole collection and the runner holds one task and not the corpus it
    came from."""

    def _task(self, corpus):
        return generate_task(
            list(corpus.values()),
            task_id="t",
            seed=4,
            n_slots=3,
            draw_from=[corpus["Residence"]],
            catalogue=("Residence",),
        )

    def test_a_named_task_records_what_each_offered_class_embeds(self, corpus):
        task = self._task(corpus)
        embedded = (task.embedded_branches or {})["Residence"]["address"]
        assert "streetAddress" in embedded["items"]["properties"]

    def test_the_answer_schema_of_that_task_still_holds_none_of_it(self, corpus):
        """Carried and not folded in, or every result taken before would be a
        result under a different answer shape."""
        task = self._task(corpus)
        assert "address" not in (task.answer_schema or {})["properties"]["entities"]["items"]["properties"]
        assert "address" not in (task.branches or {})["Residence"]

    def test_a_class_with_nothing_to_embed_records_an_empty_mapping(self):
        """Which is not the same as recording nothing: the corpus looked, and a
        condition asking for an embedding is honoured rather than refused."""
        task = generate_task(CLASSES, task_id="t", seed=4, n_slots=3, catalogue=("Book",))
        assert task.embedded_branches == {}


class TestWhichClassesTheCollectionOnlyEverEmbeds:
    """Embedded somewhere, pointed at nowhere, which is the schema's own words."""

    def test_a_class_nothing_points_at_and_something_embeds_is_a_value_object(self, corpus):
        """A PostalAddress stands in the address of whoever lives there, and no
        property in the collection declares a reference to one."""
        assert "PostalAddress" in value_object_classes(list(corpus.values()))
        assert "QuantitativeValue" in value_object_classes(list(corpus.values()))

    def test_a_class_a_link_points_at_is_not_one_even_where_something_embeds_it(self, corpus):
        """``Ticket.totalPrice`` embeds an Organization and ``Book.author``
        points at one, so a page can state an Organization in its own right."""
        assert "Organization" in {t for cls in corpus.values() for item in cls.nested for t in item.ranges}
        assert "Organization" not in value_object_classes(list(corpus.values()))

    def test_a_class_neither_embedded_nor_pointed_at_stays(self, corpus):
        """The bucket the rule is written for. Nothing embeds a Book and
        nothing points at one, and it is still a class a document is about."""
        derived = value_object_classes(list(corpus.values()))
        assert "Book" not in derived
        assert "Ticket" not in derived

    def test_the_pool_chooses_the_candidates_and_the_collection_the_ranges(self, corpus):
        """A value object is embedded by whoever embeds it, and the holder is
        often a class too thin for any catalogue to offer."""
        classes = list(corpus.values())
        pool = [corpus["PostalAddress"], corpus["Book"]]
        assert value_object_classes(classes, pool) == ("PostalAddress",)
        assert value_object_classes([corpus["PostalAddress"]], pool) == ()

    def test_a_generated_task_records_which_of_its_offered_classes_they_are(self, corpus):
        task = generate_task(
            list(corpus.values()),
            task_id="t",
            seed=4,
            n_slots=3,
            draw_from=[corpus["Residence"]],
            catalogue=("Residence", "PostalAddress", "Book"),
        )
        assert task.value_objects == ["PostalAddress"]

    def test_a_renamed_task_names_them_as_it_names_everything_else(self, corpus):
        """Or the condition would look for native identifiers in an opaque
        catalogue and exclude nothing."""
        classes = list(corpus.values())
        native, renamed = generate_pair(
            classes,
            task_id="t",
            seed=4,
            n_slots=3,
            draw_from=[corpus["Residence"]],
            catalogue=("Residence", "PostalAddress"),
        )
        assert native.value_objects == ["PostalAddress"]
        assert renamed.value_objects == [class_identifier("PostalAddress", Variant.RENAMED)]
        assert set(renamed.value_objects or ()) <= set(renamed.catalogue or ())


class TestTheLinksAClassIsOffered:
    """A class that can type a thing and not attach it states no edge.

    One recipe page came back with every entity correctly typed as a
    HowToStep or a HowToSupply and not a single link. `Recipe` declares
    `recipeIngredient` and inherits `step`, `supply` and `tool` from
    `HowTo`.
    """

    def _collection(self):
        from oold_llm_bench.playground.corpora import schemas_directory

        return load_classes(schemas_directory())

    def test_a_branch_carries_what_the_class_inherits(self):
        """Answered the catalogue's way, a `HowToSection` lost every
        `CreativeWork` relation and the step list became inexpressible."""
        from oold_llm_bench.corpus.schemaorg import offerable_links

        classes = self._collection()
        by = {c.name: c for c in classes}
        names = [c.name for c in classes]
        kept, _ = offerable_links(by["Recipe"], names)
        assert "step" in {link.name for link in kept}
        # Everything the ancestor declares except what the profile says this
        # class does not carry: a work can be made of something and a planned
        # process cannot, so `material` stops at `CreativeWork`.
        # Through `resolve` and not `load`: a claim about a kind of class is
        # stated as a rule, and reading the class files alone would miss it.
        from oold_llm_bench.corpus.preferences import resolve, suppressed
        from oold_llm_bench.playground.corpora import schemas_directory

        loaded = [json.loads(path.read_text(encoding="utf-8")) for path in schemas_directory().glob("*.schema.json")]
        raw = {schema["title"]: schema for schema in loaded if schema.get("title")}
        lineage = {
            name: tuple(ref.get("$ref", "")[: -len(".schema.json")] for ref in (schema.get("allOf") or []))
            for name, schema in raw.items()
        }
        gone = {name for names in suppressed(resolve(raw, lineage)).values() for name in names}
        inherited = {link.name for link in by["CreativeWork"].own_links} - gone
        assert inherited <= {link.name for link in kept}

    def test_an_entry_states_what_the_class_declares(self):
        """JSON Schema composes, so the entry above states the rest."""
        from oold_llm_bench.corpus.schemaorg import offerable_links

        classes = self._collection()
        by = {c.name: c for c in classes}
        names = [c.name for c in classes]
        kept, _ = offerable_links(by["Recipe"], names, declared_only=True)
        assert "step" not in {link.name for link in kept}
        assert "recipeInstructions" in {link.name for link in kept}
        assert "step" in {link.name for link in offerable_links(by["HowTo"], names, declared_only=True)[0]}

    def test_a_redefined_property_counts_as_declared(self):
        """A name the class states itself wins over the inherited one, so the
        entry has to carry it however far up it was first declared."""
        from oold_llm_bench.corpus.schemaorg import offerable_links

        classes = self._collection()
        redefined = [
            (cls, link)
            for cls in classes
            for link in cls.own_links
            if any(link.name in {other.name for other in base.links} for base in classes if base.name in cls.parents)
        ]
        assert redefined, "no class redefines an inherited link, so the rule is untested"
        cls, link = redefined[0]
        kept, _ = offerable_links(cls, [c.name for c in classes], declared_only=True)
        assert link.name in {one.name for one in kept}

    def test_a_link_no_offered_class_can_satisfy_is_dropped(self):
        from oold_llm_bench.corpus.schemaorg import offerable_links

        classes = self._collection()
        by = {c.name: c for c in classes}
        kept, dropped = offerable_links(by["Recipe"], ["Recipe", "ItemList"])
        assert "step" in {link.name for link in dropped}
        assert "step" not in {link.name for link in kept}

    def test_the_drop_is_reported_rather_than_silent(self):
        from oold_llm_bench.corpus.schemaorg import warn_unreachable_links

        classes = self._collection()
        by = {c.name: c for c in classes}
        notes = warn_unreachable_links([by["HowTo"]], ["HowTo", "ItemList"])
        assert notes and "step" in notes[0]
        assert "HowTo" in notes[0]

    def test_a_catalogue_that_satisfies_everything_warns_about_nothing(self):
        from oold_llm_bench.corpus.schemaorg import warn_unreachable_links

        classes = self._collection()
        by = {c.name: c for c in classes}
        assert warn_unreachable_links([by["Recipe"]], [c.name for c in classes]) == []


class TestTheCatalogueIsClosedUpwards:
    """A catalogue is read by following what an entry extends.

    Built by link closure alone, most classes had an ancestor nowhere in the
    catalogue, so `ContactPoint` named a `StructuredValue` that was not there
    to read.
    """

    def _collection(self):
        from oold_llm_bench.playground.corpora import schemas_directory

        return load_classes(schemas_directory())

    def test_every_base_of_a_kept_class_is_kept(self):
        from oold_llm_bench.corpus.schemaorg import catalogue_closure

        classes = self._collection()
        by = {c.name: c for c in classes}
        kept = set(catalogue_closure(classes, ["Recipe", "HowToSupply", "ContactPoint"]))
        for name in kept:
            assert {base for base in by[name].parents if base in by} <= kept, name

    def test_it_follows_every_base_and_not_the_first(self):
        """A class may declare more than one, and `LocalBusiness` is an
        `Organization` and a `Place`."""
        from oold_llm_bench.corpus.schemaorg import catalogue_closure

        classes = self._collection()
        kept = set(catalogue_closure(classes, ["LocalBusiness"]))
        assert {"Organization", "Place"} <= kept

    def test_the_leaves_asked_for_are_in_it(self):
        from oold_llm_bench.corpus.schemaorg import catalogue_closure

        classes = self._collection()
        assert {"Recipe", "Person"} <= set(catalogue_closure(classes, ["Recipe", "Person"]))

    def test_a_link_depth_pulls_in_what_the_leaves_point_at(self):
        from oold_llm_bench.corpus.schemaorg import catalogue_closure

        classes = self._collection()
        near = set(catalogue_closure(classes, ["Recipe"]))
        reached = set(catalogue_closure(classes, ["Recipe"], link_depth=1))
        assert "Diet" in reached
        assert "Diet" not in near
        assert near <= reached

    def test_a_nested_class_is_never_offered(self):
        """It reaches a document inside the property holding it, so offering
        it to the step that chooses classes would plan an entity with nowhere
        to live."""
        from oold_llm_bench.corpus.schemaorg import catalogue_closure

        classes = self._collection()
        reached = set(catalogue_closure(classes, ["Recipe", "Person"], link_depth=2))
        assert not {"HowToSupply", "ItemList", "ListItem", "QuantitativeValue"} & reached

    def test_what_a_link_brings_in_is_closed_upwards_too(self):
        from oold_llm_bench.corpus.schemaorg import catalogue_closure

        classes = self._collection()
        by = {c.name: c for c in classes}
        kept = set(catalogue_closure(classes, ["Recipe"], link_depth=1))
        for name in kept:
            assert {base for base in by[name].parents if base in by} <= kept, name

    def test_a_name_the_collection_does_not_hold_is_ignored(self):
        from oold_llm_bench.corpus.schemaorg import catalogue_closure

        classes = self._collection()
        assert catalogue_closure(classes, ["NoSuchClass"]) == ()


class TestTheStricterReadingAgainstTheCollection:
    """The four declarations whose right reading is known.

    Each is a property schema.org gives more than one range, where what a
    document about it actually states settles which range was meant. They are
    the whole of the evidence the rule was derived from, so they are asserted
    against the real collection rather than against a fixture that would only
    restate the rule.
    """

    def _collection(self, **read):
        from oold_llm_bench.playground.corpora import schemas_directory

        return {cls.name: cls for cls in load_classes(schemas_directory(), **read)}

    @pytest.fixture
    def strict(self):
        return self._collection(strict_readings=True)

    @pytest.fixture
    def loose(self):
        return self._collection()

    def test_an_address_is_the_postal_address_it_embeds(self, strict):
        """A reader taking the text branch has the property down as an array
        of strings and the address nowhere."""
        assert [item.ranges for item in strict["Person"].own_nested if item.name == "address"] == [("PostalAddress",)]

    def test_an_ingredient_is_the_property_value_and_not_the_list_it_sits_in(self, loose, strict):
        """`recipeIngredient` points at an `ItemList` or embeds a
        `PropertyValue`, and an ingredient is not a list member."""
        assert [item.ranges for item in loose["Recipe"].own_nested if item.name == "recipeIngredient"] == [
            ("ItemList",)
        ]
        assert [item.ranges for item in strict["Recipe"].own_nested if item.name == "recipeIngredient"] == [
            ("PropertyValue",)
        ]

    def test_a_quantitative_values_value_is_the_number_its_description_recommends(self, loose, strict):
        """Embedding the `StructuredValue` it also admits would nest a thing
        inside its own kind, and of the three literals left the description
        names one.

        Both readings now, where only the stricter one used to. The loose
        reading preferred the structured branch, so a measurement had no
        numeric slot at all and the only number on offer under
        `supply.requiredQuantity` was `minValue`; the profile states the
        range schema.org's own entry recommends, and the rule is no longer
        what this depends on.
        """
        for reading in (loose, strict):
            assert [slot.kind for slot in reading["QuantitativeValue"].own_slots if slot.name == "value"] == [
                Kind.NUMBER
            ]
            assert "value" not in {item.name for item in reading["QuantitativeValue"].own_nested}

    def test_a_recipes_nutrition_stays_the_object_it_only_ever_was(self, loose, strict):
        """One reading offered, so the rule has nothing to decide."""
        ranges = [item.ranges for item in strict["Recipe"].own_nested if item.name == "nutrition"]
        assert ranges == [("NutritionInformation",)]
        assert ranges == [item.ranges for item in loose["Recipe"].own_nested if item.name == "nutrition"]

    def test_a_collection_target_survives_where_it_is_the_only_reading(self, strict):
        """`supply` points at a `HowToSupply` and nothing else. Dropping the
        target would leave the property unreadable rather than better read,
        and `Recipe` was given these relations deliberately."""
        offered = {item.name: item.ranges for item in strict["HowTo"].own_nested}
        assert offered["supply"] == ("HowToSupply",)
        assert offered["tool"] == ("HowToTool",)

    def test_the_collections_are_derived_from_the_hierarchy(self):
        """Two roots and the closure under them, so the list does not go stale
        the next time the vocabulary grows a collection."""
        from oold_llm_bench.corpus.schemaorg import COLLECTION_ROOTS, _descendants_of

        classes = self._collection()
        found = _descendants_of(COLLECTION_ROOTS, {name: cls.parents for name, cls in classes.items()})
        assert {"ItemList", "ListItem", "BreadcrumbList", "OfferCatalog", "HowToStep"} <= found
        assert "PropertyValue" not in found
        assert "NutritionInformation" not in found


class TestTheCatalogueEntryDescribesTheSchema:
    """What the identify step is shown has to be what the extract step offers.

    `branches_for` was made to offer `Recipe` the links it inherits from
    `HowTo` while `render_class` still listed the declared ones, so the step
    was told a `HowToStep` exists as a class and never that a `Recipe` can
    hold one.
    """

    def _recipe(self):
        from oold_llm_bench.playground.corpora import schemas_directory

        classes = load_classes(schemas_directory())
        return classes, {c.name: c for c in classes}["Recipe"]

    def test_the_entry_lists_what_the_class_declares(self):
        from oold_llm_bench.corpus.schemaorg import offerable_links, render_class

        classes, recipe = self._recipe()
        names = [c.name for c in classes]
        entry = render_class(recipe, Variant.NATIVE, with_links=True, offered=names)
        offered = {link.name for link in offerable_links(recipe, names, declared_only=True)[0]}
        for name in offered:
            assert name in entry, name

    def test_the_entry_names_every_base_it_extends(self):
        """A reader resolves the inherited half by following them, so one of
        two bases is half a class: `LocalBusiness` is an `Organization` and a
        `Place`."""
        from oold_llm_bench.corpus.schemaorg import render_class

        classes, _ = self._recipe()
        local = {c.name: c for c in classes}["LocalBusiness"]
        entry = render_class(local, Variant.NATIVE, with_links=True, offered=[c.name for c in classes])
        assert "extends: " in entry
        for base in local.parents:
            assert base in entry, base

    def test_an_inherited_relation_is_left_to_the_entry_that_declares_it(self):
        from oold_llm_bench.corpus.schemaorg import render_class

        classes, recipe = self._recipe()
        names = [cls.name for cls in classes]
        entry = render_class(recipe, Variant.NATIVE, with_links=True, offered=names)
        assert "supply (link: HowToSupply)" not in entry
        # The line carries the property's own gloss before its range.
        assert "recipeInstructions" in entry and "(link:" in entry

    def test_an_entry_asked_for_no_catalogue_still_lists_what_it_declares(self):
        """The old call shape, so a caller that passes neither is unchanged."""
        from oold_llm_bench.corpus.schemaorg import render_class

        _, recipe = self._recipe()
        entry = render_class(recipe, Variant.NATIVE, with_links=True)
        assert "recipeInstructions" in entry and "(link:" in entry
        assert "supply" not in entry


class TestWhichClassesReachAClass:
    """The catalogue says what a class points at and never what points at it.

    A step choosing between two defensible classes cannot otherwise see that
    one of them can be attached to the rest of the document and the other
    cannot. One recipe page had its ingredients typed `Product`, which no
    property of a `Recipe` can hold, and every one came out isolated.
    """

    def _collection(self):
        from oold_llm_bench.playground.corpora import schemas_directory

        classes = load_classes(schemas_directory())
        return classes, {c.name: c for c in classes}

    def test_a_class_a_property_can_hold_names_the_property(self):
        from oold_llm_bench.corpus.schemaorg import reached_by

        classes, _ = self._collection()
        names = [c.name for c in classes]
        assert ("HowTo", "supply") in reached_by(classes, names)["HowToSupply"]

    def test_the_declaring_class_is_named_once_and_not_every_subclass(self):
        """`ItemList` came out reached by `accessModeSufficient` from every
        `CreativeWork` subclass, which is one relation said many times."""
        from oold_llm_bench.corpus.schemaorg import reached_by

        classes, _ = self._collection()
        names = [c.name for c in classes]
        holders = [holder for holder, prop in reached_by(classes, names)["ItemList"] if prop == "accessModeSufficient"]
        assert holders == ["CreativeWork"]

    def test_a_relation_no_dumped_class_declares_is_not_counted(self):
        from oold_llm_bench.corpus.schemaorg import reached_by

        classes, _ = self._collection()
        names = [c.name for c in classes]
        assert ("Recipe", "material") not in reached_by(classes, names)["Product"]

    def test_a_class_outside_the_catalogue_reaches_nothing_in_it(self):
        from oold_llm_bench.corpus.schemaorg import reached_by

        classes, _ = self._collection()
        found = reached_by(classes, ["Recipe", "HowToSupply"])
        assert set(found) <= {"Recipe", "HowToSupply"}
        for pairs in found.values():
            assert all(holder in {"Recipe", "HowToSupply"} for holder, _ in pairs)

    def test_the_entry_says_what_reaches_the_class(self):
        from oold_llm_bench.corpus.schemaorg import reached_by, render_class

        classes, by = self._collection()
        names = [c.name for c in classes]
        entry = render_class(
            by["HowToSupply"],
            Variant.NATIVE,
            with_links=True,
            offered=names,
            reached_by=reached_by(classes, names),
        )
        assert "reached by: " in entry
        assert "HowTo.supply" in entry

    def test_the_line_is_not_truncated(self):
        from oold_llm_bench.corpus.schemaorg import reached_by, render_class

        classes, by = self._collection()
        names = [c.name for c in classes]
        incoming = reached_by(classes, names)
        entry = render_class(by["ItemList"], Variant.NATIVE, with_links=True, offered=names, reached_by=incoming)
        assert "more" not in entry.split("reached by: ")[1]
        for holder, prop in incoming["ItemList"]:
            assert f"{holder}.{prop}" in entry

    def test_an_entry_asked_for_none_of_it_says_nothing(self):
        from oold_llm_bench.corpus.schemaorg import render_class

        _, by = self._collection()
        assert "reached by" not in render_class(by["HowToSupply"], Variant.NATIVE, with_links=True)


class TestAnEmbeddedObjectHoldsWhatItInherits:
    """A supply says how much of something a step needs.

    `HowToSupply` declares only `estimatedCost` and takes `requiredQuantity`
    from `HowToItem`, so a declared-only reading leaves it unable to state a
    quantity, which is half of what a supply is. The same rule the links
    already take.
    """

    def _supply(self, depth, strict=False):
        from oold_llm_bench.corpus.schemaorg import catalogue_closure, nested_schema
        from oold_llm_bench.playground.corpora import schemas_directory

        classes = load_classes(schemas_directory(), strict_readings=strict)
        by = {cls.name: cls for cls in classes}
        offered = catalogue_closure(classes, ["Recipe", "Person", "Organization", "Product"])
        held = next(item for item in by["HowTo"].nested if item.name == "supply")
        return nested_schema(held, classes, Variant.NATIVE, None, depth, offered)["items"]["properties"]

    def test_an_inherited_embedding_is_held(self):
        assert "requiredQuantity" in self._supply(2)

    def test_it_is_not_held_at_the_level_that_carries_no_embedding(self):
        """Depth one is slots and links and nothing below, which is the
        condition every result so far was measured under."""
        assert "requiredQuantity" not in self._supply(1)

    def test_the_quantity_carries_its_own_properties(self):
        quantity = self._supply(2)["requiredQuantity"].get("properties") or {}
        assert {"value", "unitText", "minValue", "maxValue"} <= set(quantity)

    def test_the_quantity_offers_one_slot_for_the_unit_and_not_two(self):
        """A page writes `ml` and never `MLT`. Offering the code beside the
        text is a second slot for a fact the first already holds, and it is
        also the slot whose presence decided whether the reader kept the
        measurement as a node or folded it to a string."""
        quantity = self._supply(2)["requiredQuantity"].get("properties") or {}
        assert "unitCode" not in quantity

    def test_the_amount_itself_is_offered_under_either_reading(self):
        """It used to need the stricter one, and that cost the corpus its point.

        schema.org gives `value` four ranges and the loose rule prefers the
        embedding, so a quantity had no numeric slot and a procedure needing
        four ounces of something was written as a lower bound of four. The
        profile states the range schema.org's own entry recommends.
        """
        loose = self._supply(2)["requiredQuantity"].get("properties") or {}
        strict = self._supply(2, strict=True)["requiredQuantity"].get("properties") or {}
        assert "value" in loose
        assert "value" in strict

    def test_the_thing_supplied_is_still_reachable_beside_it(self):
        """The quantity is what a supply says about the product, so losing
        the product to gain the quantity would be no gain."""
        assert "item" in self._supply(2)


class TestABackReferenceRunsThroughNestedObjects:
    """A nested class is never offered, so a route that passes through one
    ended at it: `HowTo.supply` reached `HowToSupply` and stopped, and
    `HowTo.supply.item`, which is what actually reaches a product, appeared
    in no entry. Asked which class to place an ingredient in, a model reading
    `Product` saw it reached only by other products.
    """

    def _corpus(self):
        return [
            SchemaClass(name="Thing", slots=(), parents=(), label="Thing", description="A thing."),
            SchemaClass(
                name="HowTo",
                slots=(),
                parents=("Thing",),
                label="HowTo",
                description="Instructions.",
                nested=(Nested(name="supply", ranges=("HowToSupply",)),),
            ),
            SchemaClass(
                name="HowToSupply",
                slots=(),
                parents=("Thing",),
                label="HowToSupply",
                description="Something a step consumes.",
                links=(Link(name="item", ranges=("Thing",)),),
            ),
        ]

    def test_the_route_through_a_nested_object_is_named(self):
        from oold_llm_bench.corpus.schemaorg import reached_by

        found = reached_by(self._corpus(), ["Thing", "HowTo"])
        assert ("HowTo", "supply.item") in found["Thing"]

    def test_the_route_up_to_the_object_is_kept_too(self):
        """A nested class out of the offered set still says which entity
        would hold it."""
        from oold_llm_bench.corpus.schemaorg import reached_by

        found = reached_by(self._corpus(), ["Thing", "HowTo", "HowToSupply"])
        assert ("HowTo", "supply") in found["HowToSupply"]

    def test_a_route_whose_far_end_is_not_offered_is_not_named(self):
        from oold_llm_bench.corpus.schemaorg import reached_by

        assert "Thing" not in reached_by(self._corpus(), ["HowTo"])

    def test_the_holder_is_the_class_the_route_starts_at(self, corpus):
        from oold_llm_bench.corpus.schemaorg import reached_by

        classes = list(corpus.values())
        reached = reached_by(classes, [cls.name for cls in classes])
        for pairs in reached.values():
            for holder, prop in pairs:
                assert holder in corpus
                assert not prop.startswith(".")


class TestAMeasurementTakesOneObject:
    """A supply repeats and a quantity does not. Left unbounded, the amount
    arrived split across two objects, one carrying the number and the other
    the unit.
    """

    def _nested(self, corpus, *, single):
        from oold_llm_bench.corpus.schemaorg import SINGLE_NESTED, nested_schema

        held = next(
            (item for cls in corpus.values() for item in cls.nested if (item.name in SINGLE_NESTED) is single),
            None,
        )
        if held is None:
            pytest.skip("this corpus offers no such nested property")
        return nested_schema(held, list(corpus.values()), Variant.NATIVE)

    def test_a_measurement_is_one_object(self, corpus):
        """Said by the type and not by a cap on an array of one: `maxItems`
        is advisory on at least one provider, which returned two objects
        under it."""
        assert self._nested(corpus, single=True)["type"] == "object"

    def test_a_property_that_repeats_is_still_an_array(self, corpus):
        assert self._nested(corpus, single=False)["type"] == "array"


class TestThePreferenceIsAPatch:
    """The preferred graph structure is a document merged over the vendored
    collection, not a set of constants nothing outside this package can read.
    """

    def test_merge_adds_a_member(self):
        from oold_llm_bench.corpus.preferences import merge

        assert merge({"type": "object"}, {"x-graph-single": True}) == {
            "type": "object",
            "x-graph-single": True,
        }

    def test_merge_recurses_into_an_object(self):
        from oold_llm_bench.corpus.preferences import merge

        merged = merge({"properties": {"a": {"type": "string"}}}, {"properties": {"b": {"type": "number"}}})
        assert merged["properties"] == {"a": {"type": "string"}, "b": {"type": "number"}}

    def test_null_removes_the_member_it_names(self):
        """RFC 7396 section 2, and the one reason the patch never needs to
        rewrite a list: a refinement is a keyword, not list surgery."""
        from oold_llm_bench.corpus.preferences import merge

        assert merge({"a": 1, "b": 2}, {"b": None}) == {"a": 1}

    def test_the_target_is_not_modified(self):
        from oold_llm_bench.corpus.preferences import merge

        base = {"type": "object"}
        merge(base, {"x-graph-single": True})
        assert base == {"type": "object"}

    def test_a_refinement_for_a_class_the_collection_lacks_is_ignored(self):
        """A caller may have loaded a subset, and a refinement is not a class."""
        from oold_llm_bench.corpus.preferences import apply

        assert apply({"Thing": {"type": "object"}}, {"Absent": {"x-graph-single": True}}) == {
            "Thing": {"type": "object"}
        }

    def test_the_constants_come_from_the_patch(self):
        from oold_llm_bench.corpus.preferences import MANY, SINGLE, load, named, roots
        from oold_llm_bench.corpus.schemaorg import COLLECTION_LINKS, NESTED_ROOTS, SINGLE_NESTED

        held = load()
        assert set(NESTED_ROOTS) == set(roots(held))
        assert named(held, MANY) == COLLECTION_LINKS
        assert named(held, SINGLE) == SINGLE_NESTED

    def _profiles(self, tmp_path):
        source = tmp_path / "schemas"
        source.mkdir()
        write_corpus(source)
        empty = tmp_path / "empty"
        empty.mkdir()
        stated = tmp_path / "stated"
        stated.mkdir()
        (stated / "QuantitativeValue.schema.json").write_text(
            json.dumps({"title": "QuantitativeValue", "x-graph-written-inside": True}),
            encoding="utf-8",
        )
        (stated / "SingleFamilyResidence.schema.json").write_text(
            json.dumps({"title": "SingleFamilyResidence", "properties": {"numberOfRooms": {"x-graph-single": True}}}),
            encoding="utf-8",
        )
        return source, empty, stated

    def test_a_second_profile_is_read_instead_of_the_shipped_one(self, tmp_path):
        """What `patches=` is for, and what it silently did not do.

        The cardinality and the entity boundary were module constants read at
        render time, so a load under another profile produced classes from
        that profile and schemas from the shipped one. Two profiles could not
        be compared in one process, which is the only reason to have the
        parameter at all.
        """
        source, empty, stated = self._profiles(tmp_path)
        loose = {cls.name: cls for cls in load_classes(source, patches=(empty,))}
        held = {cls.name: cls for cls in load_classes(source, patches=(stated,))}

        assert not loose["QuantitativeValue"].written_inside
        assert held["QuantitativeValue"].written_inside

        def rooms(loaded):
            return next(item for item in loaded["SingleFamilyResidence"].nested if item.name == "numberOfRooms")

        assert not rooms(loose).single
        assert rooms(held).single

    def test_the_two_profiles_render_different_schemas(self, tmp_path):
        """The half the parameter did not reach: the answer shape itself."""
        source, empty, stated = self._profiles(tmp_path)
        loose = {cls.name: cls for cls in load_classes(source, patches=(empty,))}
        held = {cls.name: cls for cls in load_classes(source, patches=(stated,))}

        def rendered(loaded):
            item = next(i for i in loaded["SingleFamilyResidence"].nested if i.name == "numberOfRooms")
            return nested_schema(item, list(loaded.values()), Variant.NATIVE, 6, 1, None)

        assert rendered(loose)["type"] == "array"
        assert rendered(held)["type"] == "object"

    def test_a_profile_that_names_no_roots_leaves_every_class_standalone(self, tmp_path):
        source, empty, _ = self._profiles(tmp_path)
        assert not any(cls.written_inside for cls in load_classes(source, patches=(empty,)))

    def test_every_rule_says_why_and_how_it_was_reached(self):
        """A rule applies to classes nobody listed, so its reason is the only
        thing a reader has. `evidence` separates the refinements that moved a
        number from the ones that were argued for."""
        from oold_llm_bench.corpus.preferences import rules

        for rule in rules():
            assert rule.get("$comment"), rule
            assert rule.get("evidence") in {"measured", "asserted"}, rule
            assert rule.get("select"), rule
            assert isinstance(rule.get("patch"), dict), rule

    RAW: ClassVar[dict[str, dict]] = {
        "Thing": {"title": "Thing", "properties": {"name": {"type": "array"}}},
        "CreativeWork": {"title": "CreativeWork", "allOf": [{"$ref": "Thing.schema.json"}], "properties": {}},
        "HowTo": {
            "title": "HowTo",
            "allOf": [{"$ref": "CreativeWork.schema.json"}],
            "properties": {"supply": {"type": "array"}},
        },
        "Recipe": {"title": "Recipe", "allOf": [{"$ref": "HowTo.schema.json"}], "properties": {}},
        "QuantitativeValue": {"title": "QuantitativeValue", "properties": {"unitText": {"type": "array"}}},
        "Measured": {"title": "Measured", "allOf": [{"$ref": "QuantitativeValue.schema.json"}], "properties": {}},
        "Person": {"title": "Person", "allOf": [{"$ref": "Thing.schema.json"}], "properties": {}},
    }
    LINEAGE: ClassVar[dict[str, tuple[str, ...]]] = {
        name: tuple(ref["$ref"][: -len(".schema.json")] for ref in (schema.get("allOf") or []))
        for name, schema in RAW.items()
    }

    def test_every_rule_reaches_at_least_one_class(self):
        """A selector that names nothing is a statement about a vocabulary
        this profile is not being applied to."""
        from oold_llm_bench.corpus.preferences import expand, rules
        from oold_llm_bench.playground.corpora import schemas_directory

        try:
            directory = schemas_directory()
        except Exception:
            pytest.skip("set OOLD_BENCH_SCHEMAS to the generated schema.org module")
        loaded = [json.loads(path.read_text(encoding="utf-8")) for path in directory.glob("*.schema.json")]
        full = {schema["title"]: schema for schema in loaded if schema.get("title")}
        lineage = {
            name: tuple(ref.get("$ref", "")[: -len(".schema.json")] for ref in (schema.get("allOf") or []))
            for name, schema in full.items()
        }
        # Through `resolve`'s own reading of what is written inside, because a
        # rule selecting on that is handed the answer rather than working it
        # out from the patch it is helping to build.
        from oold_llm_bench.corpus.preferences import _descendants, load, roots

        inside = _descendants(roots(load()), full, lineage)
        for rule in rules():
            assert expand([rule], full, lineage, inside), rule

    def test_a_rule_and_the_files_it_replaces_merge_the_same(self):
        """The acceptance condition for stating a preference once.

        A rule selecting the same classes as a set of per-class files has to
        produce the identical patch, or the move from one to the other is a
        change of meaning dressed as a tidy-up.
        """
        from oold_llm_bench.corpus.preferences import expand

        rule = {"select": {"classes": ["HowTo", "Recipe"]}, "patch": {"properties": {"material": None}}}
        written = {
            "HowTo": {"properties": {"material": None}},
            "Recipe": {"properties": {"material": None}},
        }
        assert expand([rule], self.RAW, self.LINEAGE) == written

    def test_below_selects_a_subtree(self):
        from oold_llm_bench.corpus.preferences import expand

        rule = {"select": {"below": "HowTo"}, "patch": {"x-graph-written-inside": True}}
        assert set(expand([rule], self.RAW, self.LINEAGE)) == {"HowTo", "Recipe"}

    def test_declaring_selects_every_class_holding_the_property(self):
        """Inherited counts: a refinement is about what a class carries, not
        about which ancestor wrote it down."""
        from oold_llm_bench.corpus.preferences import expand

        rule = {"select": {"declaring": "unitText"}, "patch": {"properties": {"unitText": {"x-graph-single": True}}}}
        assert set(expand([rule], self.RAW, self.LINEAGE)) == {"QuantitativeValue", "Measured"}

    def test_two_selectors_are_an_intersection(self):
        from oold_llm_bench.corpus.preferences import expand

        rule = {"select": {"below": "CreativeWork", "declaring": "name"}, "patch": {"x-graph-single": True}}
        assert set(expand([rule], self.RAW, self.LINEAGE)) == {"CreativeWork", "HowTo", "Recipe"}

    def test_a_per_class_file_outranks_a_rule_that_reached_it(self):
        from oold_llm_bench.corpus.preferences import expand, layer

        ruled = expand(
            [{"select": {"below": "HowTo"}, "patch": {"properties": {"supply": {"description": "generic"}}}}],
            self.RAW,
            self.LINEAGE,
        )
        stated = layer(ruled, {"HowTo": {"properties": {"supply": {"description": "specific"}}}})
        assert stated["HowTo"]["properties"]["supply"]["description"] == "specific"
        assert stated["Recipe"]["properties"]["supply"]["description"] == "generic"

    def _written(self, tmp_path):
        """The fixture collection, patched and written back out as one."""
        from oold_llm_bench.corpus.preferences import SUFFIX, resolve, serialize

        source = tmp_path / "schemas"
        source.mkdir()
        write_corpus(source)
        profile = tmp_path / "profile"
        profile.mkdir()
        (profile / "QuantitativeValue.schema.json").write_text(
            json.dumps({
                "title": "QuantitativeValue",
                "x-graph-written-inside": True,
                "properties": {"value": {"x-graph-single": True}},
            }),
            encoding="utf-8",
        )
        (profile / "Residence.schema.json").write_text(
            json.dumps({"title": "Residence", "properties": {"hasMeasurement": None}}),
            encoding="utf-8",
        )
        loaded = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(source.glob(f"*{SUFFIX}"))]
        raw = {schema.get("title") or "": schema for schema in loaded if schema.get("title")}
        lineage = {
            name: tuple(ref.get("$ref", "")[: -len(SUFFIX)] for ref in (schema.get("allOf") or []))
            for name, schema in raw.items()
        }
        out = tmp_path / "written"
        out.mkdir()
        for name, schema in serialize(raw, resolve(raw, lineage, (profile,)), lineage).items():
            (out / f"{name}{SUFFIX}").write_text(json.dumps(schema, indent=2), encoding="utf-8")
        return source, profile, out

    def test_the_patched_collection_round_trips_as_a_collection(self, tmp_path):
        """What makes the profile a reference rather than a build step.

        Equal on what a loader resolves and not on the files: a class refining
        an inherited property ends up declaring it, so the written collection
        is denormalised against the source on purpose.
        """
        source, profile, out = self._written(tmp_path)
        patched = {cls.name: cls for cls in load_classes(source, patches=(profile,))}
        # No profile on the second load. That is the claim: the written
        # collection carries the preference and needs nothing beside it.
        empty = tmp_path / "none"
        empty.mkdir(exist_ok=True)
        again = {cls.name: cls for cls in load_classes(out, patches=(empty,))}

        assert set(patched) == set(again)
        for name, cls in patched.items():
            assert {s.name for s in cls.slots} == {s.name for s in again[name].slots}, name
            assert {link.name for link in cls.links} == {link.name for link in again[name].links}, name
            assert {item.name for item in cls.nested} == {item.name for item in again[name].nested}, name
            assert cls.written_inside == again[name].written_inside, name
            assert {s.name for s in cls.slots if s.single} == {s.name for s in again[name].slots if s.single}, name

    def test_a_suppressed_property_stays_absent_after_the_round_trip(self, tmp_path):
        """The case that fails if the removal is not written down.

        A merged document has no `null` left to read, and the ancestor still
        declares the property, so a collection saying nothing about it hands
        the property back on the next load.
        """
        from oold_llm_bench.corpus.preferences import SUPPRESSED

        source, profile, out = self._written(tmp_path)
        written = json.loads((out / "Residence.schema.json").read_text(encoding="utf-8"))
        assert written[SUPPRESSED] == ["hasMeasurement"]

        patched = {cls.name: cls for cls in load_classes(source, patches=(profile,))}
        # No profile on the second load. That is the claim: the written
        # collection carries the preference and needs nothing beside it.
        empty = tmp_path / "none"
        empty.mkdir(exist_ok=True)
        again = {cls.name: cls for cls in load_classes(out, patches=(empty,))}
        for loaded in (patched, again):
            held = loaded["SingleFamilyResidence"]
            assert "hasMeasurement" not in {item.name for item in held.nested}
            assert "hasMeasurement" not in {s.name for s in held.slots}

    @pytest.mark.skipif(
        not (os.environ.get("OOLD_BENCH_SCHEMAS") and Path(os.environ["OOLD_BENCH_SCHEMAS"]).is_dir()),
        reason="set OOLD_BENCH_SCHEMAS to the generated schema.org module",
    )
    def test_the_shipped_profile_round_trips_over_the_whole_collection(self, tmp_path):
        """The fixture has seven classes and the artifact has 919.

        What this catches that the fixture cannot: a keyword the shipped
        profile states on a class the fixture does not hold, and a suppression
        whose ancestor is several levels up.
        """
        from oold_llm_bench.corpus.preferences import SUFFIX, resolve, serialize
        from oold_llm_bench.playground.corpora import schemas_directory

        source = schemas_directory()
        loaded = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(source.glob(f"*{SUFFIX}"))]
        raw = {schema.get("title") or "": schema for schema in loaded if schema.get("title")}
        lineage = {
            name: tuple(ref.get("$ref", "")[: -len(SUFFIX)] for ref in (schema.get("allOf") or []))
            for name, schema in raw.items()
        }
        out = tmp_path / "written"
        out.mkdir()
        for name, schema in serialize(raw, resolve(raw, lineage), lineage).items():
            (out / f"{name}{SUFFIX}").write_text(json.dumps(schema, indent=2), encoding="utf-8")
        empty = tmp_path / "none"
        empty.mkdir()

        patched = {cls.name: cls for cls in load_classes(source)}
        again = {cls.name: cls for cls in load_classes(out, patches=(empty,))}
        assert set(patched) == set(again)
        for name, cls in patched.items():
            assert {s.name for s in cls.slots} == {s.name for s in again[name].slots}, name
            assert {link.name for link in cls.links} == {link.name for link in again[name].links}, name
            assert {item.name for item in cls.nested} == {item.name for item in again[name].nested}, name
            assert cls.written_inside == again[name].written_inside, name
            assert {s.name for s in cls.slots if s.single} == {s.name for s in again[name].slots if s.single}, name
            assert {i.name for i in cls.nested if i.single} == {i.name for i in again[name].nested if i.single}, name
            assert {link.name for link in cls.links if link.many} == {
                link.name for link in again[name].links if link.many
            }, name

    def test_every_refinement_says_why(self):
        """A published patch that states a preference without its reason is
        a preference nobody can review."""
        from oold_llm_bench.corpus.preferences import WRITTEN_INSIDE, load

        for name, entry in load().items():
            properties = entry.get("properties") or {}
            # A removal is a null and cannot carry a comment, so the class
            # says why it does not carry the property.
            if entry.get(WRITTEN_INSIDE) or any(body is None for body in properties.values()):
                assert entry.get("$comment"), name
            for prop, body in properties.items():
                if body is not None:
                    assert body.get("$comment"), f"{name}.{prop}"


class TestRefiningAnInheritedProperty:
    """Merge patch is defined over one document, and these put inheritance in
    an allOf reference rather than in the member being refined. Patching a
    description onto a subclass produced a member holding a description and
    nothing else, which carries no range and is not a property at all.
    """

    RAW: ClassVar[dict] = {
        "Thing": {"properties": {"name": {"type": "string", "description": "A name."}}},
        "ListItem": {"properties": {"item": {"type": "string", "x-range": ["Thing"], "description": "An entry."}}},
        "HowToItem": {"properties": {"requiredQuantity": {"type": "number"}}},
        "HowToSupply": {"properties": {"estimatedCost": {"type": "number"}}},
    }
    PARENTS: ClassVar[dict] = {"ListItem": ("Thing",), "HowToItem": ("ListItem",), "HowToSupply": ("HowToItem",)}

    def _applied(self, patch, parents=None):
        from oold_llm_bench.corpus.preferences import apply

        return apply(self.RAW, patch, self.PARENTS if parents is None else parents)

    def test_the_ancestors_whole_member_is_kept(self):
        held = self._applied({"HowToSupply": {"properties": {"item": {"description": "A supply."}}}})
        item = held["HowToSupply"]["properties"]["item"]
        assert item["description"] == "A supply."
        assert item["type"] == "string"
        assert item["x-range"] == ["Thing"]

    def test_the_ancestor_keeps_its_own_wording(self):
        held = self._applied({"HowToSupply": {"properties": {"item": {"description": "A supply."}}}})
        assert held["ListItem"]["properties"]["item"]["description"] == "An entry."

    def test_the_ancestors_member_is_not_mutated(self):
        """The seed is a copy, because one class refining a property must not
        change it for every other class below the same ancestor."""
        self._applied({"HowToSupply": {"properties": {"item": {"description": "A supply."}}}})
        assert self.RAW["ListItem"]["properties"]["item"]["description"] == "An entry."

    def test_a_property_the_class_already_declares_is_merged_not_seeded(self):
        held = self._applied({"HowToSupply": {"properties": {"estimatedCost": {"description": "Cost."}}}})
        cost = held["HowToSupply"]["properties"]["estimatedCost"]
        assert cost == {"type": "number", "description": "Cost."}

    def test_a_property_no_ancestor_declares_stays_as_given(self):
        held = self._applied({"HowToSupply": {"properties": {"invented": {"description": "New."}}}})
        assert held["HowToSupply"]["properties"]["invented"] == {"description": "New."}

    def test_the_nearest_ancestor_wins(self):
        raw = {
            "A": {"properties": {"p": {"type": "string", "from": "A"}}},
            "B": {"properties": {"p": {"type": "string", "from": "B"}}},
            "C": {"properties": {}},
        }
        from oold_llm_bench.corpus.preferences import apply

        held = apply(raw, {"C": {"properties": {"p": {"description": "x"}}}}, {"C": ("B", "A"), "B": (), "A": ()})
        assert held["C"]["properties"]["p"]["from"] == "B"

    def test_a_chain_that_loops_returns_rather_than_recurses(self):
        from oold_llm_bench.corpus.preferences import apply

        raw = {"A": {"properties": {}}, "B": {"properties": {}}}
        held = apply(raw, {"A": {"properties": {"p": {"description": "x"}}}}, {"A": ("B",), "B": ("A",)})
        assert held["A"]["properties"]["p"] == {"description": "x"}

    def test_a_class_with_no_chain_given_still_patches(self):
        """Callers that hold no hierarchy keep the behaviour they had."""
        held = self._applied({"HowToSupply": {"properties": {"estimatedCost": {"description": "Cost."}}}}, parents={})
        assert held["HowToSupply"]["properties"]["estimatedCost"]["description"] == "Cost."

    def test_the_refining_class_declares_what_it_refined(self):
        """Downstream reads it as the class's own, which is the point: a
        catalogue built from it says what this class means by the property,
        and the ancestor still says what it meant."""
        held = self._applied({"HowToSupply": {"properties": {"item": {"description": "A supply."}}}})
        assert "item" in held["HowToSupply"]["properties"]
        assert held["ListItem"]["properties"]["item"]["description"] == "An entry."


class TestThePatchIsACollection:
    """A patch directory is a schema collection like the source: a file per
    class, titled with the class, applied on a name match.
    """

    def _dirs(self, tmp_path, **files):
        import json

        root = tmp_path / "patch"
        root.mkdir(exist_ok=True)
        for name, body in files.items():
            (root / f"{name}.schema.json").write_text(json.dumps(body), encoding="utf-8")
        return root

    def test_a_file_is_read_under_its_title(self, tmp_path):
        from oold_llm_bench.corpus.preferences import load

        root = self._dirs(tmp_path, Odd={"title": "Even", "x-graph-single": True})
        assert set(load([root])) == {"Even"}

    def test_a_file_without_a_title_is_read_under_its_name(self, tmp_path):
        from oold_llm_bench.corpus.preferences import load

        root = self._dirs(tmp_path, Thing={"x-graph-written-inside": True})
        assert set(load([root])) == {"Thing"}

    def test_directories_layer_in_order(self, tmp_path):
        """A profile built from a shared base and a local override, neither
        knowing about the other."""
        from oold_llm_bench.corpus.preferences import load

        base = self._dirs(tmp_path, Thing={"title": "Thing", "description": "base", "x-graph-single": True})
        over = tmp_path / "over"
        over.mkdir()
        (over / "Thing.schema.json").write_text('{"title": "Thing", "description": "local"}', encoding="utf-8")
        held = load([base, over])
        assert held["Thing"]["description"] == "local"
        assert held["Thing"]["x-graph-single"] is True

    def test_a_directory_that_is_not_there_is_skipped(self, tmp_path):
        from oold_llm_bench.corpus.preferences import load

        assert load([tmp_path / "absent"]) == {}

    def test_a_class_the_source_lacks_is_added(self):
        from oold_llm_bench.corpus.preferences import apply

        held = apply({"Thing": {"properties": {}}}, {"Marinade": {"title": "Marinade", "type": "object"}}, {})
        assert set(held) == {"Thing", "Marinade"}
        assert held["Marinade"]["title"] == "Marinade"

    def test_a_class_is_told_from_a_refinement_by_what_it_declares(self):
        from oold_llm_bench.corpus.preferences import declares_a_class

        assert declares_a_class({"type": "object"})
        assert declares_a_class({"allOf": [{"$ref": "Product.schema.json"}]})
        assert not declares_a_class({"title": "Brand", "properties": {"x": {"x-graph-single": True}}})

    def test_an_added_class_does_not_disturb_the_source(self):
        from oold_llm_bench.corpus.preferences import apply

        held = apply({"Thing": {"properties": {"name": {"type": "string"}}}}, {"Marinade": {"type": "object"}}, {})
        assert held["Thing"] == {"properties": {"name": {"type": "string"}}}


class TestAPropertyAClassDoesNotCarry:
    """RFC 7396 removes a member by setting it to null, which is what a
    profile means by "this class has no such property". Removing it from the
    class's own map is not enough: inheritance is an allOf reference, so the
    property arrives again from the ancestor that declares it.
    """

    def test_the_names_are_read_off_the_patch(self):
        from oold_llm_bench.corpus.preferences import suppressed

        assert suppressed({"HowToSupply": {"properties": {"name": None, "url": {"x": 1}}}}) == {
            "HowToSupply": frozenset({"name"})
        }

    def test_a_patch_removing_nothing_is_not_listed(self):
        from oold_llm_bench.corpus.preferences import suppressed

        assert suppressed({"Thing": {"properties": {"name": {"description": "x"}}}}) == {}

    def test_layering_keeps_a_removal_rather_than_applying_it(self):
        """Two patches are not a document: a layer saying a class does not
        carry a property is stating that, and merging it away would lose the
        statement before anything read it."""
        import json
        import tempfile

        from oold_llm_bench.corpus.preferences import load, suppressed

        with tempfile.TemporaryDirectory() as held:
            root = Path(held)
            (root / "a").mkdir()
            (root / "b").mkdir()
            (root / "a" / "HowToSupply.schema.json").write_text(
                json.dumps({"title": "HowToSupply", "properties": {"name": {"description": "a name"}}}),
                encoding="utf-8",
            )
            (root / "b" / "HowToSupply.schema.json").write_text(
                json.dumps({"title": "HowToSupply", "properties": {"name": None}}), encoding="utf-8"
            )
            patch = load([root / "a", root / "b"])
        assert patch["HowToSupply"]["properties"]["name"] is None
        assert suppressed(patch) == {"HowToSupply": frozenset({"name"})}

    def test_the_class_loses_the_inherited_property(self):
        from oold_llm_bench.corpus.schemaorg import _effective

        declared = {"Thing": (Slot(name="name", kind=Kind.TEXT),), "HowToSupply": ()}
        parents: dict[str, tuple[str, ...]] = {"HowToSupply": ("Thing",), "Thing": ()}
        kept = _effective("HowToSupply", parents, declared, absent={"HowToSupply": frozenset({"name"})})
        assert [item.name for item in kept] == []

    def test_a_sibling_keeps_it(self):
        from oold_llm_bench.corpus.schemaorg import _effective

        declared = {"Thing": (Slot(name="name", kind=Kind.TEXT),), "HowToTool": ()}
        parents: dict[str, tuple[str, ...]] = {"HowToTool": ("Thing",), "Thing": ()}
        kept = _effective("HowToTool", parents, declared, absent={"HowToSupply": frozenset({"name"})})
        assert [item.name for item in kept] == ["name"]

    def test_the_shipped_profile_drops_it_from_a_supply(self):
        from oold_llm_bench.corpus.schemaorg import load_classes
        from oold_llm_bench.playground.corpora import MissingSchemas, schemas_directory

        try:
            classes = {cls.name: cls for cls in load_classes(schemas_directory())}
        except MissingSchemas as absent:
            pytest.skip(str(absent))
        assert "name" not in {slot.name for slot in classes["HowToSupply"].slots}
        assert "name" in {slot.name for slot in classes["ListItem"].slots}
