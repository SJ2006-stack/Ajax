from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from enterpriserag.ingest.extract import PersonSeed
from enterpriserag.llm import LlmClient, parse_json_object


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def initials(name: str) -> str:
    parts = [part for part in normalize_name(name).split() if part]
    return "".join(part[0] for part in parts)


def email_domain(email: str) -> str:
    if "@" not in email:
        return ""
    return email.rsplit("@", 1)[-1].lower()


@dataclass(frozen=True)
class ResolvedPerson:
    canonical_key: str
    seed: PersonSeed
    aliases: tuple[PersonSeed, ...]


def _block_key(person: PersonSeed) -> str:
    if person.email:
        domain = email_domain(person.email)
        local = person.email.split("@", 1)[0]
        return f"email:{domain}:{local.split('.')[0]}"
    name = normalize_name(person.name)
    if not name:
        return f"raw:{person.handle or person.name}"
    parts = name.split()
    last = parts[-1] if parts else ""
    return f"name:{last}:{initials(person.name)}"


def _deterministic_match(left: PersonSeed, right: PersonSeed) -> bool:
    if left.email and right.email and left.email.lower() == right.email.lower():
        return True
    if normalize_name(left.name) and normalize_name(left.name) == normalize_name(right.name):
        return True
    if left.handle and right.handle and left.handle.lower() == right.handle.lower():
        return True
    return False


def _llm_match(llm: LlmClient, left: PersonSeed, right: PersonSeed) -> bool:
    payload = parse_json_object(
        llm.complete(
            "Entity resolution. Reply with JSON {\"match\": true|false}.",
            (
                f"Are these the same person?\n"
                f"A: name={left.name} email={left.email} handle={left.handle}\n"
                f"B: name={right.name} email={right.email} handle={right.handle}"
            ),
        )
    )
    return bool(payload.get("match"))


def resolve_people(people: list[PersonSeed], llm: LlmClient | None = None) -> list[ResolvedPerson]:
    buckets: dict[str, list[PersonSeed]] = defaultdict(list)
    for person in people:
        buckets[_block_key(person)].append(person)

    resolved: list[ResolvedPerson] = []
    used: set[int] = set()
    indexed = list(people)
    id_of = {id(person): idx for idx, person in enumerate(indexed)}

    for bucket in buckets.values():
        remaining = list(bucket)
        while remaining:
            seed = remaining.pop(0)
            if id_of[id(seed)] in used:
                continue
            aliases: list[PersonSeed] = []
            used.add(id_of[id(seed)])
            survivors: list[PersonSeed] = []
            for other in remaining:
                if id_of[id(other)] in used:
                    continue
                matched = _deterministic_match(seed, other)
                if not matched and llm is not None:
                    matched = _llm_match(llm, seed, other)
                if matched:
                    aliases.append(other)
                    used.add(id_of[id(other)])
                else:
                    survivors.append(other)
            remaining = survivors
            key = seed.email or normalize_name(seed.name) or seed.handle
            resolved.append(ResolvedPerson(canonical_key=key, seed=seed, aliases=tuple(aliases)))
    return resolved
