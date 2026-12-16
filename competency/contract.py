"""The recommendation contract: which status a competency may carry, and why.

Proposal §3.3.1: every competency gets "status kelayakan (eksploratif, kandidat
tinjauan, atau 'siap ditelaah formal') sesuai syarat keabsahan yang dipenuhi".

  eksploratif            something blocks it: the group is not valid, too few
                         postings, the statement is not grounded.
  eksploratif, menunggu  nothing in the evidence blocks it, but the corpus is not
  korpus valid           yet declared valid for the Indonesian claim. Tabel 3.8
                         gives "Korpus valid" as a minimum condition of
                         "kandidat tinjauan", so the status stays "eksploratif",
                         with this sub-label (contract-v3; the researcher,
                         2026-12-03, after the audit of EXP-051).
  kandidat tinjauan      nothing in the evidence blocks it AND the corpus is
                         valid. It is worth an expert's time.
  siap ditelaah formal   as above AND the corpus is valid for the Indonesian
                         claim AND it maps to an okupasi AND experts reviewed it
                         AND it is stable across runs. The pipeline can never reach this status by
                         itself: the last three are facts about the study, set
                         by a person, and they default to "not yet".

A missing okupasi does not keep a competency off the working list (contract-v4; the
researcher, 2026-12-16, after the Gemini audit, EXP-080). Tabel 3.8 asks for the
mapping ("pemetaan") only at "siap ditelaah formal"; until contract-v3 the code asked
for it at the first step and held back 126 competencies of run v19 for that reason
alone, "Perform debugging" (1,714 postings) among them. It is listed under
`blockers_to_formal_review`, so a reader still sees it.

What does NOT enter the status: the KKNI level. The researcher's instruction
(2026-11-19): KKNI is additional information, there to tell the reader at which
level a competency sits. It never blocks, raises or orders a competency. A test
holds this.

Which grounding check applies depends on who wrote the statement. A rule
statement is short and made of the group's own words, so the share of its words
found in the evidence is the check (`min_grounding`). A statement from the
earlier LLM generator abstracts on purpose and scores low on that measure; for
it the check is the generator's own evidence filter (a product or method it
names must be named by the sources), passed as `grounding_passed`. Which check
was used is written into the decision.

Every decision lists its blockers, so the status can be explained and argued
with. The two thresholds are STARTING VALUES carried over from the pre-approval
pipeline; they are to be fixed with the promotor and written into the
configuration registry before any profile is released.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import STATUS_AWAITING, STATUS_CANDIDATE, STATUS_EXPLORATORY, STATUS_READY, VALID


GENERAL_DUTY_BLOCKER = "statement_too_general"
UNMAPPED = "okupasi_unmapped"


@dataclass(frozen=True)
class ContractConfig:
    min_postings: int = 5
    min_grounding: float = 0.80
    thresholds_status: str = "starting values, not yet agreed"
    # A general duty ("Develop solutions", "Improve systems": a general object that no
    # tool places and of which the postings state no standard, quality or outcome) is not
    # a competency yet: it is held back from the review candidates and listed as a general
    # duty for the experts to elaborate, never dropped (the researcher, 2026-11-23: "move
    # them out"). False = contract-v1: it stays a review candidate with a mark.
    hold_back_general_duties: bool = True
    # Tabel 3.8 of the approved proposal: "kandidat tinjauan" needs a valid corpus. Until a
    # person sets `StudyFacts.corpus_valid_for_indonesian_claim`, a competency without any
    # blocker is "eksploratif" with the sub-label STATUS_AWAITING (the researcher,
    # 2026-12-03). False = contract-v2: such a competency is a "kandidat tinjauan" at once.
    candidate_needs_a_valid_corpus: bool = True
    # Tabel 3.8 asks for the okupasi mapping at "siap ditelaah formal", not before. True =
    # contract-v3: a competency that maps to no okupasi is held back from the working list.
    okupasi_needed_for_the_working_list: bool = False
    version: str = "contract-v4"


@dataclass(frozen=True)
class StudyFacts:
    """Set by a person, never inferred from the data."""
    corpus_valid_for_indonesian_claim: bool = False
    expert_review_passed: bool = False
    stability_validated: bool = False


def decide(*, group_status: str, n_postings: int, grounding: float,
           okupasi_mapped: bool | None, cfg: ContractConfig | None = None,
           facts: StudyFacts | None = None, grounding_passed: bool | None = None,
           fragment: bool = False, names_work: bool = True,
           too_general: bool = False) -> dict:
    """`okupasi_mapped` is None when the mapping step was not run; that blocks, because
    the evidence package is then incomplete. False (run, nothing found) blocks only the
    formal review.
    `grounding_passed`, when given, is the verdict of the statement writer's own
    evidence filter and replaces the lexical threshold."""
    cfg, facts = cfg or ContractConfig(), facts or StudyFacts()
    core = []
    if group_status != VALID:
        core.append(f"group_status={group_status or 'unknown'}")
    if n_postings < cfg.min_postings:
        core.append(f"postings<{cfg.min_postings}")
    if fragment:
        # the phrases were cut before their object: they name no work (EXP-030)
        core.append("statement_is_a_fragment")
    if not names_work:
        # a verb that only says "do it" on a noun that names a thing, not an activity
        # ("Perform test plans"): a whole phrase, but no work (EXP-040, structure repair)
        core.append("statement_names_no_work")
    if too_general and cfg.hold_back_general_duties:
        # a whole statement that names work, but work too general to teach or assess as
        # one competency (competency.formulate.too_general); see ContractConfig
        core.append(GENERAL_DUTY_BLOCKER)
    if grounding_passed is None:
        check = f"lexical>={cfg.min_grounding:.2f}"
        if grounding < cfg.min_grounding:
            core.append(f"grounding<{cfg.min_grounding:.2f}")
    else:
        check = "generator_evidence_filter"
        if not grounding_passed:
            core.append("statement_evidence_filter_failed")
    if okupasi_mapped is None:
        core.append("okupasi_mapping_not_run")
    elif not okupasi_mapped and cfg.okupasi_needed_for_the_working_list:
        core.append(UNMAPPED)
    readiness = list(core)
    if okupasi_mapped is False and UNMAPPED not in readiness:
        readiness.append(UNMAPPED)
    if not facts.corpus_valid_for_indonesian_claim:
        readiness.append("corpus_not_yet_valid_for_indonesian_claim")
    if not facts.expert_review_passed:
        readiness.append("expert_review_not_completed")
    if not facts.stability_validated:
        readiness.append("stability_not_validated")
    if core:
        status = STATUS_EXPLORATORY
    elif cfg.candidate_needs_a_valid_corpus and not facts.corpus_valid_for_indonesian_claim:
        status = STATUS_AWAITING
    elif readiness:
        status = STATUS_CANDIDATE
    else:
        status = STATUS_READY
    return {"status": status, "blockers": core, "grounding_check": check,
            "blockers_to_formal_review": readiness, "contract_version": cfg.version}
