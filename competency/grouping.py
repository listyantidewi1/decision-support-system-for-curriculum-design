"""Group the evidence by meaning and give every group a validity status.

The grouping itself is the existing clusterer (`clustering.cluster_skills`:
sentence embeddings, HDBSCAN, a cohesion floor). This module puts five-tag
evidence in front of it and reads its clusters back as groups of evidence:

  * SKILL_HARD and KNOWLEDGE go into the technical stream, SKILL_SOFT into the
    soft stream;
  * TOOL_TECHNOLOGY is attached afterwards, by counting which technologies
    share a SENTENCE with a group's evidence. A technology counted this way is
    one the postings name in the same breath as the action — not merely
    somewhere in the same advertisement;
  * the status comes from the existing validity audit and is reported under
    the proposal's six names.

Since grouping-v2 (EXP-038; the researcher's decisions of 2026-11-22) the
groups the clusterer returns are checked for the WORK their phrases name, in
three steps, each behind its own switch of `GroupingConfig` (off = grouping-v1):

  the work of a phrase (`WorkReader`). The head of the phrase's object, after
      leaving out its verb, tool names, quality words, vague words and general
      nouns: "develop scalable backend services" -> backend. A verb that names
      specific work with a general object, or none, names that work, also when
      it is written as a noun made from it ("troubleshoot issues", "Kubernetes
      troubleshooting" -> troubleshoot). A tool named alone takes the AREA of the tool,
      the object the corpus most often asks for in the same sentences as that
      tool ("Golang development" -> backend). Otherwise the general noun
      ("develop applications" -> application) or the work a noun made from a
      verb names ("programming" -> program). A noun phrase with an Indonesian
      word is read head-first and its head in English ("dokumentasi teknis" ->
      documentation); one without is read head-last, whatever the language of
      its verb ("membangun REST API" -> api, as "build REST APIs").
  catch-all check (`catch_all_audit`). A family is a catch-all when its most
      common work is named by fewer than `catch_all_max_share` of its
      postings, or is only a general noun named by fewer than
      `catch_all_general_min_share` of them: it is held together by a shared
      verb, suffix, general word or quality words, not by one work. The audit
      gives it "perlu_dipecah" instead of "sahih". The other way round
      (`one_work_overrides_size`): a family the earlier audit sends to
      "perlu_dipecah" only for its size (its number of phrases, or the number
      of domain word lists they hit) whose one SPECIFIC work is named by at
      least `one_work_min_share` of its postings is one work and stays "sahih".
  split (`split_catch_alls`, needs the catch-all check). A catch-all is cut by
      the specific work its phrases name: every work with at least
      `split_min_part_postings` postings becomes a group of its own; what is
      left (with every phrase that names only general words) stays in the
      family as its remainder, which keeps "perlu_dipecah" (or a stronger
      verdict of the audit, such as out of domain).
  same-work merge (`merge_same_work`). Families on a shared cognitive level
      whose main work is the same, each naming it in at least `merge_min_share`
      of its postings, are one family. The same work: the same object head with
      the same leading modifier (the one a quarter or more of the postings
      write: "test strategy" and "product strategy" are two works), Indonesian
      read in English and tools left out or read as their area; a head that
      stands without a leading modifier joins only families that also write it
      with a verb or a general noun in common ("integrate data" and "deliver
      data solutions" stay apart); a general noun only with the same verb. A
      catch-all or a remainder is never merged.

Everything after the grouping (structure, the level split, demand, posting
groups, persistence weights) is recomputed from the groups returned here, so a
split or a merge changes the counts at their source. Each step records what it
did in the grouping report: counts, ids, shares, rules and settings, never a
phrase, a label or a tool name (those stay in the groups, in `work_profile`).

`clusterer` can be replaced by any function with the same signature; the tests
use a simple one so they need no embedding model.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Sequence

from . import CHAIN_LEXICON, GROUP_STATUS
from .evidence import Evidence

MULTILINGUAL_EMBEDDER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# v2 (2026-11-22, EXP-038): catch-all check, split of catch-alls, same-work merge,
# and the size flag yielding to one work. Every switch off gives v1.
# v2.1 (2026-11-22, the review of v2): a merge needs the same leading modifier and, for a
# head without one, a verb or general noun in common with the family it joins (a star,
# never a chain); the size flag yields only to a specific work named by half the postings;
# a remainder keeps a stronger verdict; the split needs the catch-all check; bilingual
# reading fixes; a specific verb written as a noun names its work; "framework" is a
# container noun; manner words are not objects; no phrase, label or tool in the report.
GROUPING_VERSION = "grouping-v2.4"
# v2.5 (2026-12-12, EXP-073) = v2.4 with the steady first stage (`steady_first_stage`): no
# family is cut by a count. It is a switch, off by default: a run names v2.5 only when the
# switch is on, and every run up to v20 stays reproducible as v2.4.
GROUPING_VERSION_STEADY = "grouping-v2.5"
# v2.6 (2026-12-13, EXP-075) = v2.5 with the two work rules (`attach_rare_by_work`,
# `verbs_of_one_process_are_one_word`). Switches too, off by default.
GROUPING_VERSION_WORK = "grouping-v2.6"
# the switches added after grouping-v2.4; reported by every run as `later_switches`.
# `rare_phrase_joins_its_line` (2026-12-13, EXP-077) is the stricter form of
# `attach_rare_by_work`; it has no version number of its own: a run that uses it is named
# by its switches ("...+rare-joins-its-line")
LATER_SWITCHES = ("steady_first_stage", "attach_rare_by_work",
                  "verbs_of_one_process_are_one_word", "rare_phrase_joins_its_line")
# the three switches that together are grouping-v2.6
_V26_SWITCHES = ("steady_first_stage", "attach_rare_by_work",
                 "verbs_of_one_process_are_one_word")
GROUPING_V1 = "grouping-v1"           # what runs, and is reported, with every switch off


@dataclass(frozen=True)
class GroupingConfig:
    # The corpus mixes Indonesian and English, so the multilingual model, not
    # the clusterer's English default.
    embedder_model: str = MULTILINGUAL_EMBEDDER
    # 1, not the clusterer's own default of 2. That default was made for short
    # skill terms. Five-tag action phrases are long and mostly unique: in the
    # first run 5,111 distinct phrases shrank to 360 under "seen in >= 2
    # postings", and two thirds of the evidence never reached the clusterer.
    # Rarity is judged per GROUP instead (the audit's low-frequency status and
    # the contract's min_postings).
    min_postings_per_phrase: int = 1
    # Which tags a competency is BUILT from. The researcher's decision of
    # 2026-11-19: competencies come from hard skills. Everything else describes
    # a competency: the tools used for it, the knowledge behind it, the soft
    # skills and work behaviours expected of the person who has it.
    competency_tags: tuple[str, ...] = ("SH",)
    # Families whose centres point nearly the same way are one family. The
    # clusterer separates phrases by their wording, so "REST API development",
    # "integrating REST APIs" and "design and implement RESTful APIs" came out
    # as three families (clustering check of 2026-11-20: 119 pairs of families
    # at cosine >= 0.90). None = no merging. Complete linkage: EVERY pair in a
    # merged family is at least this close.
    merge_threshold: float | None = None
    merge_top_phrases: int = 12
    max_profile_items: int = 8            # soft skills / work behaviours listed per competency
    min_profile_postings: int = 2
    # Two-stage grouping, for a corpus too large to cluster every phrase.
    # Stage 1 clusters only the phrases seen in at least `core_min_postings`
    # postings: they define the themes. Stage 2 attaches each rarer phrase to
    # the nearest theme when it is close enough, and otherwise leaves it out.
    # 1 = one stage, every phrase clustered (fine up to a few thousand postings).
    core_min_postings: int = 1
    # floor of the cosine to a group's centre; the working threshold per group
    # is max(this, sqrt(cohesion of the group)). A starting value.
    attach_threshold: float = 0.75
    cohesion_threshold: float = 0.55
    max_technologies: int = 8
    min_technology_postings: int = 2      # a technology must co-occur in this many postings
    max_samples: int = 5
    # ---- grouping-v2 (EXP-038). Every switch off = grouping-v1.
    # A family is a CATCH-ALL when its most common work is named by fewer than
    # `catch_all_max_share` of its postings (a starting value; EXP-038 case 1: "Develop
    # applications", 657 postings, its most common work 9%), or when that most common
    # work is only a general noun ("development", "solutions") named by fewer than
    # `catch_all_general_min_share` of them: a general noun names no work, so it is the
    # family's work only when most of its postings say it (run v9: "development" in 35% of
    # a family's postings, "full-stack" in 21%: a family held by a word). Families with
    # fewer postings than `catch_all_min_postings` are not judged: their share is too
    # noisy. The shares are of the postings with a hard-skill phrase in the family.
    # v2.4 (EXP-043): the bar is a majority, the same as `one_work_min_share`. At 0.25 (v2
    # to v2.3) a family passed as one work when a quarter of its postings named it: in run
    # v10, 46 families sat between 25% and 50% (a family of every "X programming" named
    # "pair programming" by 34% of its postings; cloud 46% beside infrastructure 20%), and
    # two independent reviewers called 11 and 18 of 38 sampled competencies mixed where
    # the marker had marked 8. 0.25 gives v2.3 back.
    catch_all_audit: bool = True
    catch_all_max_share: float = 0.5
    catch_all_general_min_share: float = 0.5
    catch_all_min_postings: int = 20
    # The earlier audit says "perlu_dipecah" for a family of 35 or more distinct core
    # phrases, or whose phrases hit 4 or more of its domain word lists. A family whose one
    # SPECIFIC work (an object, a work named by its verb, a tool's area: not a general
    # noun) is named by at least `one_work_min_share` of its postings, the bar of a
    # same-work merge, is ONE work however many ways the postings word it (run v9: CI/CD
    # pipelines 78%, troubleshooting 76%, REST APIs 83% were left out by the size flag
    # alone; a family grown by a same-work merge would be). The review of v2: "not a
    # catch-all" (25%) is too weak a proof of one work; a general noun names no work.
    one_work_overrides_size: bool = True
    one_work_min_share: float = 0.5
    # A catch-all is cut by the work its phrases name; each SPECIFIC work (an object, a
    # work named by its verb, the area of a tool) named in at least
    # `split_min_part_postings` postings from at least `split_min_part_posting_groups`
    # employers or templates (one template repeated is one voice) becomes a group of its
    # own; the rest, including every phrase that names only general words, stays as the
    # remainder.
    split_catch_alls: bool = True
    split_min_part_postings: int = 10
    split_min_part_posting_groups: int = 3
    # Families with the same main work are one family, when each names that work in at
    # least `merge_min_share` of its postings and both ask for one cognitive level in at
    # least `merge_min_level_share` of their postings that use a verb (the same floor as
    # the "highest level asked for" of competency.structure). The work of an object is
    # its head with its LEADING MODIFIER, the modifier written in at least
    # `merge_word_min_share` of the postings that name the head ("test strategy" and
    # "product strategy" are two works; review of v2: at the old bar of one half,
    # "test strategy" at 43% was read as "strategy" and merged with product strategy).
    # A head written without a leading modifier names a work only with what is written
    # beside it: such families join only when they share a verb or a general noun that
    # at least `merge_word_min_share` of the postings of each write with the head
    # ("integrate data" and "deliver data solutions" stay apart; "develop backend
    # services" and "build backend services" join through "service").
    # `merge_general_objects`: also when that work is a general noun said with the same
    # verb, the verb more than half of its postings use ("develop applications" in
    # English and Indonesian); a general noun alone never makes two families one work
    # ("design solutions" and "deliver solutions" stay apart). Off = only specific works.
    merge_same_work: bool = True
    merge_min_share: float = 0.5
    merge_min_level_share: float = 0.2
    merge_word_min_share: float = 0.25
    merge_general_objects: bool = True
    # The area of a tool named alone ("Golang development"): "corpus" = the object the
    # corpus most often asks for in the same sentences as the tool, when at least
    # `tool_area_min_postings` postings and `tool_area_min_share` of the tool's
    # postings with such an object say so; "onet" = its O*NET commodity category
    # (ONET_DERIVATION.tsv of the chain's lexicon, `competency.CHAIN_LEXICON`); "none" = no area.
    tool_area_source: str = "corpus"
    tool_area_min_postings: int = 5
    tool_area_min_share: float = 0.2
    # a TOOL_TECHNOLOGY term seen in at least this many postings is a tool name that
    # is left out of a phrase's object
    tool_min_postings: int = 2
    # A phrase that names only a general noun ("application development") takes the area
    # the tools named around it point to: "develop mobile applications" when its sentence,
    # or failing that its posting, names Android and Kotlin (the researcher, 2026-11-22:
    # general duties must not stay general; "if the tools suggest mobile or web, they
    # should be rewritten or grouped into develop mobile application or develop web
    # application"). The area is the one MOST of those tools point to (more than half of
    # the tools that have an area; `tool_area_source`), and only when the corpus itself
    # writes that area in front of that noun ("mobile applications") in at least
    # `context_area_min_compound_postings` postings. A family whose work is a general noun
    # is then cut by area like a catch-all; what no tool places stays the general family.
    # `tool_area_context`: "sentence" = only tools of the same sentence (the default);
    # "posting" = when the sentence names no tool with an area, the tools of the whole
    # posting, at least `context_area_min_posting_tools` of them. The independent review of
    # v2.2 (EXP-041) measured the two on the phrases that write their area themselves: the
    # tools of the sentence agree with the phrase in 70% (87% counting web with frontend
    # and backend with api), the tools of other sentences in 51%: the posting is not the
    # default. Only a noun that names a kind of artefact takes an area (`AREA_TAKING_NOUNS`:
    # an application, a system, a service), never experience, performance or support.
    general_work_takes_tool_area: bool = True
    tool_area_context: str = "sentence"
    context_area_min_compound_postings: int = 5
    context_area_min_posting_tools: int = 2
    # ---- the first stage (EXP-073, after the stability check EXP-072).
    # The density clustering leaves about half of the frequent phrases over. Until now a
    # recovery pass put that whole leftover pool into one cluster and an oversize split cut
    # it into pieces by a COUNT (pool size / 25). EXP-072 located the instability of the
    # list there: leaving 10 of 3,975 frequent phrases out moved a fifth of the working
    # list, because that cut moves whenever the pool changes, the centres of its pieces
    # move with it, and the rare phrases are attached to those centres.
    # True = no cut by a count anywhere in the first stage: each leftover phrase is a family
    # of its own, and a density-found family is not cut by its size either. What belongs
    # together is then decided by rules that read one family at a time: the merge of
    # similar centres, the attaching of rare phrases, the split and the merge by the WORK
    # the phrases name. False = the first stage as it was (runs up to v20).
    steady_first_stage: bool = False
    # ---- two rules that read the WORK a phrase names instead of its embedding (EXP-075,
    # the researcher's "yes" of 2026-12-13 to the follow-up of EXP-073). The steady first
    # stage gave purer families but fewer rare phrases joined one (5,762 units against
    # 30,912) and one work stood as several lines more often.
    # `attach_rare_by_work`: a hard-skill phrase that is in no family joins the family
    # whose main work it names itself (the same reading the split and the merge use), on a
    # cognitive level that family asks for; where the family's work has a leading modifier
    # the phrase must write that modifier, and where it has none the phrase must use a verb
    # the family's postings write with the work (the bar of the same-work merge). It reads
    # one phrase and one family at a time, so no other phrase changes where it goes.
    # `verbs_of_one_process_are_one_word`: where the same-work merge asks two families of
    # an object without a leading modifier for a verb in common, two verbs that the verb
    # table reads as the same cognitive process on the same level count as one ("develop
    # APIs" and "build APIs" are both create / producing; "design APIs" is create /
    # planning and stays apart). The table is `competency/verbs/bloom_verbs_v2.tsv`.
    attach_rare_by_work: bool = False
    verbs_of_one_process_are_one_word: bool = False
    # `rare_phrase_joins_its_line` (EXP-077): the stricter form of `attach_rare_by_work`,
    # built after two blind readers found that about three in ten phrases joined by that
    # rule did not name the work of their line. A hard-skill phrase that is in no family
    # joins a LINE (the part of a family on one cognitive level, with its rule statement)
    # only when it names the family's work AND writes the statement's verb on that level
    # AND every word of the statement's object; it then counts on the lines it matched
    # only, and a join that would change a statement is undone. It runs after the families
    # are cut into lines (`competency.structure.join_rare_to_lines`), not in this module,
    # and cannot be on together with `attach_rare_by_work`.
    rare_phrase_joins_its_line: bool = False
    version: str = GROUPING_VERSION


@dataclass
class Group:
    group_id: str
    stream: str                           # technical | soft
    label: str
    top_terms: list[str]
    members: list[dict]                   # {text, tag, n_evidence, n_postings}
    evidence_ids: list[str]
    n_evidence: int
    n_postings: int
    share_of_postings: float
    # Postings that share an employer or a template are one "posting group"
    # (the leakage groups of the gold-standard splitter). One employer posting
    # the same advertisement 36 times is 36 postings and 1 group; a demand
    # count that ignores this measures how often an employer advertises.
    n_posting_groups: int
    cohesion: float
    tag_counts: dict[str, int]
    # named in the SAME SENTENCE as the group's phrases
    technologies: list[dict] = field(default_factory=list)      # {text, n_postings}
    knowledge_context: list[dict] = field(default_factory=list)
    # asked for in the SAME POSTINGS: {text, n_postings, share, lift}. `share` is
    # the part of this group's postings that also ask for it; `lift` is that
    # share divided by its share over all postings (above 1 = asked for more
    # often with this competency than in general).
    soft_skills: list[dict] = field(default_factory=list)
    work_behaviours: list[dict] = field(default_factory=list)
    knowledge: list[dict] = field(default_factory=list)
    # set by competency.structure: the verbs the postings use for this work and
    # the knowledge those verbs act on (read from inside the phrases)
    verbs: list[dict] = field(default_factory=list)
    knowledge_objects: list[dict] = field(default_factory=list)
    cognitive: dict = field(default_factory=dict)       # the level the postings' verbs ask for
    # set by competency.structure.split_by_level: a group is split into one part
    # per cognitive level; each part is a competency of its own
    family_id: str = ""                   # the group this part was split from
    merged_from: list[str] = field(default_factory=list)   # families merged into this one
    level: str | None = None              # the cognitive level of this part
    status: str = ""
    status_code: str = ""
    status_flags: list[str] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)
    # grouping-v2: the work the group's phrases name (`WorkReader.profile`): its main
    # work and the share of postings naming it, its level, what holds it together,
    # and whether it is a catch-all
    work_profile: dict = field(default_factory=dict)
    split_from: str = ""                  # the catch-all this group was cut from
    split_into: list[str] = field(default_factory=list)    # set on what is left of a split
    # grouping-v2.2: a part whose phrases name only a general noun and whose area was read
    # from the tools around them ("mobile"): the statement writes the area with the noun
    tool_area: str = ""
    # what is left of a general-noun family after its area parts were cut: still the one
    # general work, not a catch-all's remainder
    divided_by_tool_area: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class _Skill:
    """What the clusterer reads from a skill item (it is duck-typed)."""

    def __init__(self, e: Evidence, kind: str):
        self.text, self.sentence_text, self.source = e.text, e.sentence_text, e.source
        self.sentence_id = e.sentence_id.replace("#", "_")     # "<posting>_<n>": its job-id rule
        self.type = SimpleNamespace(value=kind)                # "hard" | "soft"
        self.evidence_id = e.evidence_id
        self.key, self.posting_id = e.key, e.posting_id
        self.stream = "soft" if kind == "soft" else "technical"


class _Knowledge:
    """A knowledge item is recognised by the ABSENCE of a `type` attribute."""

    def __init__(self, e: Evidence):
        self.text, self.sentence_text, self.source = e.text, e.sentence_text, e.source
        self.sentence_id = e.sentence_id.replace("#", "_")
        self.evidence_id = e.evidence_id
        self.key, self.posting_id, self.stream = e.key, e.posting_id, "technical"


def _default_clusterer(items, cfg: GroupingConfig):
    from clustering import ClusteringConfig, cluster_skills
    ccfg = ClusteringConfig(embedder_model=cfg.embedder_model,
                            min_global_frequency=cfg.min_postings_per_phrase,
                            cohesion_threshold=cfg.cohesion_threshold)
    if cfg.steady_first_stage:
        ccfg.leftover_as_single_families = True
        ccfg.enable_oversize_split = False
    clusters, report = cluster_skills(items, ccfg)
    methods = Counter(str(getattr(c, "method", "")) for c in clusters)
    return clusters, {"first_stage": {"steady": bool(cfg.steady_first_stage),
                                      "n_families_by_method": dict(sorted(methods.items()))},
                      "n_items_input": report.n_items_input,
                      "n_items_canonical": report.n_items_canonical,
                      "n_items_after_frequency_filter": report.n_items_after_frequency_filter,
                      "n_items_ungrouped": report.n_items_ungrouped,
                      "n_clusters_dropped_low_cohesion": report.n_clusters_dropped_low_cohesion,
                      "runtime_seconds": report.runtime_seconds}


def _default_embed(texts: list[str], cfg: GroupingConfig):
    """Embeddings of phrases, made the way the clusterer makes them (same
    model, same prefix, unit length), so a phrase can be compared with the
    centre of a cluster."""
    from clustering import ClusteringConfig
    from clustering.skill_clusterer import _get_embedder
    prefix = ClusteringConfig().template_prefix
    return _get_embedder(cfg.embedder_model).encode(
        [prefix + t for t in texts], normalize_embeddings=True, convert_to_numpy=True,
        batch_size=256, show_progress_bar=False)


def own_cohesion(competencies: Sequence[dict], embed, max_phrases: int = 50) -> dict:
    """The mean pairwise cosine of each competency's OWN hard-skill phrases (its
    `max_phrases` most frequent ones), written as `evidence.cohesion_own`; None for a
    competency with one phrase. `evidence.cohesion` is the figure of the family's
    first-stage cluster and is not measured again after rare phrases join or a family is cut
    by level. Descriptive: no status, gate or order reads it (the draft score of
    `competency.priority` does, beside an order). `embed(texts)` gives unit vectors."""
    import numpy as np
    phrases = [[m["text"] for m in c["evidence"]["members"][:max_phrases]] for c in competencies]
    texts = sorted({t for p in phrases for t in p})
    at = {t: i for i, t in enumerate(texts)}
    vecs = np.asarray(embed(texts), dtype=np.float32) if texts else None
    n = 0
    for c, p in zip(competencies, phrases):
        own = sorted(set(p))
        value = None
        if len(own) > 1:
            v = vecs[[at[t] for t in own]]
            s = v.sum(axis=0)
            value = round(float((s @ s - (v * v).sum()) / (len(own) * (len(own) - 1))), 4)
            n += 1
        c["evidence"]["cohesion_own"] = value
    return {"basis": "mean pairwise cosine of the competency's own phrases",
            "max_phrases": max_phrases, "n_phrases_embedded": len(texts),
            "n_competencies_measured": n, "n_with_one_phrase": len(competencies) - n,
            "note": "evidence.cohesion is the family's first-stage figure, not the "
                    "competency's own"}


def attach_tail(clusters, tail_items, cfg: GroupingConfig, embed=None) -> dict:
    """Stage 2: add each rare phrase to the nearest cluster of its own stream
    when the cosine to that cluster's centre reaches `attach_threshold`.
    Clusters are changed in place (their `items` grow); their centre and
    cohesion are those of stage 1 and are not recomputed."""
    import numpy as np
    by_key: dict[tuple[str, str], list] = defaultdict(list)
    for it in tail_items:
        by_key[(it.stream, it.key)].append(it)
    report = {"n_tail_phrases": len(by_key), "n_tail_evidence": len(tail_items),
              "n_phrases_attached": 0, "n_evidence_attached": 0,
              "attach_threshold": cfg.attach_threshold}
    for stream in ("technical", "soft"):
        cs = [c for c in clusters
              if ("soft" if getattr(c, "stream", "") == "soft_skill" else "technical") == stream
              and getattr(c, "centroid_embedding", None) is not None]
        keys = [k for k in by_key if k[0] == stream]
        if not cs or not keys:
            continue
        centres = np.array([np.asarray(c.centroid_embedding, dtype=np.float32) for c in cs])
        norms = np.linalg.norm(centres, axis=1, keepdims=True)
        centres = centres / np.where(norms > 0, norms, 1.0)
        vecs = (embed or (lambda t: _default_embed(t, cfg)))([by_key[k][0].text for k in keys])
        sims = np.asarray(vecs, dtype=np.float32) @ centres.T
        # A phrase joins a group only if it is at least as close to the centre
        # as the group's own members typically are. For unit vectors the mean
        # cosine of members to their centre is about sqrt(cohesion), cohesion
        # being the mean pairwise cosine. `attach_threshold` is the floor.
        # (First whole-pool attempt, EXP-026: a flat 0.75 attached 94% of all
        # rare phrases, because the shared embedding prefix inflates cosines.)
        need = np.array([max(cfg.attach_threshold,
                             float(max(0.0, getattr(c, "cohesion_score", 0.0))) ** 0.5)
                         for c in cs], dtype=np.float32)
        sims = np.where(sims >= need[None, :], sims, -1.0)
        best = sims.argmax(axis=1)
        for row, k in enumerate(keys):
            if float(sims[row, best[row]]) >= 0.0:
                for it in by_key[k]:
                    it.attached = True               # a variant added in stage 2
                cs[int(best[row])].items.extend(by_key[k])
                report["n_phrases_attached"] += 1
                report["n_evidence_attached"] += len(by_key[k])
    return report


def merge_similar(clusters, cfg: GroupingConfig, embed=None) -> tuple[list, dict]:
    """Stage 1b: merge clusters whose centres are nearly the same direction.

    The centre of a cluster is the posting-weighted mean of the embeddings of
    its `merge_top_phrases` most frequent phrases (the shared sentence embedder,
    without the clusterer's prompt prefix, which inflates every cosine). The
    largest cluster of a merged set keeps its id and receives the others'
    phrases. Its cohesion (mean pairwise cosine of its phrases) is recomputed
    from the parts: pairs inside a part keep that part's cohesion; a pair
    across two parts is about the cosine of the two centres times the square
    root of the product of their cohesions."""
    import numpy as np
    report = {"merge_threshold": cfg.merge_threshold, "n_families_before": len(clusters),
              "n_merged_sets": 0, "n_families_merged_away": 0}
    if cfg.merge_threshold is None or len(clusters) < 2:
        report["n_families_after"] = len(clusters)
        return list(clusters), report
    from sklearn.cluster import AgglomerativeClustering
    if embed is None:
        from .mapping import shared_embedder
        model = shared_embedder()

        def embed(texts):
            return model.encode(texts, batch_size=128, show_progress_bar=False,
                                normalize_embeddings=True)
    out = []
    for stream in ("technical", "soft"):
        cs = [c for c in clusters
              if ("soft" if getattr(c, "stream", "") == "soft_skill" else "technical") == stream]
        if len(cs) < 2:
            out.extend(cs)
            continue
        texts, owner, weight = [], [], []
        for i, c in enumerate(cs):
            posts: dict[str, set] = defaultdict(set)
            form: dict[str, str] = {}
            for it in c.items:
                posts[it.key].add(it.posting_id)
                form.setdefault(it.key, it.text)
            for key in sorted(posts, key=lambda k: (-len(posts[k]), k))[:cfg.merge_top_phrases]:
                texts.append(form[key])
                owner.append(i)
                weight.append(len(posts[key]))
        vec = np.asarray(embed(texts), dtype=np.float64)
        owner_a, weight_a = np.asarray(owner), np.asarray(weight, dtype=np.float64)
        cent = np.zeros((len(cs), vec.shape[1]))
        for i in range(len(cs)):
            idx = np.where(owner_a == i)[0]
            c = (vec[idx] * weight_a[idx, None]).sum(0)
            cent[i] = c / (np.linalg.norm(c) or 1.0)
        labels = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage="complete",
            distance_threshold=1.0 - cfg.merge_threshold).fit_predict(cent)
        for lab in sorted(set(labels.tolist())):
            idx = [int(i) for i in np.where(labels == lab)[0]]
            if len(idx) == 1:
                out.append(cs[idx[0]])
                continue
            idx.sort(key=lambda i: (-len(cs[i].items), str(cs[i].id)))
            keep = cs[idx[0]]
            n = np.array([len(cs[i].items) for i in idx], dtype=np.float64)
            coh = np.array([max(0.0, float(getattr(cs[i], "cohesion_score", 0.0))) for i in idx])
            total = float((n ** 2 * coh).sum())
            for a in range(len(idx)):
                for b in range(len(idx)):
                    if a != b:
                        total += n[a] * n[b] * float(cent[idx[a]] @ cent[idx[b]]) * float(
                            np.sqrt(coh[a] * coh[b]))
            centres = [getattr(cs[i], "centroid_embedding", None) for i in idx]
            if all(c is not None for c in centres):
                mean = sum(np.asarray(c, dtype=np.float64) * w for c, w in zip(centres, n)) / n.sum()
                keep.centroid_embedding = mean
            for i in idx[1:]:
                keep.items.extend(cs[i].items)
            keep.cohesion_score = total / float(n.sum() ** 2)
            keep.merged_from = [str(cs[i].id) for i in idx[1:]]
            out.append(keep)
            report["n_merged_sets"] += 1
            report["n_families_merged_away"] += len(idx) - 1
    report["n_families_after"] = len(out)
    return out, report


# --------------------------------------------------------------------------------------
# The work a hard-skill phrase names (grouping-v2, EXP-038)
#
# The word lists below are STARTING VALUES written by the developer from the chain's
# own vocabulary (structure.GENERIC_NOUNS, formulate's general and vague words and its
# SPECIFIC_VERBS of EXP-037, the quality words of competency.qualifiers). These lists are
# kept here, not imported from structure or formulate, so that other steps can change
# theirs without changing this one. The reading of a phrase into its verbs and object
# (competency.statement: read_phrase, the verb and noun tables) and the quality words
# (competency.qualifiers.QUALITY_TERMS) ARE imported: their versions, and a hash of the
# lists below, are written in the report (`work_reading.depends_on`).

# nouns that name no specific object of work: a family held together by one of them
# is held by a word, not by a work (structure.GENERIC_NOUNS, EXP-033, plus the words
# EXP-038 found holding catch-alls, and quality nouns: "improve performance" names a
# quality, the object is what has it: "database performance" -> database)
GENERAL_NOUNS_ID = frozenset({
    "aplikasi", "solusi", "sistem", "fitur", "produk", "layanan", "proyek", "proses", "masalah",
    "pekerjaan", "pengembangan", "teknologi", "modul", "komponen", "perangkat", "lunak",
    "kegiatan", "aktivitas", "tugas", "kualitas", "dukungan", "kinerja", "keandalan",
    "skalabilitas", "efisiensi"})
GENERAL_NOUNS = frozenset({
    "application", "applications", "app", "apps", "solution", "solutions", "system", "systems",
    "software", "feature", "features", "product", "products", "service", "services", "project",
    "projects", "process", "processes", "tool", "tools", "platform", "platforms", "issue",
    "issues", "problem", "problems", "task", "tasks", "work", "development", "operations",
    "operation", "initiative", "initiatives", "result", "results", "value", "thing", "things",
    "impact", "quality", "experience", "experiences", "support", "environment", "environments",
    "technology", "technologies", "functionality", "functionalities", "component", "components",
    "program", "programs", "module", "modules", "activity", "activities",
    # a container that names no work, like "platform" and "tool" (review of v2: testing tools
    # were given the area "framework", and "develop frameworks" became a part of its own)
    "framework", "frameworks",
    "performance", "reliability", "scalability", "availability", "stability", "efficiency",
    "usability", "accessibility", "maintainability", "productivity"}) | GENERAL_NOUNS_ID
# determiners, pronouns and modifiers that say nothing about the domain of the work
VAGUE_WORDS_ID = frozenset({
    "baru", "berbagai", "inovatif", "teknis", "kreatif", "strategis", "efektif", "terbaik",
    "tepat", "baik", "utama", "penting", "relevan", "praktis", "optimal", "terintegrasi",
    "komprehensif", "canggih", "tinggi", "cerdas", "para", "seluruh", "semua", "sebuah",
    "suatu", "setiap", "kami", "anda", "tersebut", "ini", "itu", "kita", "mereka", "beberapa",
    "lain", "lainnya", "berkelanjutan", "eksternal"})
_VAGUE_EN = frozenset({
    "the", "a", "an", "our", "your", "their", "its", "his", "her", "my", "all", "any", "some",
    "various", "multiple", "both", "these", "those", "this", "that", "other", "others",
    "another", "new", "existing", "different", "own", "high", "highly", "key", "complex",
    "large", "small", "custom", "modern", "innovative", "technical", "creative", "strategic",
    "effective", "best", "right", "appropriate", "good", "great", "important", "relevant",
    "practical", "optimal", "integrated", "comprehensive", "seamless", "advanced", "smart",
    "overall", "related", "current", "ongoing", "exceptional", "impactful", "meaningful",
    "tangible", "successful", "amazing", "awesome", "detailed", "clear", "concise",
    "hands-on", "professional", "entire", "whole", "critical", "simple", "basic",
    "next-generation", "cutting-edge", "world-class", "state-of-the-art", "full", "more",
    "most", "less", "such", "every", "each", "many", "end-to-end", "it", "them", "they", "you",
    "we", "us", "everything", "something", "anything", "one", "ones", "yourself",
    "themselves", "ourselves", "itself",
    # how, when or where the work is done, not what it is ("RAPID development", "build
    # NEXT", "scale UP"; run v9 made parts of these: EXP-038), and forms of "to be"
    "continuous", "continued", "continual", "rapid", "fast", "faster", "quick", "further",
    "early", "next", "today", "tomorrow", "now", "core", "global", "internal", "external",
    "iterative", "up", "down", "out", "off", "back", "forward", "ahead", "away",
    "is", "are", "be", "been", "being", "was", "were",
    # how the work is done ("AUTOMATED testing" is testing: the review of v2 found the
    # tool Playwright given the area "automated"), and degrees left by "X-level" ("LOW-level
    # software", "TOP-level services": the review of v2)
    "automated", "automatic", "low", "top", "mid", "higher", "lower",
    # how thoroughly ("perform THOROUGH testing", "PROPER documentation" were read as the
    # objects "thorough" and "proper" in run v9)
    "thorough", "proper", "rigorous", "extensive"})
VAGUE_WORDS = _VAGUE_EN | VAGUE_WORDS_ID
# an adverb says how the work is done; it is never the object ("perform the job
# SUCCESSFULLY", "scale GLOBALLY"). English adverbs read by their ending.
_ADVERB_ENDINGS = ("ally", "ully", "ely", "ily", "ously", "ively", "ably", "ibly", "edly",
                   "ingly", "ently", "antly", "ckly", "tly", "rly", "dly", "wly", "ssly")
# The second half of a compound adjective "X-based": X names the area of the work
# ("LLM-powered applications" -> llm, "enterprise-level systems" -> enterprise).
_AREA_SUFFIXES = frozenset({"based", "powered", "driven", "enabled", "oriented", "centric",
                            "focused", "native", "level", "grade", "scale", "ready", "facing",
                            "related", "specific", "first"})
# Indonesian quality words the qualifier list lacks (formulate's Indonesian list)
QUALITY_WORDS_ID = frozenset({"tangguh", "responsif", "andal", "aman", "skalabel", "efisien",
                              "stabil", "cepat", "akurat", "rapi", "berkualitas"})
# verbs that name specific work by themselves: with a general object ("troubleshoot
# issues", "deploy applications") the verb is the work (formulate.SPECIFIC_VERBS, EXP-037)
SPECIFIC_WORK_VERBS = frozenset({
    "debug", "troubleshoot", "monitor", "test", "deploy", "configure", "install", "secure",
    "migrate", "integrate", "automate", "optimize", "refactor"})
# Indonesian verbs in English, for the work they name. The verb table marks each of its
# Indonesian rows as the translation of an English row (basis ID) without naming the row,
# so the names are written here, one for EVERY Indonesian row (review of v2: 58 of 98 had
# none, so "menciptakan aplikasi" and "create applications" were two works). A name that
# is a row of the table sits on the level of the Indonesian row or on one of its other
# levels (tests/test_grouping_split_merge.py checks both).
ID_VERB_EN = {
    "mengingat": "recall", "mengenali": "recognize", "mengidentifikasi": "identify",
    "menyebutkan": "list", "menjelaskan": "explain", "memahami": "understand",
    "menafsirkan": "interpret", "menerjemahkan": "translate", "mengklasifikasikan": "classify",
    "merangkum": "summarize", "menyimpulkan": "conclude", "membandingkan": "compare",
    "mencontohkan": "exemplify", "melaporkan": "report", "mendeskripsikan": "describe",
    "menjabarkan": "describe", "mengelompokkan": "categorize",
    "menerapkan": "implement", "mengimplementasikan": "implement",
    "mengimplementasi": "implement", "mengaplikasikan": "apply", "menggunakan": "use",
    "melakukan": "perform", "melaksanakan": "execute", "menjalankan": "run",
    "mengoperasikan": "operate", "memelihara": "maintain", "merawat": "maintain",
    "menjaga": "maintain", "mempertahankan": "maintain", "mengonfigurasi": "configure",
    "menginstal": "install", "mengelola": "manage", "mengatur": "manage",
    "mendokumentasikan": "document", "mengintegrasikan": "integrate",
    "mengotomatisasi": "automate", "memperbaiki": "fix", "menyelesaikan": "solve",
    "mendukung": "support", "mengamankan": "secure", "menunjukkan": "demonstrate",
    "menangani": "handle", "menyiapkan": "prepare", "mempersiapkan": "prepare",
    "menyajikan": "present", "menindaklanjuti": "follow", "memperbarui": "update",
    "memodifikasi": "modify", "menyelaraskan": "align", "menghimpun": "collect",
    "mengumpulkan": "collect", "memigrasikan": "migrate",
    "menganalisis": "analyze", "menguraikan": "outline", "membedakan": "differentiate",
    "mengorganisasikan": "organize", "menelusuri": "trace", "mendiagnosis": "diagnose",
    "menyelidiki": "investigate", "meneliti": "research", "memilih": "select",
    "memecahkan": "solve",
    "mengevaluasi": "evaluate", "menilai": "assess", "menguji": "test", "memeriksa": "check",
    "memantau": "monitor", "memvalidasi": "validate", "memverifikasi": "verify",
    "meninjau": "review", "menelaah": "review", "mengkaji": "assess",
    "mengoptimalkan": "optimize", "meningkatkan": "improve", "merekomendasikan": "recommend",
    "menentukan": "determine", "menetapkan": "define", "memastikan": "ensure",
    "mendeteksi": "detect", "mengukur": "measure",
    "menciptakan": "create", "mencipta": "create", "membuat": "create", "merancang": "design",
    "mendesain": "design", "membangun": "build", "mengembangkan": "develop", "menulis": "write",
    "menyusun": "compose", "merencanakan": "plan", "menghasilkan": "produce",
    "merumuskan": "formulate", "mendefinisikan": "define", "memprogram": "program",
    "berkomunikasi": "communicate", "berkolaborasi": "collaborate",
    "berkoordinasi": "coordinate", "memimpin": "lead"}
# British spellings, so that a work has one name
_EN_SPELLING = {"optimise": "optimize", "analyse": "analyze", "organise": "organize",
                "visualise": "visualize", "prioritise": "prioritize", "utilise": "utilize",
                "standardise": "standardize", "customise": "customize"}
# Indonesian object heads in English (the statement glossary of competency.formulate read
# backwards, the Indonesian nouns made from a verb of verbs/deverbal_nouns_v1.tsv, and the
# heads most often met in run e0_pool_all_v9)
ID_NOUN_EN = {
    "aplikasi": "application", "solusi": "solution", "sistem": "system", "fitur": "feature",
    "produk": "product", "layanan": "service", "proyek": "project", "proses": "process",
    "masalah": "issue", "pekerjaan": "work", "teknologi": "technology", "modul": "module",
    "komponen": "component", "dokumentasi": "documentation", "dokumen": "document",
    "kode": "code", "kebutuhan": "requirement", "kinerja": "performance",
    "pemrograman": "programming", "pengembangan": "development", "pemeliharaan": "maintenance",
    "perawatan": "maintenance", "purwarupa": "prototype", "rilis": "release", "kueri": "query",
    "laporan": "report", "jaringan": "network", "antarmuka": "interface", "pengguna": "user",
    "keamanan": "security", "infrastruktur": "infrastructure", "pengujian": "testing",
    "seluler": "mobile", "situs": "website", "algoritma": "algorithm", "desain": "design",
    "perancangan": "design", "arsitektur": "architecture", "bisnis": "business",
    "analisis": "analysis", "analisa": "analysis", "integrasi": "integration",
    "pengintegrasian": "integration", "otomatisasi": "automation",
    "konfigurasi": "configuration", "instalasi": "installation", "pengelolaan": "management",
    "evaluasi": "evaluation", "pemantauan": "monitoring", "perencanaan": "planning",
    "penerapan": "implementation", "implementasi": "implementation", "peninjauan": "review",
    "penelaahan": "review", "optimasi": "optimization", "optimalisasi": "optimization",
    "pengoptimalan": "optimization", "pendokumentasian": "documentation",
    "penulisan": "writing", "perbaikan": "fix", "penanganan": "handling", "skrip": "script",
    "fungsi": "function", "halaman": "page", "pembayaran": "payment",
    "transaksi": "transaction", "pelanggan": "customer", "klien": "client", "tim": "team",
    "basis": "database", "basisdata": "database", "kualitas": "quality", "dukungan": "support",
    "pemeriksaan": "inspection", "visualisasi": "visualization", "keuangan": "finance",
    "akuntansi": "accounting", "penjualan": "sales", "pemasaran": "marketing",
    "keandalan": "reliability", "skalabilitas": "scalability", "efisiensi": "efficiency",
    "pembuatan": "creation", "pembangunan": "building", "penyusunan": "composition",
    "pengumpulan": "collection", "pengamanan": "security", "penyelesaian": "resolution",
    "manajemen": "management", "informasi": "information", "pelatihan": "training"}
# words written alike in both languages: they do not make a noun phrase Indonesian
_SHARED_WORDS = frozenset({"data", "web", "mobile", "server", "model", "api", "website",
                           "database", "software", "hardware", "cloud", "backend", "frontend",
                           "dashboard", "program", "desain", "basis"})
# the noun phrase of an object ends at the first of these (as competency.structure reads it).
# Both lists apply to every phrase: neither language uses the other's words inside a noun
# phrase, and a phrase can switch language after its verb ("membangun REST API untuk ...").
_BREAK_EN = frozenset({
    "for", "with", "using", "in", "on", "to", "of", "across", "that", "which", "by", "from",
    "through", "within", "into", "at", "as", "via", "including", "such", "while", "where",
    "when", "based", "per", "like", "so", "under", "over", "before", "after", "during",
    "against", "towards", "toward", "between", "among", "without"})
_BREAK_ID = frozenset({
    "untuk", "dengan", "yang", "di", "pada", "dalam", "serta", "menggunakan", "sesuai", "agar",
    "ke", "dari", "secara", "sebagai", "guna", "terhadap", "oleh", "seperti", "termasuk",
    "melalui", "berdasarkan", "antara", "bagi"})
_BREAK = _BREAK_EN | _BREAK_ID
# "aplikasi berbasis web" is "web-based applications": the word after it names the area
# (it used to end the phrase: review of v2, 30 of 59 such units in run v9 read as "general")
_BASED_ID = "berbasis"
# a closed compound written as two words is one word ("front end" is "frontend"; "end" was
# read as the head of 58 units in run v9: review of v2)
_SPACED_COMPOUNDS = {("front", "end"): "frontend", ("back", "end"): "backend",
                     ("full", "stack"): "fullstack"}
# words that make a noun phrase Indonesian (read head-first); with `ID_NOUN_EN`, the
# Indonesian verbs and the Indonesian nouns of the noun table (`WorkReader._is_id`)
_ID_WORDS = (GENERAL_NOUNS_ID | VAGUE_WORDS_ID | QUALITY_WORDS_ID | _BREAK_ID
             | frozenset(ID_NOUN_EN) | frozenset({_BASED_ID})) - _SHARED_WORDS - _VAGUE_EN
_GLUE = frozenset({"and", "or", "&", "/", "dan", "atau", "and/or", "dan/atau", ",", "+", "-",
                   "–", "—"})
_STRIP = " .;:()[]{}\"'!?*`‘’“”•"
_NOT_PLURAL = frozenset({"series", "species", "news", "analytics", "physics", "mathematics",
                         "logistics", "economics", "kubernetes", "windows", "devops", "mlops",
                         "aiops", "finops", "devsecops", "gitops", "ios", "saas", "paas", "iaas",
                         "faas", "daas", "aws", "gcs", "cms", "dns", "https", "sms"})
# a piece cut from a catch-all names a SPECIFIC work: an object, a work named by its verb,
# or the area of a tool. A general noun names no work: its phrases stay in the remainder.
PART_KINDS = frozenset({"object", "work", "area"})
# The general nouns that name a KIND OF ARTEFACT: only these take the area their tools point
# to ("mobile applications", "backend services"). Experience, performance, quality, support,
# results and the like name no artefact and take none (review of v2.2: "training programs"
# beside a test tool had become "test"). In English; Indonesian heads are read through
# ID_NOUN_EN first.
AREA_TAKING_NOUNS = frozenset({
    "application", "app", "software", "system", "solution", "service", "feature", "product",
    "platform", "website", "module", "component"})
# the earlier audit's statuses a catch-all may be split from
_SPLITTABLE = frozenset({"valid_cluster", "split_required", "mixed_domain"})
# the statuses of families that may be merged by work (after this audit's own changes)
_MERGEABLE = frozenset({"valid_cluster", "weak_low_frequency_theme"})
_LEVELS = ("remember", "understand", "apply", "analyze", "evaluate", "create")
ONET_DERIVATION = (Path(__file__).resolve().parents[1] / "fivetag" / "lexicons" / CHAIN_LEXICON
                   / "ONET_DERIVATION.tsv")


@dataclass(frozen=True, order=True)
class WorkKey:
    """The work a phrase names.

    kind  object   the head of its object ("backend", "documentation" is a work below)
          work     a specific work with no object, or with a general one: the verb, in
                   English ("program" for "programming", "troubleshoot issues")
          general  only a general noun is named ("application")
          area     a tool named alone, read as its O*NET category (tool_area_source "onet")
          tool     a tool named alone that has no area
          none     nothing: a general verb with no object, a cut phrase"""
    kind: str
    value: str

    def label(self) -> str:
        return self.value if self.kind == "object" else f"{self.kind}: {self.value}"


NO_WORK = WorkKey("none", "")


def _norm_word(word: str) -> str:
    """One spelling for a head: lower case, no hyphen, singular ("front-end" and
    "frontend", "APIs" and "API" agree); Indonesian doubling ("fitur-fitur") is one word."""
    w = word.lower().replace("‑", "-")
    if "-" in w:
        halves = w.split("-")
        if len(halves) == 2 and halves[0] == halves[1]:
            w = halves[0]
        elif len(halves) >= 2 and halves[-1] in _AREA_SUFFIXES and halves[0]:
            return _norm_word("-".join(halves[:-1]))     # "LLM-powered" -> llm
    w = w.replace("-", "")
    if (len(w) <= 3 or not w.endswith("s") or w.endswith(("ss", "us", "sis"))
            or w in _NOT_PLURAL):
        return {"app": "application"}.get(w, w)
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "shes", "ches", "xes")):
        w = w[:-2]
    else:
        w = w[:-1]
    return {"app": "application"}.get(w, w)


def _area_word(word: str) -> str:
    """'X-based', 'X-powered', 'X-level' -> 'X': the area the compound adjective names
    (the degree in 'high-level' is then left out as a vague word). Other words unchanged."""
    halves = word.split("-")
    if len(halves) >= 2 and halves[-1] in _AREA_SUFFIXES and halves[0]:
        return "-".join(halves[:-1])
    return word


def _verb_en(verb: str | None) -> str | None:
    if not verb:
        return verb
    v = ID_VERB_EN.get(verb, verb)
    return _EN_SPELLING.get(v, v)


def _sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=sorted).encode("utf-8")).hexdigest()


def word_lists_sha256() -> str:
    """One hash of every word list this step reads phrases with, so a run records which
    lists made its work keys (they are starting values; a changed list is a new hash)."""
    return _sha256({"GENERAL_NOUNS": sorted(GENERAL_NOUNS), "VAGUE_WORDS": sorted(VAGUE_WORDS),
                    "QUALITY_WORDS_ID": sorted(QUALITY_WORDS_ID),
                    "SPECIFIC_WORK_VERBS": sorted(SPECIFIC_WORK_VERBS), "ID_VERB_EN": ID_VERB_EN,
                    "ID_NOUN_EN": ID_NOUN_EN, "EN_SPELLING": _EN_SPELLING,
                    "SHARED_WORDS": sorted(_SHARED_WORDS), "BREAK": sorted(_BREAK),
                    "BASED_ID": _BASED_ID, "SPACED_COMPOUNDS": sorted(
                        " ".join(k) for k in _SPACED_COMPOUNDS),
                    "AREA_SUFFIXES": sorted(_AREA_SUFFIXES), "ADVERB_ENDINGS": list(_ADVERB_ENDINGS),
                    "NOT_PLURAL": sorted(_NOT_PLURAL), "GLUE": sorted(_GLUE)})


def _onet_categories(path: Path = ONET_DERIVATION) -> dict[str, str]:
    """tool name (lower case) -> O*NET commodity category."""
    out: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        cells = line.split("\t")
        if n == 0 or len(cells) < 3:
            continue
        out.setdefault(cells[2].replace(" !cs", "").strip().lower(), cells[1].strip())
    return out


class WorkReader:
    """Reads, once per distinct hard-skill phrase, the work it names (`key`), and for a
    set of evidence units the work they share (`profile`).

    The tool names are the TOOL_TECHNOLOGY terms of the run's own evidence (seen in at
    least `tool_min_postings` postings). The area of a tool comes from the corpus or
    from O*NET (`GroupingConfig.tool_area_source`). `reading` is the rule set of
    `competency.statement` that reads a phrase into its verbs and object: the chain's
    default, or the one the structure step runs with (`statement.LEGACY_READING` for its
    ablation), so both steps read a phrase alike."""

    def __init__(self, evidence: Sequence[Evidence], cfg: GroupingConfig, reading=None):
        from .qualifiers import QUALITY_TERMS
        from .statement import (INDONESIAN_VERBS, LIGHT_VERBS, NOMINALS, READING, VERBS,
                                base_verb, read_phrase)
        self.cfg = cfg
        self.reading = reading or READING
        # (deterministic-v2.4) the work a phrase names is read from its object AS WRITTEN:
        # reading a participation verb as a light verb (`participation_verb_reads_as_light`)
        # changes the phrase's verb and level (structure, statement), not the object the
        # grouping keys on. Read as a light verb, "support incident management" was keyed on
        # "incident" (the words before the activity), left its part and took that part below
        # its minimum size; a family of data analysis merged into one of data development
        # the same way (run v18, EXP-062)
        import dataclasses as _dc
        self._object_reading = (_dc.replace(self.reading, participation_verb_reads_as_light=False)
                                if hasattr(self.reading, "participation_verb_reads_as_light")
                                else self.reading)
        self._read_phrase, self._base_verb = read_phrase, base_verb
        self._nominals, self._verbs = NOMINALS, VERBS
        self._id_verbs, self._light = frozenset(INDONESIAN_VERBS), frozenset(LIGHT_VERBS)
        self._id_nouns = frozenset(n for n, row in NOMINALS.items() if row.get("lang") == "id")
        self._quality = frozenset(QUALITY_TERMS) | QUALITY_WORDS_ID
        self._quality_sha256 = _sha256(sorted(QUALITY_TERMS))
        self._cache: dict[str, tuple] = {}
        postings: dict[str, set] = defaultdict(set)
        for e in evidence:
            if e.tag == "TT":
                postings[e.key].add(e.posting_id)
        self.tools = frozenset(k for k, ps in postings.items()
                               if len(ps) >= cfg.tool_min_postings and len(k) >= 2)
        self._tool_len = min(4, max((len(t.split()) for t in self.tools), default=1))
        self.areas: dict[str, WorkKey] = {}
        self.area_rows: list[dict] = []
        self.area_report: dict = {"source": cfg.tool_area_source, "n_tools": len(self.tools)}
        if cfg.tool_area_source == "corpus":
            self._corpus_areas(evidence)
        elif cfg.tool_area_source == "onet":
            cats = _onet_categories()
            self.areas = {t: WorkKey("area", cats[t]) for t in self.tools if t in cats}
            self.area_report["n_tools_with_an_area"] = len(self.areas)
        elif cfg.tool_area_source not in ("none", "", None):
            raise ValueError(f"tool_area_source must be corpus, onet or none: "
                             f"{cfg.tool_area_source!r}")
        if cfg.tool_area_context not in ("sentence", "posting"):
            raise ValueError(f"tool_area_context must be sentence or posting: "
                             f"{cfg.tool_area_context!r}")
        # grouping-v2.2: the tools around a phrase, and the "<area> <general noun>" compounds
        # the corpus writes inside one phrase ("mobile applications", "aplikasi web")
        self._sentence_tools: dict[str, set] = defaultdict(set)
        self._posting_tools: dict[str, set] = defaultdict(set)
        self._compounds: dict[tuple, set] = defaultdict(set)
        self.context_counts: Counter = Counter()
        self.context_areas: Counter = Counter()      # placements by area, for the report
        self._context_cache: dict[tuple, tuple] = {}
        self._pair_cache: dict[str, list] = {}
        if cfg.general_work_takes_tool_area and self.areas:
            for e in evidence:
                if e.tag == "TT" and e.key in self.areas:
                    self._sentence_tools[e.sentence_id].add(e.key)
                    self._posting_tools[e.posting_id].add(e.key)
            area_words = {k.value for k in self.areas.values() if k.kind == "object"}
            for e in evidence:
                if e.tag == "SH":
                    for pair in self._area_noun_pairs(e.text, area_words):
                        self._compounds[pair].add(e.posting_id)

    # ---- one phrase
    def _is_id(self, word: str) -> bool:
        """An Indonesian word (not one written alike in English): it makes the noun phrase
        it stands in an Indonesian one, read head-first."""
        return any(p not in _SHARED_WORDS and p not in _VAGUE_EN
                   and (p in _ID_WORDS or p in self._id_verbs or p in self._id_nouns)
                   for p in word.split("-") if p)

    def _object_words(self, text: str):
        """(reading, the object is an Indonesian noun phrase, its words). The noun phrase
        ends at the first word that ends a noun phrase in either language; its language is
        that of its OWN words, not of the verb: "membangun REST API" has an Indonesian verb
        and an English noun phrase, read head-last like "build REST APIs" (review of v2)."""
        r = self._read_phrase(text, None, self._object_reading)
        if r.how == "verb":
            obj = r.obj
        elif r.how in ("deverbal", "light+deverbal"):
            obj = r.obj if r.indonesian else (r.obj or r.modifier)
        else:
            obj = r.nominal or text
        words: list[str] = []
        idn = False
        for raw in obj.replace(",", " , ").split():
            w = raw.strip(_STRIP).lower()
            if not w:
                continue
            if w in _BREAK:
                break
            idn = idn or self._is_id(w)
            if w != _BASED_ID:               # "aplikasi berbasis web": web names the area
                words.append(w)
        joined: list[str] = []
        i = 0
        while i < len(words):                # "front end development" is frontend development
            pair = tuple(words[i:i + 2])
            if pair in _SPACED_COMPOUNDS:
                joined.append(_SPACED_COMPOUNDS[pair])
                i += 2
            else:
                joined.append(words[i])
                i += 1
        if r.how == "none" and joined and self._base_verb(joined[0]):
            joined = joined[1:]                  # a verb with nothing after it: "Develop"
        return r, idn, joined

    def _reading(self, text: str) -> tuple:
        """(primary key or None, tools, fallback key, levels, lead verb, general nouns,
        quality words, modifier of the head). The primary key needs no tool area; the
        fallback is used when neither the object nor a tool names the work."""
        got = self._cache.get(text)
        if got is not None:
            return got
        r, idn, words = self._object_words(text)
        # "X-based" names the area X BEFORE tool names are matched ("Android-based apps" are
        # Android apps: review of v2); a quality term written so ("production-ready") stays
        words = [w if w in self._quality else _area_word(w) for w in words]
        tools, rest, i = [], [], 0
        while i < len(words):                    # tool names, the longest first
            hit = next((n for n in range(min(self._tool_len, len(words) - i), 0, -1)
                        if " ".join(words[i:i + n]) in self.tools), 0)
            if hit:
                tools.append(" ".join(words[i:i + hit]))
                i += hit
            else:
                rest.append(words[i])
                i += 1
        while rest and (rest[-1] in _GLUE or rest[-1] in VAGUE_WORDS):
            rest.pop()
        content, general, quality = [], [], []
        i = 0
        while i < len(rest):
            w = rest[i]
            if i + 1 < len(rest) and f"{w} {rest[i + 1]}" in self._quality:
                quality.append(f"{w} {rest[i + 1]}")
                i += 2
                continue
            i += 1
            if w in self._quality:
                quality.append(w)
                continue
            if (w in _GLUE or w in VAGUE_WORDS or w.isdigit()
                    or not any(ch.isalnum() for ch in w)
                    or (len(w) > 4 and w.endswith(_ADVERB_ENDINGS))):
                continue
            if w in self._light or w in self._id_verbs or self._base_verb(w) in self._light:
                continue                         # "melakukan", "perform": not an object
            (general if w in GENERAL_NOUNS else content).append(w)
        verbs = tuple(r.verbs)
        levels = tuple(sorted({self._verbs[v] for v in verbs if v in self._verbs}))
        lead = _verb_en(verbs[0]) if verbs else None
        primary, modifier = None, None
        if content:
            head = content[0] if idn else content[-1]
            head_en = ID_NOUN_EN.get(head, head) if idn else head
            nom = self._nominals.get(head_en, {})
            # a noun made from a verb as the whole object of a verb names that work
            # ("support debugging", "membuat dokumentasi"); before an English noun made
            # from a verb it only says which ("INTEGRATION testing" is testing)
            if (len(content) == 1 and nom.get("lang") == "en" and head_en not in GENERAL_NOUNS
                    and (r.how == "verb" or idn)):
                primary = WorkKey("work", _verb_en(nom["verb"]))
            else:
                primary = WorkKey("object", _norm_word(head_en))
                if len(content) > 1:             # the word that says which: "TEST plans"
                    mod = content[1] if idn else content[-2]
                    modifier = _norm_word(ID_NOUN_EN.get(mod, mod) if idn else mod)
        elif lead in SPECIFIC_WORK_VERBS:
            # "troubleshoot issues"; and the same verb written as a noun made from it, with no
            # object word, names the same work, before a general noun or a tool's area
            # ("application MONITORING" is "MONITOR applications", "Kubernetes TROUBLESHOOTING"
            # is "TROUBLESHOOT Kubernetes": review of v2, 156 units of run v9 read otherwise)
            primary = WorkKey("work", lead)
        if general:
            g = general[0] if idn else general[-1]
            fallback = WorkKey("general", _norm_word(ID_NOUN_EN.get(g, g)))
        elif verbs and r.how != "verb" and r.nominal:
            # a noun made from a verb, standing alone: "programming", "pengujian"
            nw = r.nominal.split()
            noun = (nw[0] if r.indonesian else nw[-1]).strip(_STRIP).lower()
            noun_en = ID_NOUN_EN.get(noun, noun)
            if noun_en in GENERAL_NOUNS or noun in GENERAL_NOUNS:
                fallback = WorkKey("general", _norm_word(noun_en))
            else:
                verb = self._nominals.get(noun_en, {}).get("verb") or verbs[0]
                fallback = WorkKey("work", _verb_en(verb))
        else:
            fallback = NO_WORK                                    # "Develop", "Build reactive"
        got = (primary, tuple(tools), fallback, levels, lead, tuple(general), tuple(quality),
               modifier)
        self._cache[text] = got
        return got

    def _area_noun_pairs(self, text: str, area_words: set) -> list[tuple]:
        """The (area, general noun) pairs a phrase writes as one compound: the area word
        right before the noun in English ("mobile applications"), right after it in
        Indonesian ("aplikasi mobile", "aplikasi berbasis web")."""
        got = self._pair_cache.get(text)
        if got is None:
            _, idn, words = self._object_words(text)
            norm = [_norm_word(ID_NOUN_EN.get(w, w)) for w in words]
            got = []
            for i in range(len(words) - 1):
                area, noun = (norm[i + 1], norm[i]) if idn else (norm[i], norm[i + 1])
                raw = words[i] if idn else words[i + 1]
                if area in area_words and (raw in GENERAL_NOUNS or noun in GENERAL_NOUNS):
                    got.append((area, noun))
            self._pair_cache[text] = got
        return got

    def _context_area(self, tools, noun: str, min_tools: int = 1) -> WorkKey | None:
        """The area most of the tools point to (more than half of those with an area),
        when the corpus writes it as a compound with `noun`, a noun that names a kind of
        artefact."""
        if noun not in AREA_TAKING_NOUNS:
            return None
        votes = Counter(self.areas[t].value for t in tools
                        if t in self.areas and self.areas[t].kind == "object")
        if not votes or sum(votes.values()) < min_tools:
            return None
        area, n = min(votes.items(), key=lambda kv: (-kv[1], kv[0]))
        if n * 2 <= sum(votes.values()):
            return None
        if (len(self._compounds.get((area, noun), ()))
                < self.cfg.context_area_min_compound_postings):
            return None
        return WorkKey("object", area)

    def unit_key(self, e: Evidence) -> WorkKey:
        """The work one evidence unit names: its phrase's (`key`), or, when the phrase
        names only a general noun, the area the tools around it point to."""
        k = self.key(e.text)
        if k.kind != "general" or not self.cfg.general_work_takes_tool_area:
            return k
        ck = (e.sentence_id, k.value)
        if ck not in self._context_cache:
            in_sentence = self._sentence_tools.get(e.sentence_id, ())
            got = self._context_area(in_sentence, k.value)
            scope = "sentence"
            # the posting speaks only where the sentence names no tool with an area: a
            # sentence that names two areas is not overruled by the rest of the posting
            if got is None and not in_sentence and self.cfg.tool_area_context == "posting":
                got = self._context_area(self._posting_tools.get(e.posting_id, ()), k.value,
                                         self.cfg.context_area_min_posting_tools)
                scope = "posting"
            self._context_cache[ck] = (got, scope)
            self.context_counts["general_phrases_in_a_sentence"] += 1
            if got is not None:
                self.context_counts[f"placed_by_{scope}_tools"] += 1
                self.context_areas[got.value] += 1
        got = self._context_cache[ck][0]
        return got if got is not None else k

    def key(self, text: str) -> WorkKey:
        primary, tools, fallback = self._reading(text)[:3]
        if primary is not None:
            return primary
        if tools:                    # a tool named alone: its area, else the tool itself
            area = next((self.areas[t] for t in tools if t in self.areas), None)
            return area if area is not None else WorkKey("tool", tools[0])
        return fallback

    def levels(self, text: str) -> tuple[str, ...]:
        return self._reading(text)[3]

    def _corpus_areas(self, evidence: Sequence[Evidence]) -> None:
        """A tool's area: the object the corpus most often asks for in the same
        sentences as the tool ("develop mobile applications with Kotlin" -> mobile).
        Read from phrases that name an object, so a tool named alone has none."""
        cfg = self.cfg
        objects: dict[str, set] = defaultdict(set)
        for e in evidence:
            if e.tag == "SH":
                primary = self._reading(e.text)[0]
                if primary is not None and primary.kind == "object":
                    objects[e.sentence_id].add(primary.value)
        co: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
        with_object: dict[str, set] = defaultdict(set)
        for e in evidence:
            if e.tag == "TT" and e.key in self.tools and objects.get(e.sentence_id):
                with_object[e.key].add(e.posting_id)
                for o in objects[e.sentence_id]:
                    co[e.key][o].add(e.posting_id)
        rows = []
        for tool, by in co.items():
            obj, ps = min(by.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            share = len(ps) / len(with_object[tool])
            if len(ps) >= cfg.tool_area_min_postings and share >= cfg.tool_area_min_share:
                self.areas[tool] = WorkKey("object", obj)
                rows.append({"tool": tool, "area": obj, "n_postings": len(ps),
                             "share": round(share, 4),
                             "n_postings_with_an_object": len(with_object[tool])})
        rows.sort(key=lambda r: (-r["n_postings_with_an_object"], r["tool"]))
        # the table names tools: it stays here and in each group's work_profile, not in the
        # report, which carries no text from the postings (review of v2)
        self.area_rows = rows
        self.area_report.update(n_tools_with_an_area=len(self.areas),
                                min_postings=cfg.tool_area_min_postings,
                                min_share=cfg.tool_area_min_share)

    # ---- a set of units
    def profile(self, units: Sequence[Evidence], by_unit: bool = False) -> dict:
        """The work the units share: the work named in most postings and its share of
        the postings with a hard-skill phrase among the units; the key a same-work merge
        compares (`compound`): for an object, its head with its LEADING MODIFIER, the
        modifier written in at least `merge_word_min_share` of the postings that name the
        head ("test plan"); for a general noun, the noun with the verb more than half of
        its postings use ("develop application"; None when no verb does: a general noun
        alone is not a work); `said_with`: the verbs and general nouns written with the
        main work in at least `merge_word_min_share` of the postings that name it (what a
        head without a leading modifier is compared by); the levels their verbs ask for
        (share of the postings that use a verb) and the one most postings ask for; the
        next works; what holds the units together (the verb, general noun and quality
        word written in most postings); and the tools named alone that were read as their
        area. `catch_all` is True or False when there are enough postings to judge, None
        otherwise; `catch_all_rule` says which bar it fell below."""
        cfg = self.cfg
        postings: set = set()
        hard_postings: set = set()
        works: dict[WorkKey, set] = defaultdict(set)
        modifiers: dict[WorkKey, dict] = defaultdict(lambda: defaultdict(set))
        verbs_of: dict[WorkKey, dict] = defaultdict(lambda: defaultdict(set))
        generals_of: dict[WorkKey, dict] = defaultdict(lambda: defaultdict(set))
        tools_as: dict[tuple, set] = defaultdict(set)
        levels: dict[str, set] = defaultdict(set)
        glue = {"verb": defaultdict(set), "general_noun": defaultdict(set),
                "quality": defaultdict(set)}
        for e in units:
            postings.add(e.posting_id)
            if e.tag != "SH":
                continue
            hard_postings.add(e.posting_id)
            # the phrase's OWN work: the area a general phrase takes from its tools decides
            # where it is cut to (`split_catch_alls`), never whether its family is a
            # catch-all or what it merges with (review of v2.2: three general families of
            # run v9 fell under the general-noun bar only through their placed units)
            k = self.unit_key(e) if by_unit else self.key(e.text)
            primary, tools, _, lv, lead, general, quality, modifier = self._reading(e.text)
            generals = [_norm_word(ID_NOUN_EN.get(g, g)) for g in general]
            if k.kind != "none":
                works[k].add(e.posting_id)
                if k.kind == "object":
                    modifiers[k][modifier or ""].add(e.posting_id)
                verbs_of[k][lead or ""].add(e.posting_id)
                for g in generals:
                    generals_of[k][g].add(e.posting_id)
                if primary is None:              # a tool named alone, read as its area
                    for t in tools:
                        if self.areas.get(t) == k:
                            tools_as[(t, k.label())].add(e.posting_id)
            for level in lv:
                levels[level].add(e.posting_id)
            if lead:
                glue["verb"][lead].add(e.posting_id)
            for g in generals:
                glue["general_noun"][g].add(e.posting_id)
            for q in quality:
                glue["quality"][q].add(e.posting_id)
        n = len(hard_postings)
        ranked = sorted(works.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        main = ranked[0][0] if ranked else None
        share = round(len(ranked[0][1]) / n, 4) if ranked and n else 0.0
        compound = main.label() if main else None
        leading, leading_share, said_with = None, None, {"verbs": [], "general_nouns": []}
        if main is not None:
            naming = len(ranked[0][1])

            def written(table) -> dict:          # the words of a table at the bar, with shares
                return {w: len(ps) / naming for w, ps in table.items()
                        if w and len(ps) / naming >= cfg.merge_word_min_share - 1e-9}
            said_with = {"verbs": sorted(written(verbs_of[main])),
                         "general_nouns": sorted(written(generals_of[main]))}
            if main.kind == "object":
                mods = written(modifiers[main])
                if mods:                         # the most written; ties by spelling
                    leading = min(mods, key=lambda m: (-mods[m], m))
                    leading_share = round(mods[leading], 4)
                    compound = f"{leading} {main.value}"
            elif main.kind == "general":
                said = {m: ps for m, ps in verbs_of[main].items() if m}
                best = min(said.items(), key=lambda kv: (-len(kv[1]), kv[0])) if said else None
                compound = (f"general: {best[0]} {main.value}"
                            if best is not None and len(best[1]) * 2 > naming else None)
        with_verb = len(set().union(*levels.values())) if levels else 0
        level = max(levels, key=lambda lv: (len(levels[lv]), _LEVELS.index(lv))) if levels else None
        held = {}
        for kind, table in glue.items():
            if table:
                word, ps = min(table.items(), key=lambda kv: (-len(kv[1]), kv[0]))
                held[kind] = {"text": word, "share": round(len(ps) / max(1, n), 4)}
        # judged only with enough postings; a family of hard skills that names no work
        # at all (cut phrases, verbs alone) has a share of 0
        rule = None
        if share < cfg.catch_all_max_share:
            rule = "main_work_share"
        elif (main is not None and main.kind == "general"
              and share < cfg.catch_all_general_min_share):
            rule = "general_noun_share"
        judged = n >= cfg.catch_all_min_postings
        tool_rows = sorted(({"tool": t, "area": a, "n_postings": len(ps)}
                            for (t, a), ps in tools_as.items()),
                           key=lambda r: (-r["n_postings"], r["tool"]))
        return {"main": main.value if main else None, "kind": main.kind if main else None,
                "compound": compound, "leading_modifier": leading,
                "leading_modifier_share": leading_share, "said_with": said_with,
                "share": share, "n_postings": n, "level": level,
                "levels": {lv: round(len(ps) / with_verb, 4) for lv, ps in sorted(
                    levels.items(), key=lambda kv: _LEVELS.index(kv[0]))},
                "works": [{"work": k.label(), "n_postings": len(ps)} for k, ps in ranked[:6]],
                "n_works": len(ranked), "held_by": held,
                "tools_read_as_their_area": tool_rows[:8],
                "catch_all": (rule is not None) if judged else None,
                "catch_all_rule": rule if judged else None}

    def report(self) -> dict:
        """Counts and versions only: the tool -> area table names tools and stays in
        `area_rows` and in each group's work_profile."""
        from .statement import (NOMINALS_VERSION, RULE_METHOD, VERB_TABLE_VERSION,
                                verb_table_sha256)
        by_area = Counter(k.label() for k in self.areas.values())
        return {"n_distinct_phrases_read": len(self._cache),
                # grouping-v2.2: general phrases placed in an area by the tools around them
                "general_work_by_tool_area": {
                    "switch": bool(self.cfg.general_work_takes_tool_area),
                    "context": self.cfg.tool_area_context,
                    "acts": bool(self.cfg.general_work_takes_tool_area and self.areas
                                 and self.cfg.catch_all_audit and self.cfg.split_catch_alls),
                    "min_compound_postings": self.cfg.context_area_min_compound_postings,
                    "min_posting_tools": self.cfg.context_area_min_posting_tools,
                    "nouns_that_take_an_area": sorted(AREA_TAKING_NOUNS),
                    "placements_by_area": dict(sorted(self.context_areas.items(),
                                                      key=lambda kv: (-kv[1], kv[0]))),
                    "n_area_noun_compounds_the_corpus_writes": sum(
                        1 for ps in self._compounds.values()
                        if len(ps) >= self.cfg.context_area_min_compound_postings),
                    **dict(sorted(self.context_counts.items()))},
                "tool_areas": {**self.area_report, "n_tools_by_area": dict(
                    sorted(by_area.items(), key=lambda kv: (-kv[1], kv[0])))},
                # what made the work keys: the phrase reading and the word lists it uses
                "depends_on": {"statement_rule_method": RULE_METHOD,
                               "reading_version": self.reading.version,
                               "verb_table_version": VERB_TABLE_VERSION,
                               "verb_table_sha256": verb_table_sha256(),
                               "nominals_version": NOMINALS_VERSION,
                               "quality_terms_sha256": self._quality_sha256,
                               "word_lists_sha256": word_lists_sha256()}}


def _units(g: Group, by_id: dict[str, Evidence]) -> list[Evidence]:
    return [by_id[i] for i in g.evidence_ids]


def _slug(key: WorkKey) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", key.value.lower()).strip("-")[:32] or "part"
    return s if key.kind == "object" else f"{key.kind}-{s}"


def split_catch_alls(groups: Sequence[Group], by_id: dict[str, Evidence], describer,
                     reader: WorkReader, cfg: GroupingConfig,
                     attached: set | frozenset = frozenset()) -> tuple[list[Group], dict]:
    """Cuts every catch-all by the work its phrases name.

    A catch-all (its `work_profile` says so; the earlier audit called it valid, in
    need of a split or of mixed domains) is cut into one group per SPECIFIC work (an
    object, a work named by its verb, or a tool's area: `PART_KINDS`) named in at least
    `split_min_part_postings` postings from at least `split_min_part_posting_groups`
    employers or templates. A phrase that names only general words, only a tool with no
    area, or no work at all stays with the rest in the family's REMAINDER, which keeps
    the family's id and is marked by `split_into`. A part's id is the family's id and
    its work ("cluster_h0511.web"); `split_from` names the family. A part keeps the
    cohesion of its family: it was not measured again (the audit reads it as not
    measured). The split acts on the catch-alls the catch-all check found: with
    `catch_all_audit` off there are none and nothing is split (review of v2: the split
    used to act on the measure even with the check switched off)."""
    out: list[Group] = []
    rows = []
    totals = Counter()
    area_words = {k.value for k in reader.areas.values() if k.kind == "object"}
    for g in groups:
        prof = g.work_profile or {}
        # grouping-v2.2: a family whose one work is a general noun is cut by the area its
        # tools point to; what no tool places stays the general family
        by_area_only = bool(cfg.general_work_takes_tool_area and prof.get("kind") == "general"
                            and prof.get("catch_all") is False)
        if not (cfg.catch_all_audit and (prof.get("catch_all") or by_area_only)
                and g.stream == "technical" and g.status_code in _SPLITTABLE):
            out.append(g)
            continue
        by_work: dict[WorkKey, list[Evidence]] = defaultdict(list)
        rest: list[Evidence] = []
        for e in _units(g, by_id):
            k = reader.unit_key(e) if e.tag == "SH" else NO_WORK
            # a general-noun family is cut by AREA only (a word some tool points to: mobile,
            # web, backend); any other object its phrases name stays with the family
            part = k.kind in PART_KINDS and (not by_area_only or k.value in area_words)
            (by_work[k] if part else rest).append(e)
        ranked = sorted(by_work.items(),
                        key=lambda kv: (-len({e.posting_id for e in kv[1]}), kv[0]))
        pieces = []
        for k, units in ranked:
            ps = {e.posting_id for e in units}
            voices = {describer.posting_group.get(p, p) for p in ps}
            if (len(ps) >= cfg.split_min_part_postings
                    and len(voices) >= cfg.split_min_part_posting_groups):
                pieces.append((k, units))
            else:
                rest.extend(units)
        row = {"family": g.group_id, "n_postings": g.n_postings,
               "main_work": _work_in_report(prof), "main_share": prof.get("share"),
               "rule": ("general_noun_cut_by_tool_area" if by_area_only
                        else prof.get("catch_all_rule")),
               "held_by": prof.get("held_by"), "parts": []}
        if not pieces:
            row["note"] = (f"no work is named in {cfg.split_min_part_postings} postings of "
                           f"{cfg.split_min_part_posting_groups} employers or templates: not split")
            rows.append(row)
            out.append(g)
            continue
        made, used = [], set()
        for k, units in pieces:
            pid, n = f"{g.group_id}.{_slug(k)}", 2
            while pid in used:
                pid, n = f"{g.group_id}.{_slug(k)}-{n}", n + 1
            used.add(pid)
            d = describer.describe(units, attached)
            top = [m["text"] for m in d["members"][:2]]
            # the area came from the tools when most of the part's phrases name only a
            # general noun: the statement then writes the area with that noun
            hard = [e for e in units if e.tag == "SH"]
            from_tools = sum(1 for e in hard if reader.key(e.text).kind == "general")
            part = Group(group_id=pid, stream=g.stream,
                         label=f"{k.label()}: " + ", ".join(top),
                         top_terms=[k.value] + [m["text"].lower() for m in d["members"][:5]],
                         cohesion=g.cohesion, split_from=g.group_id,
                         tool_area=k.value if hard and from_tools * 2 > len(hard) else "", **d)
            # a part cut by its tools' area IS that area's work: its profile reads the area
            # of each unit (`by_unit`), so it joins the family that names the area itself
            # and not, again, the general family it was cut from
            part.work_profile = reader.profile(units, by_unit=bool(part.tool_area))
            made.append(part)
            row["parts"].append({"group_id": pid, "work": k.label(), "n_postings": part.n_postings,
                                 "n_evidence": part.n_evidence})
            totals["units_in_parts"] += len(units)
        if rest:
            remainder = dataclasses.replace(g, split_into=[p.group_id for p in made],
                                            divided_by_tool_area=by_area_only,
                                            **describer.describe(rest, attached))
            remainder.work_profile = reader.profile(rest)
            out.append(remainder)
            row["remainder"] = {"group_id": g.group_id, "n_postings": remainder.n_postings,
                                "n_evidence": remainder.n_evidence}
            totals["units_in_remainders"] += len(rest)
        else:
            row["remainder"] = None
        out.extend(made)
        rows.append(row)
        totals["parts"] += len(made)
    split_rows = [r for r in rows if r["parts"]]
    report = {"switch": True, "needs_catch_all_audit": True,
              "acted": bool(cfg.catch_all_audit),
              "min_part_postings": cfg.split_min_part_postings,
              "min_part_posting_groups": cfg.split_min_part_posting_groups,
              "n_catch_alls_seen": sum(1 for r in rows
                                       if r["rule"] != "general_noun_cut_by_tool_area"),
              "n_general_noun_families_seen": sum(
                  1 for r in rows if r["rule"] == "general_noun_cut_by_tool_area"),
              "n_general_noun_families_cut_by_tool_area": sum(
                  1 for r in split_rows if r["rule"] == "general_noun_cut_by_tool_area"),
              "n_families_split": len(split_rows),
              "n_parts": totals["parts"], "n_units_moved_to_parts": totals["units_in_parts"],
              "n_units_left_in_remainders": totals["units_in_remainders"],
              "n_catch_alls_without_a_part": sum(
                  1 for r in rows if not r["parts"]
                  and r["rule"] != "general_noun_cut_by_tool_area"),
              # every catch-all seen, split or not (bounded by the number of families);
              # ids, counts and the work words only: the labels are in groups.json
              "families": sorted(rows, key=lambda r: (-r["n_postings"], r["family"]))}
    return out, report


def _work_in_report(prof: dict) -> str | None:
    """The main work of a profile as the report shows it: a tool with no area is shown as
    'tool', never by its name (the report carries no text from the postings)."""
    kind = prof.get("kind")
    if kind is None:
        return None
    return "tool" if kind == "tool" else WorkKey(kind, prof.get("main") or "").label()


def merge_same_work(groups: Sequence[Group], by_id: dict[str, Evidence], describer,
                    reader: WorkReader, cfg: GroupingConfig,
                    attached: set | frozenset = frozenset()) -> tuple[list[Group], dict]:
    """Families that are the same work become one family.

    Same work: the same main work (`work_profile["compound"]`: the object head with
    its leading modifier, tools left out and Indonesian read in English; a specific
    work; a tool's area; or, with `merge_general_objects`, a general noun together with
    the verb most of its postings use, so that a general noun alone never joins two
    families), named in at least `merge_min_share` of each family's postings, and a
    cognitive level both ask for in at least `merge_min_level_share` of their postings
    that use a verb ("develop REST APIs" and "integrate REST APIs" stay two families:
    they share no level). A head written without a leading modifier (and a tool, or a
    tool's O*NET area) says too little by itself (review of v2: "integrate data", "deliver
    data solutions" and "improve data quality" were one family 'data'): such a family
    joins another only when the two share a verb or general noun written with the work in
    at least `merge_word_min_share` of their postings (`said_with`; "develop backend
    services" and "build backend services" share "service"). Families that differ only by the tools they name
    ("develop Android apps", "develop iOS apps": both read as the area 'mobile') or by
    language ("membuat dokumentasi teknis", "create technical documentation") are merged;
    a catch-all or a remainder never is. Each family joins the largest family of its
    work it shares a level (and, for a bare head, a word) with: a star, never a chain. The
    largest family that was not cut from a catch-all
    keeps its id and status; the label is that of the member with the most postings; the
    evidence is the union; `merged_from` names the others. Its cohesion is the mean of
    the cohesions of the members that were measured (not parts of a catch-all), weighted
    by their evidence; pairs across members are not measured. A remainder's
    `split_into` then names the family each of its parts is in."""
    kinds = {"object", "work", "area", "tool"} | (
        {"general"} if cfg.merge_general_objects else set())
    by_work: dict[tuple, list[Group]] = defaultdict(list)
    for g in groups:
        p = g.work_profile or {}
        if (g.stream != "technical" or (g.split_into and not g.divided_by_tool_area)
                or p.get("catch_all")
                or g.status_code not in _MERGEABLE or p.get("kind") not in kinds
                or not p.get("compound")
                or (p.get("share") or 0.0) < cfg.merge_min_share):
            continue
        by_work[(p["kind"], p["compound"])].append(g)

    def asked(g: Group) -> set:
        return {lv for lv, s in ((g.work_profile or {}).get("levels") or {}).items()
                if s >= cfg.merge_min_level_share}

    def said(g: Group) -> set:
        sw = (g.work_profile or {}).get("said_with") or {}
        out = ({("verb", w) for w in sw.get("verbs", ())}
               | {("noun", w) for w in sw.get("general_nouns", ())})
        if cfg.verbs_of_one_process_are_one_word:
            out |= {("process", pr) for pr in map(_verb_process, sw.get("verbs", ())) if pr}
        return out

    def bare(kind: str, g: Group) -> bool:
        return kind in ("object", "area", "tool") and not (g.work_profile or {}).get(
            "leading_modifier")
    # Each family joins the largest family of its work that it shares a level with and,
    # for a head written without a leading modifier, a word written with the work
    # (`said_with`). A star, not a chain: two families are never joined through a third
    # (grouping-v2.1: a word-linked chain could join two families that shared no word, and
    # its members need not have shared a level once the largest family was not among them).
    sets: dict[tuple, tuple[list[Group], list[str]]] = {}
    kept_apart = 0
    for (kind, work), fs in by_work.items():
        stars: list[list[Group]] = []
        for g in sorted(fs, key=lambda g: (bool(g.split_from), -g.n_postings, g.group_id)):
            mine = asked(g)
            on_level = [s for s in stars
                        if (asked(s[0]) & mine) or (not asked(s[0]) and not mine)]
            star = next((s for s in on_level if not bare(kind, s[0]) or said(s[0]) & said(g)),
                        None)
            if star is None:
                if on_level:              # a larger family of its work and level, no word shared
                    kept_apart += 1
                stars.append([g])
            else:
                star.append(g)
        for star in stars:
            if len(star) > 1:
                sets[(kind, work, star[0].group_id)] = (
                    star, sorted(asked(star[0]), key=_LEVELS.index))
    gone: dict[str, str] = {}
    merged: dict[str, Group] = {}
    rows = []
    for (kind, work, _), (fs, levels) in sorted(sets.items()):
        keep, others = fs[0], fs[1:]
        ids = sorted({i for g in fs for i in g.evidence_ids})
        units = [by_id[i] for i in ids]
        # a part of a catch-all carries its family's cohesion, which says nothing of it
        measured = [g for g in fs if not g.split_from] or [keep]
        weight = sum(max(1, g.n_evidence) for g in measured)
        # the label of the member with the most postings (review of v2: a family of 15
        # postings gave its label to 200, 186 of them from a part)
        top = min(fs, key=lambda g: (-g.n_postings, g.group_id))
        new = dataclasses.replace(
            keep, label=top.label, top_terms=list(top.top_terms),
            merged_from=list(keep.merged_from) + [x for g in others
                                                  for x in [g.group_id, *g.merged_from]],
            cohesion=sum(g.cohesion * max(1, g.n_evidence) for g in measured) / weight,
            **describer.describe(units, attached))
        new.work_profile = reader.profile(units)
        # the area stays "from the tools" only when every member's area did
        new.tool_area = keep.tool_area if all(g.tool_area == keep.tool_area for g in fs) else ""
        merged[keep.group_id] = new
        for g in others:
            gone[g.group_id] = keep.group_id
        words = Counter(w for g in fs for w in said(g))
        by_process_only = bare(kind, keep) and any(
            not ({w for w in said(keep) if w[0] != "process"}
                 & {w for w in said(g) if w[0] != "process"}) for g in others)
        rows.append({"kind": kind, "work": "tool" if kind == "tool" else work,
                     "joined_by": ("verbs of one cognitive process" if by_process_only
                                   else "a verb or general noun in common" if bare(kind, keep)
                                   else "the same work"),
                     "words_in_common": sorted(f"{c}: {w}" for (c, w), k in words.items()
                                               if k > 1) if bare(kind, keep) else [],
                     "levels_of_the_kept_family": levels, "kept": keep.group_id,
                     "n_postings_after": new.n_postings,
                     "families": [{"group_id": g.group_id, "n_postings": g.n_postings,
                                   "share": (g.work_profile or {}).get("share"),
                                   "split_from": g.split_from or None} for g in fs]})
    out = []
    for g in groups:
        if g.group_id in gone:
            continue
        g = merged.get(g.group_id, g)
        if g.split_into and any(p in gone for p in g.split_into):
            # a part merged into a family is now in that family (review of v2: 77 dangling)
            g = dataclasses.replace(g, split_into=sorted({gone.get(p, p) for p in g.split_into}))
        out.append(g)
    rows.sort(key=lambda r: (-r["n_postings_after"], r["kept"]))
    general = [r for r in rows if r["kind"] == "general"]
    report = {"switch": True, "min_share": cfg.merge_min_share,
              "min_level_share": cfg.merge_min_level_share,
              "word_min_share": cfg.merge_word_min_share,
              "general_objects": cfg.merge_general_objects,
              "verbs_of_one_process_are_one_word": cfg.verbs_of_one_process_are_one_word,
              "n_sets_joined_by_verbs_of_one_process": sum(
                  1 for r in rows if r["joined_by"] == "verbs of one cognitive process"),
              "n_merged_sets": len(rows),
              "n_merged_sets_by_kind": dict(sorted(Counter(r["kind"] for r in rows).items())),
              "n_families_merged_away": len(gone),
              "n_parts_of_catch_alls_merged_into_a_family": sum(
                  1 for r in rows for f in r["families"][1:] if f["split_from"]),
              # families of a head without a leading modifier that shared a level with
              # others of the same head but no word written with it: left apart
              "n_families_kept_apart_for_no_word_in_common": kept_apart,
              # every merge: on a specific work, and on a general noun with the same verb
              # (the researcher's decision is open on the second: its own block)
              "sets": [r for r in rows if r["kind"] != "general"],
              "general_noun_sets": general,
              "n_postings_in_general_noun_sets": sum(r["n_postings_after"] for r in general)}
    return out, report


def _verb_process(verb: str | None) -> str | None:
    """`level:process` of a verb in the verb table, None when the table gives it no
    cognitive process (a verb without one is compared by its spelling only)."""
    from .statement import VERB_INFO
    row = VERB_INFO.get(verb or "")
    return f"{row['level']}:{row['process']}" if row and row.get("process") else None


_ATTACH_KINDS = ("object", "work", "area")


def attach_by_work(groups: Sequence[Group], by_id: dict[str, Evidence],
                   evidence: Sequence[Evidence], describer, reader: WorkReader,
                   cfg: GroupingConfig, attached: set | frozenset = frozenset()
                   ) -> tuple[list[Group], dict]:
    """A hard-skill phrase that is in no family joins the family of the work it names.

    The phrase's work is read as the split and the merge read it (`WorkReader.unit_key`).
    It joins a family only when all of this holds: the family is technical, valid, not a
    catch-all and not the remainder of one, and names ONE work (the same work, in at least
    `merge_min_share` of its postings); the phrase asks for a cognitive level the family
    asks for (`merge_min_level_share`), or neither uses a verb; where the family's work has
    a leading modifier ("unit test") the phrase writes that modifier; where it has none and
    is an object, the phrase's verb is one the family's postings write with the work
    (`said_with`), or, with `verbs_of_one_process_are_one_word`, a verb of the same
    cognitive process. Among several such families the one with the most postings takes
    it. A phrase that names only a general noun, a tool or nothing joins no family here.

    The rule reads one phrase and one family at a time: which family a phrase joins does
    not depend on any other phrase. The family's own measures (cohesion, centre) are not
    recomputed; its description and work profile are, and its joined phrases are marked
    `attached`. Returns the groups and a report."""
    grouped = {i for g in groups for i in g.evidence_ids}
    loose = [e for e in evidence
             if e.tag == "SH" and e.tag in cfg.competency_tags and e.evidence_id not in grouped]
    families: dict[tuple, list[Group]] = defaultdict(list)
    for g in groups:
        p = g.work_profile or {}
        if (g.stream != "technical" or (g.split_into and not g.divided_by_tool_area)
                or p.get("catch_all") or g.status_code not in _MERGEABLE
                or p.get("kind") not in _ATTACH_KINDS or not p.get("main")
                or (p.get("share") or 0.0) < cfg.merge_min_share):
            continue
        families[(p["kind"], p["main"])].append(g)
    asked = {g.group_id: {lv for lv, s in ((g.work_profile or {}).get("levels") or {}).items()
                          if s >= cfg.merge_min_level_share}
             for fs in families.values() for g in fs}
    verbs = {g.group_id: set(((g.work_profile or {}).get("said_with") or {}).get("verbs", ()))
             for fs in families.values() for g in fs}
    processes = {gid: {pr for pr in map(_verb_process, vs) if pr} for gid, vs in verbs.items()}
    joins: dict[str, list[Evidence]] = defaultdict(list)
    why = Counter()
    for e in loose:
        k = reader.unit_key(e)
        if k.kind not in _ATTACH_KINDS:
            why[f"the phrase names {'no work' if k.kind == 'none' else 'only a ' + k.kind + ('' if k.kind == 'tool' else ' noun')}"] += 1
            continue
        candidates = families.get((k.kind, k.value))
        if not candidates:
            why["no family names that work"] += 1
            continue
        _, _, _, levels, lead, _, _, modifier = reader._reading(e.text)
        fits = []
        for g in candidates:
            mine = set(levels)
            if not ((mine & asked[g.group_id]) or (not mine and not asked[g.group_id])):
                continue
            leading = (g.work_profile or {}).get("leading_modifier")
            if leading:
                if (modifier or "") != leading:
                    continue
            elif k.kind == "object":
                same_verb = bool(lead) and lead in verbs[g.group_id]
                same_process = (cfg.verbs_of_one_process_are_one_word and bool(lead)
                                and _verb_process(lead) in processes[g.group_id])
                if not (same_verb or same_process):
                    continue
            fits.append(g)
        if not fits:
            why["a family names that work, on another level or with another modifier or verb"] += 1
            continue
        best = min(fits, key=lambda g: (-g.n_postings, g.group_id))
        joins[best.group_id].append(e)
        why["joined"] += 1
    joined_ids = {e.evidence_id for es in joins.values() for e in es}
    marks = frozenset(attached) | joined_ids
    out = []
    for g in groups:
        more = joins.get(g.group_id)
        if not more:
            out.append(g)
            continue
        units = _units(g, by_id) + more
        new = dataclasses.replace(g, **describer.describe(units, marks))
        new.work_profile = reader.profile(units)
        out.append(new)
    sizes = sorted((len(es) for es in joins.values()), reverse=True)
    report = {"switch": True, "n_units_in_no_family": len(loose),
              "n_units_joined": len(joined_ids),
              "n_postings_of_joined_units": len({e.posting_id for es in joins.values()
                                                 for e in es}),
              "n_families_that_grew": len(joins),
              "largest_growth_in_units": sizes[:5],
              "n_families_that_name_one_work": sum(len(fs) for fs in families.values()),
              "units_by_outcome": dict(sorted(why.items())),
              "min_share": cfg.merge_min_share, "min_level_share": cfg.merge_min_level_share,
              "verbs_of_one_process_are_one_word": cfg.verbs_of_one_process_are_one_word,
              "joined_evidence_ids": sorted(joined_ids)}
    return out, report


def _audit(groups: list[Group], cfg: GroupingConfig | None = None) -> None:
    from pipeline_scientific_audits import audit_cluster_validity
    # The audit judges a group as the clusterer formed it: its size and cohesion
    # thresholds were set for that. Phrases attached in stage 2 are variants of
    # the group's themes, so they do not count towards "too large to be one
    # group". (First whole-pool run, EXP-026: counting them flagged 697 of 912
    # groups as needing a split.) Their postings still count as demand.
    dicts = []
    for g in groups:
        core = [m for m in g.members if not m.get("attached")] or g.members
        # a part cut from a catch-all was never measured for cohesion: 0 = not measured
        dicts.append({"id": g.group_id, "summary_label": g.label, "top_terms": g.top_terms,
                      "items": [m["text"] for m in core],
                      "cohesion_score": 0.0 if g.split_from else g.cohesion,
                      "n_items": len(core), "n_unique_jobs": g.n_postings})
    with tempfile.TemporaryDirectory() as tmp:
        report = audit_cluster_validity(dicts, Path(tmp))
    by_id = report["cluster_validity_by_id"]
    for g in groups:
        row = by_id.get(g.group_id, {})
        g.status_code = row.get("cluster_validity_status", "")
        g.status_flags = list(row.get("cluster_validity_flags", []))
        if cfg is not None and g.stream == "technical":
            _work_status(g, cfg)
        g.status = GROUP_STATUS.get(g.status_code, g.status_code)


# The earlier audit's flags that only stand in for "more than one work": a family of 35 or
# more distinct phrases, and one whose phrases hit 4 or more of its 10 domain word lists
# (any large family of one work does: "monitor database performance" hits two). When the
# work the phrases name says the family is one work, these yield to it.
_SIZE_FLAGS = frozenset({"large_cluster", "many_domain_families"})


def _work_status(g: Group, cfg: GroupingConfig) -> None:
    """grouping-v2: the catch-all check, what is left of a split, and the size flags
    yielding to one work (EXP-038). Only "sahih" and "perlu_dipecah" change: a stronger
    verdict of the audit (out of domain, a support-process holder, mixed domains, too few
    postings) stands, also for a remainder (review of v2)."""
    prof = g.work_profile or {}
    if g.split_into and g.divided_by_tool_area:
        # its area parts were cut out; what is left is still the one general work
        g.status_flags.append("general_work_divided_by_tool_area")
    elif g.split_into:
        if g.status_code == "valid_cluster":
            g.status_code = "split_required"
        g.status_flags.append("catch_all_remainder")
    elif prof.get("catch_all") and cfg.catch_all_audit:
        if g.status_code == "valid_cluster":
            g.status_code = "split_required"
        g.status_flags.append("catch_all")
    elif (prof.get("catch_all") is False and cfg.one_work_overrides_size
          and prof.get("kind") in PART_KINDS
          and (prof.get("share") or 0.0) >= cfg.one_work_min_share
          and g.status_code == "split_required" and set(g.status_flags) <= _SIZE_FLAGS):
        # one SPECIFIC work named by at least half the postings (review of v2: "not a
        # catch-all" let a family of 43% web plus employer text and two families held by
        # a general noun into review)
        g.status_code = "valid_cluster"
        g.status_flags.append("one_work_despite_size")
    if prof.get("catch_all") is False and prof.get("kind") == "general":
        # its work is a general noun said by most of its postings: one work by the bar
        # of `catch_all_general_min_share`, flagged so the choice stays visible (it is
        # open with the researcher)
        g.status_flags.append("general_noun_work")


class Describer:
    """What a set of evidence units says about itself: its phrases, its postings,
    the tools named in its sentences, and what its postings also ask for.

    Built once from all the evidence; `describe` is then called for a whole
    group and again for each part of it (one part per cognitive level, see
    `competency.structure.split_by_level`), so a part is described by exactly
    the same rules as the group it came from."""

    def __init__(self, evidence: Sequence[Evidence], n_postings: int, cfg: GroupingConfig,
                 posting_group: dict[str, str] | None = None):
        self.cfg, self.n_postings, self.posting_group = cfg, n_postings, posting_group or {}
        self.tech_by_sentence: dict[str, list[Evidence]] = defaultdict(list)
        self.kn_by_sentence: dict[str, list[Evidence]] = defaultdict(list)
        # Knowledge is profiled both ways: `knowledge_context` (same sentence, rare
        # but direct) and `knowledge` (same postings: knowledge is usually asked for
        # on a line of its own, like soft skills).
        self.profile_postings: dict[str, dict[str, set]] = {t: defaultdict(set)
                                                            for t in ("SS", "WB", "KN")}
        self.profile_forms: dict[str, dict[str, Counter]] = {t: defaultdict(Counter)
                                                             for t in ("SS", "WB", "KN")}
        for e in evidence:
            if e.tag == "TT":
                self.tech_by_sentence[e.sentence_id].append(e)
            elif e.tag == "KN":
                self.kn_by_sentence[e.sentence_id].append(e)
            if e.tag in self.profile_postings and e.tag not in cfg.competency_tags:
                self.profile_postings[e.tag][e.key].add(e.posting_id)
                self.profile_forms[e.tag][e.key][e.text] += 1

    def _posting_profile(self, tag: str, postings: set) -> list[dict]:
        """What the postings of a group also ask for, with how typical that is."""
        cfg, rows = self.cfg, []
        for key, ps in self.profile_postings[tag].items():
            both = len(ps & postings)
            if both < cfg.min_profile_postings:
                continue
            share = both / len(postings)
            base = len(ps) / self.n_postings if self.n_postings else 0.0
            forms = self.profile_forms[tag][key]
            rows.append({"text": max(sorted(forms), key=lambda s: forms[s]), "n_postings": both,
                         "share": round(share, 4),
                         "lift": round(share / base, 2) if base > 0 else None})
        rows.sort(key=lambda r: (-r["n_postings"], r["text"]))
        return rows[:cfg.max_profile_items]

    def _context(self, table, sentence_ids: set, ids: set, exclude_members: bool) -> list[dict]:
        cfg, seen = self.cfg, {}
        for sid in sentence_ids:
            for t in table.get(sid, ()):
                if exclude_members and t.evidence_id in ids:
                    continue
                row = seen.setdefault(t.key, {"_postings": set(), "_forms": Counter()})
                row["_postings"].add(t.posting_id)
                row["_forms"][t.text] += 1
        rows = [{"text": max(sorted(r["_forms"]), key=lambda s: r["_forms"][s]),
                 "n_postings": len(r["_postings"])} for r in seen.values()
                if len(r["_postings"]) >= cfg.min_technology_postings]
        return sorted(rows, key=lambda r: (-r["n_postings"], r["text"]))[:cfg.max_technologies]

    def describe(self, ev: Sequence[Evidence], attached_ids: set | frozenset = frozenset()) -> dict:
        """The fields of a `Group` that are counted from its evidence."""
        cfg = self.cfg
        ids = {e.evidence_id for e in ev}
        postings = {e.posting_id for e in ev}
        sentence_ids = {e.sentence_id for e in ev}
        members: dict[tuple[str, str], dict] = {}
        for e in ev:
            m = members.setdefault((e.key, e.tag), {"text": e.text, "tag": e.tag, "n_evidence": 0,
                                                    "_postings": set(), "_forms": Counter(),
                                                    "_attached": True})
            m["_attached"] = m["_attached"] and e.evidence_id in attached_ids
            m["n_evidence"] += 1
            m["_postings"].add(e.posting_id)
            m["_forms"][e.text] += 1
        member_rows = []
        for m in members.values():
            member_rows.append({"text": max(sorted(m["_forms"]), key=lambda s: m["_forms"][s]),
                                "tag": m["tag"], "n_evidence": m["n_evidence"],
                                "n_postings": len(m["_postings"]),
                                "attached": bool(m["_attached"])})
        member_rows.sort(key=lambda r: (r["attached"], -r["n_postings"], -r["n_evidence"],
                                        r["text"]))
        samples, used = [], set()
        for e in sorted(ev, key=lambda e: (e.posting_id, e.sentence_id, e.start)):
            if e.posting_id in used:
                continue
            used.add(e.posting_id)
            samples.append({"evidence_id": e.evidence_id, "text": e.text, "tag": e.tag,
                            "sentence_text": e.sentence_text})
            if len(samples) >= cfg.max_samples:
                break
        return dict(
            members=member_rows, evidence_ids=sorted(ids), n_evidence=len(ev),
            n_postings=len(postings),
            share_of_postings=len(postings) / self.n_postings if self.n_postings else 0.0,
            n_posting_groups=len({self.posting_group.get(p, p) for p in postings}),
            tag_counts=dict(Counter(e.tag for e in ev)),
            technologies=self._context(self.tech_by_sentence, sentence_ids, ids, False),
            knowledge_context=self._context(self.kn_by_sentence, sentence_ids, ids, True),
            soft_skills=self._posting_profile("SS", postings),
            work_behaviours=self._posting_profile("WB", postings),
            knowledge=self._posting_profile("KN", postings), samples=samples)


def _catch_all_report(groups: Sequence[Group], cfg: GroupingConfig) -> dict:
    """What the catch-all check saw, before any split or merge. Ids, counts, shares, the
    rule and the words of the method's own reading; no label (they are in groups.json)."""
    judged = [g for g in groups if g.stream == "technical"
              and (g.work_profile or {}).get("catch_all") is not None]
    flagged = [g for g in judged if g.work_profile["catch_all"]]
    over = [g for g in groups if "one_work_despite_size" in g.status_flags]
    general = [g for g in groups if "general_noun_work" in g.status_flags]

    def row(g):
        p = g.work_profile
        return {"group_id": g.group_id, "n_postings": g.n_postings, "status": g.status,
                "main_work": _work_in_report(p), "kind": p.get("kind"),
                "main_share": p.get("share"), "rule": p.get("catch_all_rule"),
                "level": p.get("level"), "n_works": p.get("n_works"),
                "held_by": p.get("held_by")}

    def by_size(gs):
        return sorted(gs, key=lambda g: (-g.n_postings, g.group_id))
    return {"switch": cfg.catch_all_audit,
            # with the switch off the measure is still taken and shown, but changes nothing
            "acted": bool(cfg.catch_all_audit), "max_share": cfg.catch_all_max_share,
            "general_min_share": cfg.catch_all_general_min_share,
            "min_postings": cfg.catch_all_min_postings, "n_families_judged": len(judged),
            "n_catch_alls": len(flagged),
            "n_catch_alls_by_rule": dict(Counter(g.work_profile.get("catch_all_rule")
                                                 for g in flagged)),
            "n_postings_in_catch_alls": sum(g.n_postings for g in flagged),
            "catch_alls": [row(g) for g in by_size(flagged)],
            "one_work_overrides_size": cfg.one_work_overrides_size,
            "one_work_min_share": cfg.one_work_min_share,
            "n_one_work_despite_size": len(over),
            "n_postings_one_work_despite_size": sum(g.n_postings for g in over),
            "one_work_despite_size": [row(g) for g in by_size(over)],
            # families whose one work is a general noun said by most of their postings
            # (the researcher's decision is open: they are counted, not hidden)
            "n_general_noun_work": len(general),
            "n_postings_in_general_noun_work": sum(g.n_postings for g in general),
            "general_noun_work": [row(g) for g in by_size(general)]}


def _sync_clusters(groups: Sequence[Group], keep_clusters: dict, originals: dict) -> int:
    """The v2 generator bridge reads clusters: a family whose evidence changed (a merged
    family, a remainder) gets a copy of the cluster it came from, holding exactly its own
    items, with the family's own cohesion and counts (n_items counts items, as the
    clusterer does). A part cut from a catch-all is left out: its cohesion was never
    measured, and the generator's prompt states the cohesion of what it describes (review
    of v2). Returns the number of parts left out."""
    item_of = {it.evidence_id: it for c in originals.values() for it in c.items}
    left_out = 0
    for g in groups:
        base = originals.get(g.group_id)
        ids = set(g.evidence_ids)
        if base is not None and {it.evidence_id for it in base.items} == ids:
            keep_clusters[g.group_id] = base
            continue
        if g.split_from:
            left_out += 1
            continue
        src = base or next((originals[m] for m in g.merged_from if m in originals), None)
        if src is None:
            continue
        c = copy.copy(src)
        c.id, c.summary_label = g.group_id, g.label
        c.items = [item_of[i] for i in g.evidence_ids if i in item_of]
        c.cohesion_score = g.cohesion
        if hasattr(c, "n_items"):
            c.n_items = len(c.items)
        if hasattr(c, "n_skill_items"):          # a knowledge item has no `type`
            c.n_skill_items = sum(1 for it in c.items if hasattr(it, "type"))
        if hasattr(c, "n_knowledge_items"):
            c.n_knowledge_items = sum(1 for it in c.items if not hasattr(it, "type"))
        if hasattr(c, "n_unique_jobs"):
            c.n_unique_jobs = g.n_postings
        keep_clusters[g.group_id] = c
    return left_out


def group_evidence(evidence: Sequence[Evidence], n_postings: int,
                   cfg: GroupingConfig | None = None,
                   clusterer: Callable | None = None,
                   posting_group: dict[str, str] | None = None,
                   embed: Callable | None = None,
                   keep_clusters: dict | None = None,
                   merge_embed: Callable | None = None,
                   reading=None) -> tuple[list[Group], dict]:
    """(groups, report). `n_postings` is the denominator for every share.
    `posting_group` maps a posting to its employer/template group; without it
    every posting counts as its own group. `reading`: the `statement.ReadingConfig` the
    work of a phrase is read with (None = the chain's default, `statement.READING`); pass
    the one the structure step runs with."""
    cfg = cfg or GroupingConfig()
    if cfg.attach_rare_by_work and cfg.rare_phrase_joins_its_line:
        raise ValueError("attach_rare_by_work and rare_phrase_joins_its_line are two forms of "
                         "one rule: a run uses one of them, never both")
    posting_group = posting_group or {}
    by_id = {e.evidence_id: e for e in evidence}
    items = []
    for e in evidence:
        if e.tag not in cfg.competency_tags:
            continue
        if e.tag == "SH":
            items.append(_Skill(e, "hard"))
        elif e.tag == "SS":
            items.append(_Skill(e, "soft"))
        elif e.tag == "KN":
            items.append(_Knowledge(e))
    core, tail, attach_report = items, [], None
    if cfg.core_min_postings > 1:
        seen: dict[tuple[str, str], set] = defaultdict(set)
        for it in items:
            seen[(it.stream, it.key)].add(it.posting_id)
        core = [it for it in items if len(seen[(it.stream, it.key)]) >= cfg.core_min_postings]
        tail = [it for it in items if len(seen[(it.stream, it.key)]) < cfg.core_min_postings]
    clusters, cluster_report = (clusterer or _default_clusterer)(core, cfg)
    clusters, merge_report = merge_similar(clusters, cfg, merge_embed)
    if tail and clusters:
        attach_report = attach_tail(clusters, tail, cfg, embed)

    describer = Describer(evidence, n_postings, cfg, posting_group)
    groups: list[Group] = []
    originals: dict = {}
    for c in clusters:
        ev = [by_id[i.evidence_id] for i in c.items]
        if not ev:
            continue
        originals[str(c.id)] = c
        attached_ids = {i.evidence_id for i in c.items if getattr(i, "attached", False)}
        stream = "soft" if getattr(c, "stream", "") == "soft_skill" else "technical"
        groups.append(Group(
            group_id=str(c.id), stream=stream, label=str(c.summary_label),
            top_terms=list(c.top_terms), cohesion=float(c.cohesion_score),
            merged_from=list(getattr(c, "merged_from", [])),
            **describer.describe(ev, attached_ids)))
    groups.sort(key=lambda g: (-g.n_postings, g.group_id))
    # grouping-v2 (EXP-038): the work each family names, the catch-all check, the split
    # and the same-work merge. All switches off: grouping-v1 exactly.
    reader = None
    work_reports: dict = {"work_reading": None, "catch_all": None, "split": None,
                          "same_work_merge": None, "status_before_split_and_merge": None,
                          "attach_by_work": None}
    if groups and _any_switch(cfg):
        reader = WorkReader(evidence, cfg, reading)
        attached = frozenset(i.evidence_id for c in clusters for i in c.items
                             if getattr(i, "attached", False))
        for g in groups:
            if g.stream == "technical":
                g.work_profile = reader.profile(_units(g, by_id))
        _audit(groups, cfg)                    # the statuses the split and merge start from
        work_reports["status_before_split_and_merge"] = dict(Counter(g.status for g in groups))
        work_reports["catch_all"] = _catch_all_report(groups, cfg)
        if cfg.split_catch_alls:
            groups, work_reports["split"] = split_catch_alls(groups, by_id, describer, reader,
                                                             cfg, attached)
            _audit(groups, cfg)                # the parts get their status before any merge
        if cfg.merge_same_work:
            groups, work_reports["same_work_merge"] = merge_same_work(
                groups, by_id, describer, reader, cfg, attached)
        if cfg.attach_rare_by_work:
            groups, by_work = attach_by_work(groups, by_id, evidence, describer, reader, cfg,
                                             attached)
            by_work.pop("joined_evidence_ids")
            work_reports["attach_by_work"] = by_work
        work_reports["work_reading"] = reader.report()
        groups.sort(key=lambda g: (-g.n_postings, g.group_id))
    if groups:
        _audit(groups, cfg if reader is not None else None)
    parts_left_out = None
    if keep_clusters is not None:              # for the v2 generator bridge
        if reader is None:
            keep_clusters.update(originals)
        else:
            parts_left_out = _sync_clusters(groups, keep_clusters, originals)
    grouped = {i for g in groups for i in g.evidence_ids}
    eligible = [e for e in evidence if e.tag in cfg.competency_tags]
    report = {"grouping_version": version_of(cfg),
              "steady_first_stage": bool(cfg.steady_first_stage),
              "later_switches": {s: bool(getattr(cfg, s)) for s in LATER_SWITCHES},
              # the grouping-v2 switches, always written, so a run says what it ran with
              "switches": {s: getattr(cfg, s) for s in _SWITCHES},
              "embedder_model": cfg.embedder_model,
              "n_evidence_groupable": len(eligible),
              "n_evidence_grouped": len(grouped),
              "n_evidence_left_ungrouped": len(eligible) - len(grouped),
              "n_groups": len(groups),
              "status_distribution": dict(Counter(g.status for g in groups)),
              "two_stage": {"core_min_postings": cfg.core_min_postings,
                            "n_evidence_in_stage_1": len(core), **(attach_report or {})}
              if cfg.core_min_postings > 1 else None,
              "merge": merge_report, "clusterer": cluster_report, **work_reports}
    if reader is not None:
        flags = Counter(f for g in groups for f in g.status_flags
                        if f in ("catch_all", "catch_all_remainder", "one_work_despite_size",
                                 "general_noun_work"))
        report["work_status_after"] = {
            "n_catch_alls_left_unsplit": flags["catch_all"],
            "n_remainders": flags["catch_all_remainder"],
            "n_remainders_by_status": dict(sorted(Counter(
                g.status for g in groups if "catch_all_remainder" in g.status_flags).items())),
            "n_one_work_despite_size": flags["one_work_despite_size"],
            "n_general_noun_work": flags["general_noun_work"],
            "n_parts_of_catch_alls": sum(1 for g in groups if g.split_from)}
        if parts_left_out is not None:
            # parts not handed to the paid description writer (their cohesion is unmeasured)
            report["work_status_after"]["n_parts_left_out_of_the_generator_bridge"] = \
                parts_left_out
    return groups, report


# the grouping-v2 switches: every one off is grouping-v1
_SWITCHES = ("catch_all_audit", "one_work_overrides_size", "split_catch_alls", "merge_same_work",
             "merge_general_objects", "general_work_takes_tool_area")


def version_of(cfg: GroupingConfig) -> str:
    """The version a run reports: what it ran with, never only the newest label."""
    base = cfg.version if _any_switch(cfg) else GROUPING_V1
    on = [s for s in LATER_SWITCHES if getattr(cfg, s)]
    if not on:
        return base
    if base == GROUPING_VERSION and on == ["steady_first_stage"]:
        return GROUPING_VERSION_STEADY
    if base == GROUPING_VERSION and on == list(_V26_SWITCHES):
        return GROUPING_VERSION_WORK
    names = {"steady_first_stage": "steady-first-stage",
             "attach_rare_by_work": "attach-rare-by-work",
             "verbs_of_one_process_are_one_word": "verbs-of-one-process",
             "rare_phrase_joins_its_line": "rare-joins-its-line"}
    return base + "".join(f"+{names[s]}" for s in on)


def _any_switch(cfg: GroupingConfig) -> bool:
    return bool(cfg.catch_all_audit or cfg.one_work_overrides_size or cfg.split_catch_alls
                or cfg.merge_same_work)
