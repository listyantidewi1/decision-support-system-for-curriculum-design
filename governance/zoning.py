"""Which sentences of a posting state a duty or a requirement, and which do not.

A job posting is not only requirements. It also describes the company, lists
benefits, states its equal-opportunity policy and tells the reader how to
apply. The rule extractor tags any phrase that opens with an action verb, so
"support you and your family", "build on our values of respect" and "apply
early" became hard skills, then groups, then "valid" competencies. On
2026-11-20 a random sample of 24 valid families held about 10 of that kind
(experiment log, EXP-030). This module removes such sentences before the
competency layers count anything.

How, in four steps:

  1. HEADERS. Many postings carry section headers as short sentences of their
     own ("Responsibilities", "Qualifications", "What we offer", "Tentang
     kami"). A lexicon recognises them and gives each a zone:
         duty, requirement         -> a sentence under it is KEPT
         company, benefit, admin   -> a sentence under it is DROPPED
     Every sentence takes the zone of the last header before it in the same
     posting. These are WEAK labels: nobody checked them, and a header can be
     wrong about a sentence below it.
  2. A CLASSIFIER learns from those weak labels (word and two-word features,
     logistic regression) to tell kept from dropped sentences by their wording.
     It is for the sentences no header covers: postings without headers, and
     the text before a posting's first header.
  3. DECISION. Under a header the header decides. Elsewhere the classifier
     decides, and drops a sentence only when it is confident
     (`drop_below`): losing a real requirement costs more than letting one
     line of boilerplate through.
  4. CONTENT RULES (zoning-v2). Steps 1-3 kept employer and admin text that
     no drop header covers: a culture slogan repeated in hundreds of postings,
     a notice about AI in hiring, diversity statements, fee disclaimers,
     benefit lines and company self-descriptions, often at the end of a
     posting where they inherit the zone of the "Requirements" header above
     them (EXP-038, the root-cause trace: the sentence filter was the first
     faulty stage of 11 of 59 traced competencies). Each content rule is a
     linguistic pattern in English and Indonesian, stated in one sentence in
     `CONTENT_RULES`, and it moves a sentence the earlier steps would keep to
     the company, benefit or admin zone. No rule names a company or quotes a
     posting. A GUARD spares every sentence that states a duty or a
     requirement of the candidate, also when it mentions the company ("You
     will work with our team to build APIs", "Kami mencari kandidat yang
     menguasai SQL"): such a sentence is never moved. The notices (AI in
     hiring, personal data, background checks, fees and fraud, equal
     opportunity) are spared only by a stated duty or requirement; the softer
     rules (calls to apply, benefits, company profile, mission and culture,
     the employer's voice) are spared also by a sentence that introduces the
     candidate ("we are looking for", "the ideal candidate", "in this role").
     The rules never retrain the classifier: they only move sentences it
     would keep, so `ZoningConfig.content_rules=False` gives back zoning-v1
     exactly (the ablation); `disabled_rules` switches single rules off.
     A line the segmenter merged (a skill or tool list, then an employer or
     admin tail after a sentence mark or a join of items) is dropped as a
     sentence, but `fit` records where the tail starts (`keep_before`) and
     `filter_evidence` keeps the evidence before it
     (`ZoningConfig.cut_at_trigger`, off = drop the whole line).
     (zoning-v3, 2026-12-17) A line such as "Job Type: Full-time" states one value and
     heads nothing. Up to v2 it was read as an admin header, and every sentence after it,
     duties included, was dropped until the next header. Now it labels only itself, and the
     sentences after it belong to no section (the classifier decides), unless the next line
     is a header (`ZoningConfig.value_line_heads_a_section=True` gives v2 back).
     There is deliberately no rule for "the same sentence in many postings":
     on run e0_pool_all_v9 most sentences repeated verbatim across postings
     that these rules keep are requirement lines shared by many employers
     ("strong analytical and problem-solving skills"), so repetition does not
     tell employer text from requirements (the repairs of EXP-038).

What this is not. It is not validated against people. The agreement figure it
reports is agreement with its own weak labels on postings it did not train on,
which says the classifier learned the headers' distinction, not that the
distinction is right. The content rules were checked by the developer on
samples of one engineering run (e0_pool_all_v9), not by experts. The gold
standard, when it exists, will show how many expert-tagged spans sit in
sentences this filter drops; that is the number to report. Until then it is an
engineering filter and can be switched off (`--no-zone-filter`) to see what it
changes.

Reads the sentence pool; writes only under `DATA/competency/`.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass

ZONING_VERSION = "zoning-v3"
KEEP_ZONES = ("duty", "requirement")
DROP_ZONES = ("company", "benefit", "admin")

# A header is a short sentence that IS one of these, give or take a qualifier.
_HEADERS: dict[str, str] = {
    "duty": (r"(?:key |main |core |primary |job |your |day[- ]to[- ]day |essential )?"
             r"(?:responsibilit(?:y|ies)|duties(?: and responsibilities)?|job descriptions?|"
             r"description|role description|what (?:you(?:'ll| will)|will you) (?:do|be doing)\??|"
             r"what you(?:'ll| will) be working on|in this role,? you will|the role|about the role|"
             r"the opportunity|position (?:overview|summary)|job summary|role overview|"
             r"deskripsi pekerjaan|deskripsi|tanggung jawab(?: utama| pekerjaan)?|tugas(?: utama)?|"
             r"tugas dan tanggung jawab|uraian pekerjaan)"),
    "requirement": (r"(?:minimum |basic |preferred |required |desired |essential |job |key |"
                    r"technical |additional |general )?"
                    r"(?:requirements?|qualifications?|skills(?: (?:and|&) experience)?|"
                    r"skills required|experience|competenc(?:y|ies)|"
                    r"what (?:we(?:'re| are)|we) look(?:ing)? for|who you are|"
                    r"what you(?:'ll| will) bring|what you(?:'ll| will) need|"
                    r"your skills and experience|must[- ]haves?|nice[- ]to[- ]haves?|"
                    r"about you|you have|kualifikasi|persyaratan(?: pekerjaan)?|"
                    r"syarat(?: pekerjaan)?|keahlian|kemampuan)"),
    "benefit": (r"(?:benefits?(?: (?:and|&) perks)?|perks(?: (?:and|&) benefits)?|what we offer|"
                r"we offer|what(?:'s| is) in it for you\??|why (?:join|work with) us\??|"
                r"why you(?:'ll| will) love (?:working here|it here|us)|"
                r"what you(?:'ll| will) get|compensation(?: (?:and|&) benefits)?|"
                r"salary(?: range)?|pay range|our offer|rewards|"
                r"fasilitas|benefit|keuntungan|tunjangan|yang kami tawarkan)"),
    "company": (r"(?:company (?:description|overview|profile)|about (?:us|the company|the team|"
                r"our team|the business|the department)|who we are|our (?:story|mission|values|"
                r"culture|company)|life at .{1,30}|tentang (?:kami|perusahaan)|profil perusahaan)"),
    "admin": (r"(?:additional information|application questions?(?:\(s\))?|how to apply|"
              r"application process|hiring process|interview process|equal opportunity(?: employer)?|"
              r"eeo(?: statement)?|diversity(?: (?:and|&) inclusion)?|accommodations?|"
              r"job types?:.*|work location:.*|employment type:?.*|schedule:.*|pay:.*|"
              r"work authori[sz]ation|disclaimer|privacy notice|cara melamar|informasi tambahan)"),
}
_HEADER_RE = {zone: re.compile(rf"^{pattern}$", re.IGNORECASE) for zone, pattern in _HEADERS.items()}
# "label: value" lines: with a value after the label they are no header (zoning-v3)
_VALUE_LINE = re.compile(r"^(?:job types?|work location|employment type|schedule|pay)\s*:\s*\S",
                         re.IGNORECASE)
_EDGE = " \t:;-–—*•·#>|.!\"'"
MAX_HEADER_WORDS = 8


@dataclass(frozen=True)
class ZoningConfig:
    drop_below: float = 0.5           # no header above: drop only if P(keep) is under this
    min_df: int = 5
    max_features: int = 200_000
    test_share: float = 0.2           # postings held out to report agreement with the weak labels
    seed: int = 20261120
    # zoning-v2 (EXP-038): content rules move employer and admin text the
    # headers and the classifier kept. False = zoning-v1 (the ablation).
    content_rules: bool = True
    disabled_rules: tuple[str, ...] = ()   # names in CONTENT_RULES to switch off one by one
    # A line the segmenter merged (a skill or tool list, then an employer or
    # admin tail): the evidence before the start of the tail's segment is kept
    # when the tail starts at least `cut_min_prefix` characters in and the text
    # before it is list material (review of EXP-038). False = drop the whole line.
    cut_at_trigger: bool = True
    cut_min_prefix: int = 80
    cut_lookback: int = 60             # how far back from the trigger its segment may start
    # zoning-v3: False = "Job Type: Full-time" labels only itself; True = v2, where it
    # opened an admin section that dropped every sentence after it
    value_line_heads_a_section: bool = False
    version: str = ZONING_VERSION


def header_zone(text: str) -> str | None:
    """The zone a sentence announces, or None when it is not a header."""
    t = text.replace("’", "'").strip(_EDGE)
    if not t or len(t.split()) > MAX_HEADER_WORDS:
        return None
    for zone, rx in _HEADER_RE.items():
        if rx.match(t):
            return zone
    return None


def weak_labels(posting_ids, sent_indexes, texts,
                value_line_heads_a_section: bool = False) -> list[str | None]:
    """For every sentence: 'header' if it is one, else the zone of the last
    header before it in its posting, else None. Input order does not matter.
    A "label: value" line is 'header' itself and ends the section it stands in."""
    order = sorted(range(len(texts)), key=lambda i: (posting_ids[i], sent_indexes[i]))
    out: list[str | None] = [None] * len(texts)
    current_posting, zone = None, None
    for i in order:
        if posting_ids[i] != current_posting:
            current_posting, zone = posting_ids[i], None
        z = header_zone(texts[i])
        if z:
            value = not value_line_heads_a_section and _VALUE_LINE.match(
                texts[i].strip(_EDGE))
            zone, out[i] = (None if value else z), "header"
        else:
            out[i] = zone
    return out


# ---------------------------------------------------------------------------
# Content rules (zoning-v2, EXP-038)
# ---------------------------------------------------------------------------
# Every pattern is a linguistic cue of English or Indonesian job-posting text,
# written by the developer from the guideline's notion of a non-relevant
# sentence (AG-RPL-LIMA-v3.0, general principles: not every sentence of a
# posting holds one of the five tags) and from the kinds of text the root-cause
# trace found. Patterns are matched case-insensitively on a normalised
# sentence (curly quotes straightened, spaces collapsed, a leading bullet or
# list number removed).

_BULLET = re.compile(r"^(?:[\s\-–—*•·#>|▪●◦■□✓✔➢➤►→\"'(]+|\(?\d{1,2}[.)]\s+|\(?[a-z][.)]\s+)+",
                     re.IGNORECASE)


_PREP_TABLE = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u201c": '"', "\u201d": '"',
                             "\u00a0": " ", "\u200b": " "})


def _prep(text: str) -> str:
    t = re.sub(r"\s+", " ", text.translate(_PREP_TABLE)).strip()
    return _BULLET.sub("", t)


def _prep_map(text: str) -> tuple[str, list[int]]:
    """`_prep(text)` and, for every character of it, its offset in `text`
    (plus one entry for the end), so a position found on the normalised
    sentence can be given back as an offset of the evidence spans."""
    src = text.translate(_PREP_TABLE)          # one character for one: offsets unchanged
    chars, where, in_space = [], [], False
    for i, c in enumerate(src):
        if c.isspace():
            if not in_space:
                chars.append(" ")
                where.append(i)
            in_space = True
        else:
            chars.append(c)
            where.append(i)
            in_space = False
    t = "".join(chars)
    lead = len(t) - len(t.lstrip(" "))
    t2 = t.strip(" ")
    where = where[lead:lead + len(t2)]
    b = _BULLET.match(t2)
    k = b.end() if b else 0
    return t2[k:], where[k:] + [len(text)]


def _top_alternatives(p: str) -> list[str]:
    """The top-level alternatives of a pattern (escapes, groups and character
    classes respected)."""
    out, cur, depth, in_class, i = [], [], 0, False, 0
    while i < len(p):
        c = p[i]
        if c == "\\":
            cur.append(p[i:i + 2])
            i += 2
            continue
        if in_class:
            in_class = c != "]"
        elif c == "[":
            in_class = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "|" and depth == 0:
            out.append("".join(cur))
            cur, i = [], i + 1
            continue
        cur.append(c)
        i += 1
    out.append("".join(cur))
    return out


def _rx(*parts: str) -> re.Pattern:
    """One case-insensitive pattern from alternatives. Speed only: the
    alternatives that open with a word boundary are put under one shared
    boundary, so the engine tests it once per position, not once per
    alternative (same matches)."""
    alts = [a for p in parts for a in _top_alternatives(p)]
    bounded = [a[2:] for a in alts if a.startswith(r"\b")]
    other = [a for a in alts if not a.startswith(r"\b")]
    pieces = ([r"\b(?:" + "|".join(f"(?:{a})" for a in bounded) + ")"] if bounded else []) \
        + [f"(?:{a})" for a in other]
    return re.compile("|".join(pieces), re.IGNORECASE)


# Keys are matched on the lower-cased sentence with every character other
# than a letter, digit or $ € £ @ & turned into a space and a space added at
# both ends, so " pay " means the word "pay" and " salar" a word that starts
# with "salar" ("well-being" reads " well being ", "world's" " world s ").
_KEY_SPACE = re.compile(r"[^\w$€£@&]+")


def _key_text(t: str) -> str:
    return " " + _KEY_SPACE.sub(" ", t.lower()) + " "


def _verb_forms(verbs: str) -> list[str]:
    out = set()
    for v in verbs.split():
        out.update({v, v + "s", v + "es", v + "ed"})
        if v.endswith("e") and not v.endswith("ee"):
            out.update({v[:-1] + "ing", v + "d"})
        elif re.search(r"(?:^|[^aeiou])[aeiou][bdgmnpt]$", v) and len(v) <= 4:
            out.update({v + v[-1] + "ing", v + v[-1] + "ed"})          # plan -> planning
        else:
            out.add(v + "ing")
        if re.search(r"[^aeiou]y$", v):
            out.update({v[:-1] + "ies", v[:-1] + "ied"})
    return sorted(out, key=len, reverse=True)


# A line that OPENS with a work verb states a duty ("Develop ...", "Building
# ...", "Mengembangkan ..."). Verbs of an invitation are left out on purpose
# (apply, join, help, enjoy, grow, learn, make, be), and "Work with us" or
# "Apply now" do not count as a duty.
_WORK_VERBS_EN = (
    "develop design build implement maintain write test deploy create manage monitor debug "
    "troubleshoot optimize optimise integrate automate analyze analyse configure install support "
    "provide ensure collaborate work participate assist document review perform conduct lead "
    "coordinate prepare research migrate refactor architect define translate identify resolve "
    "handle operate administer upgrade evaluate plan drive own deliver mentor train communicate "
    "contribute use utilize utilise leverage gather collect validate verify investigate diagnose "
    "fix code program model prototype scale secure track report present propose recommend "
    "estimate schedule guide coach supervise oversee execute run ship launch improve enhance "
    "extend refine streamline standardize standardise establish engage liaise respond triage "
    "draft produce facilitate partner convert process query tune audit inspect assess measure "
    "provision orchestrate containerize patch backup restore set submit send upload "
    # duty openers of a list item that are not technical ("Champion a culture of quality",
    # "Act as the point of contact"): a duty all the same
    "champion foster cultivate promote act serve")
_WORK_VERBS_ID = (
    "mengembangkan membuat merancang membangun melakukan mengelola memelihara menguji menganalisa "
    "menganalisis mengintegrasikan mengoptimalkan mendokumentasikan menyusun memastikan bekerja "
    "berkolaborasi berkoordinasi membantu menangani mengimplementasikan menerapkan memperbaiki "
    "memantau melaksanakan mengerjakan menulis mendesain memberikan menyediakan mengoperasikan "
    "menginstal menginstall mengkonfigurasi merawat mengawasi memimpin mempersiapkan menyiapkan "
    "mengumpulkan mengolah berkomunikasi berpartisipasi mendukung meningkatkan mengidentifikasi "
    "menyelesaikan menjalankan mengatur merencanakan mengevaluasi memvalidasi memverifikasi "
    "melaporkan mengkoordinasikan menerjemahkan mendampingi melatih menjaga membina memonitor "
    "memeriksa melayani")
_WORK_VERB_ALTS = _verb_forms(_WORK_VERBS_EN) + _WORK_VERBS_ID.split()
# What follows a work verb and makes the line an offer or a noun, not a duty: an
# invitation ("Work with us"), "of" ("Use of AI in Hiring"), the reader's own
# growth ("Develop your skills ...", "Build your career"), or a benefit named by a
# verb form ("Training and development opportunities", "Training budget",
# "Training will be provided").
_NOT_A_DUTY_AFTER_VERB = (
    r"(?!\s+(?:now|today|here|online|immediately|with us|alongside us|us\b))"
    r"(?!\s+of\b)"                     # a noun, not an order: "Use of AI in Hiring ..."
    r"(?!\s+(?:yourself\b|your\s+(?:own\s+)?(?:skills?|careers?|potential|knowledge|expertise|"
    r"abilities|strengths|network|confidence|growth|professional\b|personal\b)))"
    r"(?!\s+(?:diri\b|(?:kari[e]?r|keahlian|keterampilan|potensi|wawasan)\s+(?:anda|kamu)\b))"
    r"(?!(?:\s+(?:and|&)\s+[\w-]+)?\s+(?:opportunit\w*|budgets?|allowances?|stipends?|subsid\w+|"
    r"reimbursements?|programs?|programmes?)\b)"
    r"(?!(?:\s+[\w-]+){0,3}\s+(?:will be|is|are)\s+(?:provided|offered|available|given)\b)")
_WORK_VERB_RX = (r"(?!(?:send|submit|upload|email|forward)\s+(?:us\s+)?your\b)(?:"
                 + "|".join(_WORK_VERB_ALTS) + r")\b" + _NOT_A_DUTY_AFTER_VERB)
# "Help <work verb>" opens a duty too ("Help design and launch products", "Help build
# a culture of quality"); "Help us ..." does not (an invitation) (the review of
# EXP-038: 5 such duties were dropped on run e0_pool_all_v9, none was employer text).
_DUTY_START = re.compile(r"^(?:(?:help|helping|membantu)\s+(?:to\s+)?)?" + _WORK_VERB_RX, re.IGNORECASE)
# ... also after a bullet or a colon inside a line the segmenter did not split
# ("Send your CV ... • Data conversion: Lead data migration ...").
_DUTY_INSIDE = re.compile(r"(?:[•▪●◦■➢➤►]|:)\s*" + _WORK_VERB_RX, re.IGNORECASE)
# ... and where list items were joined without any mark: a capitalised work verb
# right after a lower-case word, followed by a lower-case word ("... upgrades or
# changes Assist in upgrades, patches ...", "... Execution Develop test plans").
# Case-sensitive on purpose: inside a sentence only a new item starts with a
# capital verb. Verbs that are also common nouns of names and titles (Design,
# Support, Program, Partner, Plan, Lead, Review, Test, Act ...: "Employee
# Assistance Program is ...", "Premier Partner and ...") are left out here; at the
# start of a line they still count.
_JOINED_VERBS_EN = (
    "develop build implement maintain write deploy create manage configure install ensure "
    "collaborate participate assist perform conduct coordinate prepare migrate refactor define "
    "translate identify resolve handle operate administer evaluate deliver communicate contribute "
    "utilize utilise leverage gather collect validate verify investigate diagnose optimize optimise "
    "integrate automate analyze analyse debug troubleshoot provide supervise oversee execute improve "
    "enhance extend refine streamline standardize standardise establish engage liaise respond "
    "facilitate convert inspect assess orchestrate containerize restore cultivate promote "
    "recommend propose")
_DUTY_JOINED = re.compile(
    r"(?<=[a-z0-9)\]] )(?=[A-Z])(?:"
    + "|".join(v[:1].upper() + v[1:] for v in _verb_forms(_JOINED_VERBS_EN) + _WORK_VERBS_ID.split())
    + r")\b(?=,?\s+[a-z])(?i:" + _NOT_A_DUTY_AFTER_VERB + ")")
# ... and right after a section header word the segmenter merged into the line
# ("Key Responsibilities Design and develop ..."): there every work verb counts,
# also the ones that double as nouns (review of EXP-038).
_DUTY_AFTER_HEADER = re.compile(
    r"\b(?:[Rr]esponsibilities|[Dd]uties|[Tt]asks|[Rr]equirements|[Qq]ualifications|[Tt]anggung [Jj]awab|"
    r"[Tt]ugas)\s+(?:"
    + "|".join(v[:1].upper() + v[1:] for v in _WORK_VERB_ALTS)
    + r")\b(?=,?\s+[a-z])(?i:" + _NOT_A_DUTY_AFTER_VERB + ")")

# "you will ..." states a duty unless what follows is an offer or a step of
# the hiring process ("you will receive", "you'll have the chance to",
# "you will be contacted").
_YOU_WILL = re.compile(r"\byou(?:'ll| will| shall)\s+(?:also\s+|then\s+|now\s+)?", re.IGNORECASE)
_ANDA_AKAN = re.compile(r"\banda\s+(?:juga\s+)?akan\s+", re.IGNORECASE)
_OFFER_AFTER_YOU = re.compile(
    r"(?:get|receive|enjoy|earn|gain|benefit|grow|thrive|love|feel|find|discover|join|"
    r"belong|learn from|build (?:a (?:career|network)|(?:the |new |your )?(?:skills|career|network|"
    r"confidence))|develop (?:yourself|(?:your|the|new)\s+(?:own\s+)?(?:career|skills|potential|"
    r"mindset|confidence|abilities|strengths))|"
    r"(?:sharpen|hone|expand|broaden|deepen|strengthen|advance|accelerate|boost|elevate)\s+(?:the\s+|"
    r"your\s+|new\s+)(?:own\s+)?(?:skills?|careers?|potential|knowledge|expertise|network)|"
    r"be (?:part|a part|eligible|joining|rewarded|welcomed|offered|given|supported|surrounded|"
    r"empowered|recogni[sz]ed|valued|able to (?:grow|enjoy|learn)|exposed|contacted|notified|"
    r"invited|asked|required to (?:undergo|pass|complete|provide|submit)|subject|considered|"
    r"working alongside|paid|entitled|covered|treated)|"
    r"have (?:the (?:chance|opportunity|freedom|flexibility|support|backing)|access|our|"
    r"an? (?:chance|opportunity|great|competitive|unique|real)|plenty|opportunities|lots of)|"
    r"work (?:alongside|with (?:talented|amazing|brilliant|great|world-class|passionate|some of the)|"
    r"in (?:a|an) (?:dynamic|collaborative|friendly|inclusive|supportive|fast-paced)))\b",
    re.IGNORECASE)
_OFFER_AFTER_ANDA = re.compile(
    r"(?:mendapatkan|mendapat|menikmati|bergabung|diberikan|menerima|berkesempatan|memperoleh|"
    r"dihubungi|diundang|dipanggil|(?:mengembangkan|meningkatkan|mengasah|memperluas)\s+(?:diri|"
    r"kari[e]?r|keahlian|keterampilan|potensi|wawasan))\b", re.IGNORECASE)

# What a stated duty or requirement looks like. It spares a sentence from
# every content rule.
_DUTY_CONTENT = _rx(
    # (a disclaimer "is not responsible for any fees" is not a duty)
    r"(?<!not )\b(?:responsible|accountable) for\b|\btasked with\b|\bin charge of\b",
    r"\b(?:responsibilities|duties|tasks)\s+(?:include|includes|are|will)\b",
    r"\bthe following (?:duties|responsibilities|tasks|requirements|qualifications|skills)\b"
    r"|\b(?:is|are) needed to\b",
    r"\b(?:ability|willingness|willing|capability|capable)\s+(?:and\s+(?:ability|willingness)\s+)?to\b",
    r"\bexperience\s+(?!being\b)[a-z]+ing\b",
    r"\b(?:play|plays|playing|have|take)\s+(?:a|an)\s+(?:\w+\s+){0,2}?(?:role|part)\s+in\b",
    r"\b(?:required|requirements?|qualifications?)\s*:|\((?:required|preferred)\)",
    # a requirement line merged with what follows it ("Strong problem-solving skills Total rewards ...")
    r"^(?:strong|excellent|solid|good|proven|deep|demonstrated|advanced|basic|working|hands-on)\s+"
    r"(?:[\w/-]+\s+){0,4}?(?:skills|knowledge|understanding|experience|proficiency|background|"
    r"abilities|ability)\b",
    # the tools the job works with are job content
    r"\b(?:our|the|tech|technology|engineering)\s+stack\b|\bstack\s*:",
    r"\b(?:must|should)\s+(?:have|be|possess|demonstrate|hold|know)\b|\b(?:must|nice|good)[- ]to[- ]have\b"
    r"|\bmust[- ]haves?\b",
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|ten)\s*\+?\s*(?:years?|yrs?)\b(?:\s+[\w-]+){0,4}?"
    r"\s+(?:experience|exp)\b",
    # "8+ years of ...", "3 years of ..." (a company's "for over 25 years" is not one)
    r"\b\d+\s*\+\s*(?:years?|yrs?)\b|(?<!over )(?<!for )(?<!than )(?<!nearly )(?<!almost )"
    r"\b\d+\s*(?:years?|yrs?)\s+of\b",
    r"\b(?:minimum|at least|min\.?)\s+(?:of\s+)?\d+\s*\+?\s*(?:years?|yrs?)\b",
    r"\b(?:is|are|would be|will be)\s+(?:a\s+)?(?:big\s+|huge\s+|strong\s+|definite\s+|nice\s+|great\s+)?"
    r"(?:plus|bonus|advantage|must)\b",
    r"\b(?:experience|proficiency|proficient|expertise|familiarity|familiar|knowledge|understanding|"
    r"fluency|fluent|competency|competence|skilled|hands-on)\s+(?:in|with|of|using|across)\b"
    r"|\bexperience as an?\b",
    # the hire named by the role as subject: "The Software Engineer will contribute ..."
    # (not "... will be subject to a background check", "... will receive ...")
    r"\b(?<!your )(?<!hiring )(?<!line )(?<!recruiting )(?:engineer|developer|programmer|analyst|"
    r"architect|scientist|administrator|designer|tester|consultant|specialist|manager|lead|intern|"
    r"trainee|incumbent|hire|technician|officer|associate|candidate)s?"
    r"\s+(?:will|shall|must|should)\s+(?:also\s+)?(?!(?:be\s+(?:subject|required to (?:undergo|pass|"
    r"complete|provide|submit)|contacted|notified|asked|invited|eligible|offered|given|paid|entitled|"
    r"considered|rewarded|welcomed|supported))|receive|get|enjoy|have (?:the )?(?:chance|opportunity|"
    r"access))\w",
    # joining a team to do named work: "As a Developer, you will join a team ... to help build ..."
    # ... also "you will join a team that builds ...", "... and actively contribute to ...",
    # and a role noun "to join" a team to do named work ("Backend Developer to join our
    # team to design ..."): a role description, not an invitation (review of EXP-038)
    r"\b(?:you(?:'ll| will)|anda akan)\s+(?:also\s+)?(?:join|bergabung)\b[^.]{0,80}?\b(?:to|untuk|and|that|"
    r"which|who|where you(?:'ll| will)?|yang|dan)\s+(?:help\s+|actively\s+|also\s+|membantu\s+|turut\s+)?(?:"
    + "|".join(_WORK_VERB_ALTS) + r")\b",
    r"\b(?:engineer|developer|programmer|analyst|architect|scientist|administrator|designer|tester|"
    r"consultant|specialist|intern|trainee|technician|officer|lead)s?\s+to join\b[^.]{0,80}?\b(?:to|and|"
    r"who will)\s+(?:help\s+)?(?:" + "|".join(_WORK_VERB_ALTS) + r")\b",
    # availability for a schedule is a requirement ("Able to work flexible hours"), not
    # the benefit of flexible hours ("you'll be able to work from home" is an offer)
    r"(?<!'ll be )(?<!will be )(?<!you can )\b(?:able|available|prepared|ready|open|comfortable)\s+"
    r"(?:to\s+work|working|to\s+working)\s+"
    r"(?:\w+\s+){0,2}?(?:flexible|shifts?|weekends?|overtime|on-call|on call|night|rotating|irregular|"
    r"extended|holidays?|under pressure|onsite|on-site|in shifts)\b",
    r"\byou(?:'re| are)\s+(?:\w+\s+)?(?:responsible|expected|required|accountable|tasked|in charge|"
    r"comfortable|experienced|proficient|familiar|skilled|fluent|able to|capable)\b",
    r"\byou\s+(?:must|should|need to|have to|will need to)\s+(?:also\s+)?(?:have|be|know|possess|hold|"
    r"demonstrate|understand|show|work|build|design|develop|write|deliver|ensure|maintain|manage|lead|"
    r"own|implement|test|deploy|create|collaborate|communicate)\b",
    r"\bpossess(?:es|ing)?\b|\byou\s+know how to\b|\byou(?:'ll| will)?\s+bring\s+(?:\w+\s+){0,2}?(?:experience|"
    r"expertise|knowledge|skills|background|years)\b",
    r"\byou\s+have\s+(?:(?:at least|a minimum of|over|more than)\s+)?(?:\d+|one|two|three|four|five|"
    r"six|several)\+?\s+years?",
    r"\byou\s+have\s+(?:(?:a|an|strong|solid|proven|excellent|good|deep|hands-on|working|prior|"
    r"previous|demonstrated|extensive|some|practical|professional|relevant|basic|advanced)\s+)*"
    r"(?:experience|knowledge|familiarity|expertise|exposure|understanding|background|proficiency|"
    r"track record)\b",
    r"\byour\s+(?:main\s+|key\s+|primary\s+|daily\s+|day-to-day\s+|core\s+)?(?:role|responsibilities|"
    r"responsibility|duties|tasks|job|mission)\s+(?:will|is|are|includes?|involves?|consists?)\b",
    # Indonesian
    r"\bbertanggung\s?jawab\b|\btugas (?:anda|utama)\b",
    r"\b(?:mampu|menguasai|memahami|berpengalaman|bersedia|diutamakan|terbiasa)\b",
    r"\bkemampuan\s+(?:untuk|dalam)\b|\b(?:kandidat|pelamar|calon)\s+yang\s+(?:memiliki|mampu|"
    r"menguasai|berpengalaman|memahami)\b",
    r"\bmemiliki\s+(?:\w+\s+)?(?:pengalaman|kemampuan|pengetahuan|keahlian|pemahaman|sertifikat|"
    r"sertifikasi|skill)\b",
    r"\bpengalaman\s+(?:\w+\s+)?(?:minimal|min\.?|\d|di bidang|dalam|sebagai)",
    r"\b(?:minimal|min\.)\s+(?:\d|s1|d3|d4|sma|smk|pendidikan|lulusan|pengalaman)",
    r"\b(?:lulusan|pendidikan minimal)\b|\bnilai (?:tambah|plus)\b")

# What introduces the candidate (who is sought, what the role is). It spares a
# sentence from the softer rules only.
_CANDIDATE_FRAME = _rx(
    r"(?<!you're )(?<!you are )(?<!are you )(?<!if you're )\b(?:looking|searching|seeking)\s+for\b"
    r"|\bon the lookout for\b",
    r"\b(?:we(?:'re| are)|is|are)\s+(?:currently\s+|actively\s+|now\s+)?(?:hiring|recruiting|seeking|"
    r"looking to (?:add|hire|grow|expand|bring|recruit))\b",
    r"\bwe(?:'d|'ll| would| will)?\s+(?:also\s+|\w+ly\s+)?(?:need|require|expect|want|seek|prefer|value|like|"
    r"look to|welcome|appreciate)\s+"
    r"(?:someone|somebody|a\s|an\s|candidates|engineers|developers|our (?:engineers|developers)|"
    r"people with|individuals|experience|strong|solid|deep|hands-on|proficiency|knowledge|familiarity|"
    r"expertise|skills|you to (?!(?:apply|join|reach|contact|bring your|be yourself|feel|know)\b))",
    r"\bwe(?:'d|'ll| would| will)?\s+(?:need|require|expect|want|seek|prefer|value|hire)\s+"
    r"(?:[\w-]+\s+){0,3}?(?:who|with)\b",
    r"\bwe(?:'re| are)\s+interested in\s+(?:\w+\s+){0,2}(?:individuals|candidates|people|engineers|"
    r"developers|someone|applicants)\b",
    r"\bwe\s+(?:\w+\s+){0,2}?look\s+for\b|\bwhat we (?:\w+\s+)?look for\b",
    r"\bin this (?:role|position|job)\b",
    r"\b(?:this|the) (?:role|position|job)\s+(?:will\s+)?(?:involves?|requires?|includes?|entails?|"
    r"combines?|demands?|calls for|is about|is responsible|be responsible|focuses|is focused)\b",
    r"\b(?:the|a|an|our) candidate (?:will|should|must|shall|needs|has|is expected)\b",
    r"\b(?:someone|somebody|a person|an individual|candidates?|people|individuals|engineers|developers)"
    r" who (?:is|are|has|have|can|will|enjoys?|loves?|thrives?|brings?|knows?|takes?|go(?:es)?|cares?|"
    r"already)\b",
    # the sought person described with adjectives and adverbs between the employer's
    # verb and the person ("We particularly value curious, persistent people who ...",
    # "We desire a self-motivated individual who ...", "excited by senior engineers who:")
    # (review of EXP-038: 20 such lines were dropped as employer voice on run v9)
    r"\bwe(?:'d|'ll| would| will)?\s+(?:\w+ly\s+)?(?:need|require|expect|want|seek|prefer|value|hire|desire|"
    r"welcome|appreciate|love)\s+(?:[\w,'-]+\s+){0,6}?(?:someone|somebody|people|persons?|individuals?|"
    r"candidates?|applicants?|engineers?|developers?|professionals?|talents?|teammates?|team members?)"
    r"(?:\s*(?:\bwho\b|\bwith\b|\bthat\b|:)|\s+[^.:]{0,60}?\bwho\b)",
    r"\b(?:excited|thrilled|keen|eager|delighted)\s+(?:by|about|to (?:meet|hear from|work with))\s+"
    r"(?:[\w,'-]+\s+){0,4}?(?:someone|somebody|people|individuals?|candidates?|applicants?|engineers?|"
    r"developers?|professionals?|talents?)\s*(?:who|with|that|:)",
    r"\b(?:want|need|seek|desire)\s+(?:someone|somebody|a person)\s+(?:who|with|that)\b",
    r"\b(?:(?:the|our|an?)\s+)?(?:ideal|successful|right|selected|preferred|qualified|perfect)\s+"
    r"(?:candidate|applicant|person|individual|hire|engineer|developer)s?\b(?!\s+(?:will be (?:subject|"
    r"required to (?:undergo|pass|complete|provide)|contacted|notified|asked)|must (?:pass|undergo)))",
    r"\b(?:candidates?|applicants?)\s+(?:must|should|need to|are expected|is expected|are required|"
    r"is required)\s+(?!(?:to\s+)?(?:pass|undergo|complete|submit|provide|send|apply)\b)",
    # Indonesian
    r"\b(?:kami|perusahaan(?:\s+kami)?)\s+(?:sedang\s+|saat ini\s+|tengah\s+)?(?:mencari|membutuhkan|"
    r"membuka|merekrut)\b",
    r"\b(?:sedang|tengah)\s+(?:mencari|membutuhkan|merekrut)\b|\b(?:dibutuhkan|dicari)\b",
    # "Kami mengutamakan kandidat yang ...", "Kami berharap kandidat dapat ..."
    r"\b(?:kami|perusahaan(?:\s+kami)?)\s+(?:sangat\s+|lebih\s+|akan\s+)?(?:mengutamakan|mengharapkan|"
    r"berharap|menantikan|menyukai|memprioritaskan)\b[^.]{0,40}?\b(?:kandidat|pelamar|calon|individu|"
    r"seseorang|sosok|talenta)\b",
    r"\b(?:kandidat|calon karyawan|pelamar)\s+(?:yang\s+)?(?:ideal|harus|wajib|diharapkan|dituntut)\b")


def _offer_only(rx: re.Pattern, offer: re.Pattern, t: str) -> bool:
    """True when every "you will ..." / "Anda akan ..." of the sentence is an
    offer or a step of the hiring process (or there is none)."""
    return all(offer.match(t, m.end()) for m in rx.finditer(t))


def _duty(t: str) -> bool:
    return bool(_DUTY_START.match(t) or _DUTY_CONTENT.search(t) or _DUTY_INSIDE.search(t)
                or _DUTY_JOINED.search(t) or _DUTY_AFTER_HEADER.search(t)
                or not _offer_only(_YOU_WILL, _OFFER_AFTER_YOU, t)
                or not _offer_only(_ANDA_AKAN, _OFFER_AFTER_ANDA, t))


def states_duty(text: str) -> bool:
    """The guard of the content rules: the sentence states a duty or a
    requirement of the candidate (it opens with a work verb, says what the
    candidate will do, or names what the candidate must have or work with)."""
    return _duty(_prep(text))


def introduces_candidate(text: str) -> bool:
    """The second guard, for the softer rules: the sentence introduces who is
    sought or what the role is ("we are looking for", "in this role")."""
    return bool(_CANDIDATE_FRAME.search(_prep(text)))


@dataclass(frozen=True)
class ContentRule:
    name: str
    zone: str                       # company | benefit | admin
    says: str                       # the rule in one plain sentence
    pattern: re.Pattern
    soft: bool                      # True: also spared by a sentence that introduces the candidate
    unless: re.Pattern | None = None   # an exception named in `says`
    also: re.Pattern | None = None     # a second cue that must be in the sentence too
    # Speed only: lower-case strings of which every alternative of `pattern`
    # contains at least one; a sentence without any of them cannot match, so
    # the pattern is not run (about half the time). `key_misses` checks that
    # this changes no decision: a test on the invented sentences, and 0 misses
    # on the 237,665 evidence sentences of run e0_pool_all_v9. Empty = always run.
    keys: tuple[str, ...] = ()


# A short lead-in clause before the subject: "At Acme, we ...", "Together, we ...",
# "Saat ini perusahaan ...".
_LEAD_IN = r"(?:[^,;:.!?]{1,60},\s*|(?:saat ini|kini|sekarang|currently|today|now|together)\s+)?"
_EMPLOYER_SUBJECT = (
    r"(?:we|we're|we've|we'll|we'd|our\s+(?:[\w-]+\s+){0,2}?(?:company|firm|organi[sz]ation|"
    r"business(?:es)?|group|clients?|customers?|partners?|brands?|products?|platforms?|services|"
    r"solutions|portfolio|founders?|leadership|teams?|people|employees|offices?|headquarters|"
    r"community|success|growth|goal|passion|journey|story|history|expertise|innovation|work|approach)|"
    r"(?:the|this)\s+company|kami|perusahaan(?:\s+(?:ini|kami))?|tim\s+kami)")

# What names the tools or methods a team works with: job content, not employer
# text ("We use Go and Kafka", "Our stack: ...", "We practise TDD and continuous
# delivery"). The exception of the employer-voice rule. A named tool
# is recognised only as a capitalised word after "with", "on", "using", "via" or
# "dengan/menggunakan" following a verb of building or running, or as two or more
# capitalised items after "in" ("in Go and Kubernetes", not "in Jakarta"): no list
# of tool names (review of EXP-038: "We work with <tools>" lines were dropped).
# A named engineering practice ("We practise TDD and continuous delivery") is also
# the exception of the mission rule ("We embrace DevOps and automated testing"); the
# rest is not, because "our culture is built on ..." would pass as a tool line.
_PRACTICE = (
    r"\bwe(?:'re| are)?\s+(?:\w+ly\s+|also\s+)?(?:practi[cs]e|practi[cs]ing|follow|following|apply|applying|"
    r"embrace|adopt|use|using|work in|work with|run|do)\s+(?:[\w-]+\s+){0,3}?(?:tdd|bdd|ci/cd|"
    r"continuous (?:integration|delivery|deployment)|agile|scrum|kanban|pair[- ]programming|"
    r"mob programming|code reviews?|devops|trunk-based|test[- ]driven|domain[- ]driven|microservices|"
    r"infrastructure as code|gitops)\b")
_CAP = r"(?-i:[A-Z][\w.+#-]*)"
_TOOLS_OR_METHODS = _rx(
    r"\bwe(?:'re| are)?\s+(?:currently\s+|mainly\s+|mostly\s+|primarily\s+|heavily\s+|"
    r"also\s+|extensively\s+)?(?:use|using|uses|utili[sz]e|leverage|code in|write (?:in|our code)|"
    r"develop (?:in|with|using|on)|build (?:with|on|using|in)|run (?:on|in)|deploy (?:on|to|with)|"
    r"rely (?:on|heavily))\b",
    r"\b(?:tech(?:nology)?|engineering|software|development|data|our|current|modern)\s+stack\b"
    r"|\bstack (?:includes|is|consists)\b|\buse of\b",
    r"\b(?:built|written|developed|implemented|powered|running)\s+(?:with|in|using|on)\b",
    # the team's tools are job content: "Our engineering team uses Go and Kafka"
    r"\b(?:our|the)\s+(?:[\w-]+\s+){0,2}?teams?\s+(?:uses|use|works with|builds with)\b",
    # "using" a named product: "we maintain a data lake using <Product>"
    r"(?-i:\busing\s+[A-Z])",
    r"\bkami (?:\w+\s+)?(?:menggunakan|memakai)\b",
    # a verb of building or running, then the named tools: "We work with Laravel, Vue
    # and MySQL", "We ship ... with GitHub Actions", "We build APIs in Go and Kubernetes";
    # not working "closely with" people or partners, nor "with you"
    r"\bwe(?:'re| are)?\s+(?:\w+ly\s+|also\s+)?(?:work|working|ship|shipping|deploy|deploying|release|code|"
    r"coding|program|develop|developing|build|building|write|writing|create|design|maintain|run|running|"
    r"operate|test|automate)\b(?!\s+(?:closely|together|alongside|directly|hand in hand)\b)"
    r"(?:(?!collaborat|partner|closely)[^.]){0,60}?(?:\b(?:with|on|using|via)\s+(?:the\s+|a\s+)?"
    r"(?!(?i:you|us|our)\b)"
    + _CAP + r"|\bin\s+" + _CAP + r"(?:\s*,\s*|\s+and\s+|\s*/\s*)" + _CAP + ")",
    # "Our platform runs on AWS and Terraform"
    r"\b(?:platforms?|products?|services?|systems?|stack|infrastructure|applications?|apps?|software|code|"
    r"codebase|backend|frontend)\s+(?:runs?|is hosted|are hosted|is deployed|are deployed|is built|are built|"
    r"lives?)\s+(?:\w+\s+)?(?:on|in|with)\s+" + _CAP,
    # named tools introduced as such: "tools like <X>", "technologies such as <X>"
    r"\b(?:tools?|technolog(?:y|ies)|languages?|frameworks?|libraries|stack)\s+(?:like|such as|including)\s+"
    + _CAP,
    _PRACTICE,
    r"\bkami\s+(?:\w+\s+){0,2}?(?:bekerja|mengembangkan|membangun|membuat)\b[^.]{0,60}?\b(?:dengan|"
    r"menggunakan|memakai|berbasis)\s+" + _CAP)

CONTENT_RULES: tuple[ContentRule, ...] = (
    ContentRule(
        "ai_in_hiring", "admin",
        "A sentence that says AI or automated tools are used on the applications or in the hiring "
        "process goes to the admin zone.",
        _rx(r"\b(?:ai|artificial intelligence|automated|algorithmic)\b[^.]{0,120}\b(?:hiring|recruit\w*|"
            r"selection process|applications?|applicants?|candidates?|resumes?|cvs?|interviews?|"
            r"screening|recruiters?)\b",
            r"\b(?:hiring|recruit\w*|selection|applications?|applicants?|candidates?|resumes?|cvs?|"
            r"interviews?|screening|recruiters?)\b[^.]{0,120}\b(?:ai|artificial intelligence|automated "
            r"(?:tools?|systems?|decision\w*)|algorithmic)\b",
            r"\b(?:kecerdasan buatan|ai)\b[^.]{0,120}\b(?:rekrutmen|seleksi|lamaran|pelamar|kandidat)\b"),
        soft=False,
        # ... and says it is used on them: a duty to BUILD such tools has none of these
        also=_rx(r"\b(?:may|might|will|can|could|is|are|we)\s+(?:also\s+|be\s+|being\s+|sometimes\s+|only\s+|"
                 r"solely\s+)*(?:use|used|uses|utili[sz]e[sd]?|employ(?:ed)?|leverage[sd]?|assist|support)\b",
                 r"\bhiring decisions?\b|\bhuman (?:judg(?:e)?ment|review|oversight|decision)",
                 r"\b(?:digunakan|menggunakan)\b"),
        keys=(" ai", "artificial intelligence", "automated", "algorithmic", "kecerdasan buatan")),
    ContentRule(
        "personal_data", "admin",
        "A sentence about how the applicant's personal data is collected or used, or that points to "
        "a privacy notice, goes to the admin zone.",
        _rx(r"\b(?:our|the|this|see|read|consult|review|applicant|candidate|recruitment|job applicant)\s+"
            r"privacy (?:notice|policy|statement)\b",
            r"\b(?:your|applicants?'?|candidates?'?) personal (?:data|information|details)\b",
            r"\bpersonal (?:data|information) (?:of|from) (?:our\s+)?(?:applicants|candidates|job seekers|you)\b",
            r"\bwe (?:may |will |also |might )?(?:need to )?(?:collect|process|use|store|retain|hold|"
            r"transfer|keep) (?:your |the |any |some )?personal (?:data|information)\b",
            r"\b(?:will|may) (?:need to )?process (?:your )?personal (?:data|information)\b",
            r"\bby (?:submitting|sending|applying|providing)\b[^.]{0,80}\b(?:consent|agree|acknowledge)",
            r"\bdata pribadi (?:anda|pelamar|kandidat)\b|\bkebijakan privasi\b"),
        soft=False,
        keys=("privacy", "personal", "by submitting", "by sending", "by applying", "by providing",
              "pribadi", "privasi")),
    ContentRule(
        "background_check", "admin",
        "A sentence that says applicants or new hires go through background, reference, criminal-"
        "record, credit or drug checks goes to the admin zone.",
        _rx(r"\bbackground (?:checks?|screenings?|investigations?|verifications?)\b",
            r"\bpre-?\s?employment (?:screenings?|checks?|tests?|medical)\b",
            r"\b(?:drug|alcohol) (?:tests?|testing|screens?|screening)\b",
            r"\breference (?:checks?|checking)\b|\bcriminal (?:records?|history|background)\b",
            r"\bcredit checks?\b",
            r"\b(?:pemeriksaan|pengecekan|verifikasi) latar belakang\b|\bskck\b"),
        soft=False,
        # ... said as a step the applicant goes through, not a bare heading merged into a list
        also=_rx(r"\b(?:subject to|requires?|required|conducts?|conducted|conducting|perform(?:s|ed)?|"
                 r"complet(?:e|ed|ion)|pass(?:ing)?|undergo|carried out|program|consent|authori[sz]e|"
                 r"prerequisite|contingent|may|will|wajib|melampirkan|menyertakan)\b"),
        keys=("background", "employment", "drug", "alcohol", "reference check", "criminal", "credit check",
              "latar belakang", "skck")),
    ContentRule(
        "fee_or_fraud", "admin",
        "A sentence that says the hiring process asks no fee or payment, or warns about recruitment "
        "fraud or unsolicited offers, goes to the admin zone.",
        _rx(r"\b(?:never|not|won't|will not|does not|do not|doesn't|don't|no)\s+(?:\w+\s+){0,3}?"
            r"(?:charges?|ask(?:s)?\s+(?:\w+\s+){0,2}?(?:for|to pay)|requests?|requires?|collects?|accepts?)\b"
            r"[^.]{0,50}"
            r"\b(?:fees?|payments?|money|deposits?|bank(?:ing)? (?:details|information))\b",
            r"\b(?:recruitment|job|employment|hiring|recruiting) (?:fraud|scams?)\b",
            r"\bfraudulent (?:job|recruit\w*|employment|offers?|postings?|emails?|messages?|recruiters?)\b",
            r"\bfraud alert\b|\b(?:be|beware|cautious|wary|aware) of (?:\w+\s+){0,3}"
            r"(?:fraud\w*|scams?|fake|unsolicited)\b",
            r"\bunsolicited (?:job\s+)?(?:offers?|resumes?|applications?|cvs?|calls?|messages?|emails?)\b",
            r"\b(?:agency|recruiter|third[- ]party|placement) fees?\b",
            r"\b(?:requested|asked) to (?:provide|make|pay|transfer) (?:a |any )?(?:payment|money|fee)",
            r"\bofficial (?:communications?|emails?|correspondence)\b[^.]{0,60}\b(?:come|sent|originate)\b",
            r"\b(?:tidak|tanpa)\s+(?:\w+\s+){0,3}?(?:dipungut|memungut|meminta|menarik|dikenakan|"
            r"mengenakan)\s+(?:\w+\s+){0,2}?(?:biaya|uang|pembayaran|imbalan)\b",
            r"\b(?:bebas|gratis|tanpa) biaya\b[^.]{0,60}\b(?:rekrut\w*|recruit\w*|seleksi|lamaran|proses)\b",
            r"\bpenipuan\b|\bwaspada\w*\b",
            r"\bdiminta (?:untuk )?(?:melakukan )?(?:pembayaran|membayar|transfer)\b"),
        soft=False,
        keys=("fee", "payment", "money", "deposit", "bank", "fraud", "scam", "fake", "unsolicited",
              "official", "biaya", "uang", "pembayaran", "imbalan", "penipuan", "waspada", "membayar",
              "transfer")),
    ContentRule(
        "equal_opportunity", "admin",
        "A sentence that states an equal-opportunity, diversity, non-discrimination or other "
        "employment policy, or offers adjustments to applicants, goes to the admin zone.",
        _rx(r"\bequal[- ](?:employment[- ])?opportunit(?:y|ies)\b|\b(?:eeo|eoe|e-verify)\b"
            r"|\baffirmative action\b",
            r"\bwithout regard (?:to|for)\b",
            r"\bregardless of (?:\w+\s+){0,2}(?:race|colou?r|religion|gender|sex|age|ethnicity|"
            r"national origin|background|disability|sexual orientation|identity)\b",
            r"\b(?:race|colou?r|religion|creed|national origin|sexual orientation|gender identity|"
            r"veteran status|marital status|disability|pregnancy|ancestry|ethnicity)\b"
            r"(?:[^.]{0,80}?\b(?:race|colou?r|religion|creed|national origin|sexual orientation|"
            r"gender identity|veteran status|marital status|disability|pregnancy|ancestry|ethnicity|"
            r"age)\b){2}",
            r"\b(?:free (?:from|of)|without|prohibits?|against|no|non-?)\s?discrimination\b"
            r"|\bdiscriminate against\b",
            r"\b(?:reasonable|workplace)\s+(?:accommodations?|adjustments?)\b",
            r"\b(?:accommodations?|adjustments?|accessibility (?:requirements?|needs))\b[^.]{0,40}"
            r"\b(?:recruitment|application|interview|hiring|selection) (?:process|stage)",
            r"\b(?:this|our) (?:\w+\s+)?policy (?:applies|covers|is designed|aims)\b",
            r"\b(?:physical|mental|sensory)\s+(?:\w+\s+){0,3}?demands\b|\bessential functions\b",
            r"\b(?:diverse|inclusive),?\s+(?:and|&)\s+(?:diverse|inclusive)\s+(?:\w+\s+)?(?:environment|"
            r"workplace|workforce|team|culture|organi[sz]ation|community|company)\b"
            r"|\binclusive (?:team |work |workplace )?(?:culture|environment|workplace)\b",
            r"\b(?:individuals?|applicants?|candidates?|people|persons?)\s+with\s+disabilit",
            r"\bdisabilit(?:y|ies)\b[^.]{0,80}\b(?:accommodat\w*|adjustments?|access needs)\b",
            # the employer's commitment, not the candidate's ("you're dedicated to building
            # inclusive systems" is a requirement)
            r"\b(?<!you're )(?<!you are )(?<!youre )(?:(?:deeply|strongly|fully|firmly|truly)\s+)?"
            r"(?:committed|dedicated|proud|pledge)\s+to\b[^.]{0,80}"
            r"\b(?:divers\w*|inclusi\w*|equal\w*|equit\w*|belonging)"
            r"|\bcommitment\s+to\b[^.]{0,80}\b(?:divers\w*|inclusi\w*|equal\w*|equit\w*|belonging)",
            r"\b(?:decisions|hiring|employment)\b[^.]{0,60}\bbased (?:solely |only )?on merit\b",
            r"\b(?:wide |broad |rich )?(?:range|variety|mix|tapestry) of (?:\w+\s+){0,2}?(?:perspectives|"
            r"backgrounds|identities)\b",
            r"\b(?:we|our company|our organi[sz]ation)\s+(?:\w+\s+)?(?:celebrate|value|embrace|welcome|"
            r"champion|encourage|believe in)\b[^.]{0,60}\b(?:divers\w*|inclusi\w*|equal\w*|equit\w*|"
            r"applications from|all backgrounds|indigenous)",
            r"\bindigenous (?:peoples?|australians|communities)\b|\btraditional (?:custodians|owners)\b",
            r"\bkesempatan (?:kerja )?yang (?:sama|setara)\b",
            r"\btanpa (?:memandang|membedakan|diskriminasi)\b|\btidak (?:membedakan|mendiskriminasi)\b",
            r"\bpenyandang disabilitas\b|\bkeberagaman\b"),
        soft=False,
        keys=("equal", "eeo", "eoe", "e verify", "affirmative", "regard", "race", "colo", "religion",
              "creed", "national origin", "sexual orientation", "gender identity", "veteran", "marital",
              "disabilit", "pregnan", "ancestry", "ethnic", "discriminat", "accommodat", "adjustment",
              "accessibility", "policy", "divers", "inclusi", "equit", "belonging", "applications from",
              "all backgrounds", "indigenous", "traditional", "kesempatan", "memandang", "membedakan",
              "diskriminasi", "keberagaman", " demands ", "essential functions", " merit ",
              "perspectives", "backgrounds", "identities")),
    ContentRule(
        "apply_or_contact", "admin",
        "A sentence that asks the reader to apply, to join, or to send a CV, or that points to where "
        "to apply or whom to contact, goes to the admin zone.",
        _rx(r"\bapply (?:now|today|here|online|immediately|asap|right away|directly|via|through|at|by|for (?:this|"
            r"the|our|any) (?:role|position|job|vacancy|opening|positions))\b|\bapply\b[^.]{0,40}\btoday\b",
            r"\b(?:send|submit|email|e-mail|forward|upload)\s+(?:us\s+)?(?:your\s+|an?\s+|the\s+)?"
            r"(?:updated\s+|latest\s+)?(?:cv|c\.v\.|resume|résumé|application|portfolio|cover letter)s?\b",
            r"\binterested (?:candidates|applicants|parties|individuals|talents?)\b",
            # "if you are interested", not "if you are interested in <a topic>, you will ..."
            r"\bif (?:you are|you're|you were) interested\b(?!\s+in\s+(?!(?:this|the|our|joining|applying|"
            r"working (?:with|for|at) us)\b))|\bif (?:this|that) (?:sounds like you|is you|interests you)\b",
            r"\b(?:don't|do not) hesitate to (?:apply|contact|reach)\b",
            r"\bwe(?:'d| would) love to (?:hear from|meet|talk to|receive)\b"
            r"|\blook(?:ing)? forward to (?:hearing from|receiving|meeting|your application|reviewing your)\b",
            r"\bshort-?listed (?:candidates|applicants)\b|\bonly (?:successful|selected|qualified) "
            r"(?:candidates|applicants)\b",
            r"\b(?:candidates|applicants)\s+(?:can|may|must|should|need to)\s+(?:only\s+)?apply\b"
            r"|\b(?:candidates|applicants)\s+(?:will|may)\s+be\s+(?:contacted|notified|invited)\b"
            r"|\breferral (?:program|programme|scheme)\b",
            r"\bjoin (?:us|our (?:\w+\s+){0,2}?(?:team|family|journey|mission|company|community|squad|"
            r"crew)|a (?:\w+\s+){0,3}?(?:team|company|business|place|community|organi[sz]ation|family) "
            r"(?:that|where|of|which|who|powered|dedicated|committed))\b",
            # an invitation ("join us and be part of", "to be part of"), not "you'll be part of a team that ..."
            r"(?:^|\b(?:to|and|come|want to)\s+)be (?:a )?part of (?:our|a|an|the) (?:\w+\s+){0,3}?(?:team|"
            r"family|journey|story|mission|growth|company|community|organi[sz]ation|revolution|future)\b",
            r"\b(?:invite|inviting|welcome|encourage) you to (?:join|apply|be part)\b",
            r"\bclick (?:on )?(?:the )?(?:apply|link|button|here)\b",
            r"\bto apply(?:\s+for\s+(?:this|the)\s+(?:role|position|job|vacancy))?\s*(?:,|:|please\b|"
            r"send\b|visit\b|click\b|simply\b)",
            r"\bplease (?:visit|see|refer to|consult|contact|reach out|email|call)\b"
            r"|\bfor (?:more|further|additional) (?:information|details|info)\b|\blearn more (?:at|about|on|"
            r"here)\b|\bvisit (?:our|us at|the) (?:\w+\s+)?(?:website|careers?|site|page)\b",
            r"https?://|\bwww\.|\b[\w.+-]+@[\w-]+\.[\w.]+\b",
            r"\b(?:segera\s+)?(?:kirim|kirimkan|kirimkanlah|lampirkan)\s+(?:\w+\s+){0,2}?(?:cv|lamaran|"
            r"surat lamaran|berkas|resume|portofolio|portfolio|daftar riwayat hidup)\b",
            r"\blamar(?:lah)? (?:sekarang|segera)\b|\bsegera (?:lamar|daftar|apply|kirim)\w*\b"
            r"|\bdaftar(?:kan diri)? (?:sekarang|segera)\b",
            r"\bbergabung(?:lah)? (?:bersama|dengan) (?:kami|tim kami)\b|\b(?:ayo|mari) bergabung\b",
            r"\b(?:jika|apabila|bila) (?:anda )?(?:tertarik|berminat)\b|\b(?:yang|bagi yang) berminat\b",
            r"\bhanya (?:kandidat|pelamar|calon) (?:yang )?(?:terpilih|lolos|memenuhi|sesuai)\b",
            r"\buntuk informasi (?:lebih lanjut|selengkapnya)\b|\bhubungi kami\b"),
        soft=True,
        keys=(" apply ", " send ", " submit ", " email ", " e mail ", " forward ", " upload ",
              " interested ", " sounds like you ", " is you ", " interests you ", " hesitate ", " love to ",
              " forward to ", " shortlisted ", " short listed ", " only successful ", " only selected ",
              " only qualified ", " join us", " join our ", " join a ", " be part of ", " be a part of ",
              " you to join ", " you to apply ", " you to be part ", " click ", " to apply ",
              " please visit ", " please see ", " please refer to ", " please consult ", " please contact ",
              " please reach out ", " please email ", " please call ", " more information ",
              " further information ", " additional information ", " more details ", " further details ",
              " additional details ", " more info ", " further info ", " additional info ", " learn more ",
              " contacted ", " notified ", " invited ", " referral ",
              " visit our ", " visit us ", " visit the ", "http", " www ", "@", " kirim", " lampirkan ",
              " lamar", " segera ", " daftar", " bergabung", " tertarik ", " berminat ", " hanya ",
              " untuk informasi ", " hubungi kami ")),
    ContentRule(
        "benefit_offer", "benefit",
        "A sentence that offers pay, insurance, leave, bonuses, perks, flexible work or growth "
        "opportunities to the employee goes to the benefit zone.",
        _rx(r"\b(?:competitive|attractive|market[- ]rate|excellent|generous|comprehensive|great|flexible|"
            r"holistic)\s+(?:\w+\s+){0,2}?(?:salary|salaries|pay|compensation|remuneration|package|benefits?|"
            r"perks|rewards|bonus(?:es)?|stock|equity)\b",
            # a benefit named as a label or a line of its own ("Continuous learning: ...",
            # "Professional development"), and the career as an offer
            r"\b(?:continuous learning|career growth|career development|professional development|learning "
            # (not a label that heads a requirement: "Continuous learning: commitment to staying
            # updated ..." asks for a trait; review of EXP-038)
            r"(?:and|&) development|well-?being)\s*:(?!\W*(?:an?\s+)?(?:commitment|desire|willingness|"
            r"eagerness|passion|ability|drive|curiosity|hunger|keen|eager|willing|stay|staying|keep|keeping|"
            r"continuously|constantly|proactive\w*|self-motivated|self-driven)\b)"
            r"|^(?:professional|personal|career)\s+(?:development|"
            r"growth)(?:\s+(?:and|&)\s+\w+)?\W*$",
            r"\b(?:base|annual|monthly)\s+(?:salary|pay|compensation)\b|\bsalary (?:range|band|between)\b"
            r"|\bpay (?:range|band|transparency)\b",
            r"(?:\b(?:usd|sgd|aud|myr|idr|rp)\.?|[$€£])\s?\d[\d,.]*\s?(?:k|m|million|juta)?\s*(?:-|–|—|to|"
            r"s/d|sampai)\s*(?:(?:usd|sgd|aud|myr|idr|rp)\.?|[$€£])?\s?\d",
            # (not insurance as the business domain of the work: "health insurance claims
            # processing systems"; review of EXP-038)
            r"\b(?:health|medical|dental|vision|life|accident)\s+(?:and\s+\w+\s+)?(?:insurance|coverage|"
            r"cover|plans?|benefits?)\b(?!\s+(?:claims?|underwriting|domain|industry|systems?|platforms?|"
            r"polic(?:y|ies)|administration|products?|compan(?:y|ies)|sector|business|software|applications?|"
            r"data|processing|core|carriers?|providers?)\b)|\bhealth\s?care (?:benefits?|plan|coverage)\b",
            r"\b(?:paid|annual|parental|maternity|paternity|sick|vacation|study)\s+(?:time off|leaves?|"
            r"holidays?|vacation|days off)\b|\bpto\b|\b\d+\s+days? (?:of )?(?:annual |paid )?"
            r"(?:leave|holidays?|vacation|pto)\b",
            r"\b401\s?\(?k\)?|\bpension (?:plan|scheme|fund|contributions?)\b|\bretirement (?:plan|savings|"
            r"benefits?|contributions?|scheme)\b|\b(?:stock options?|esop|rsus?|equity (?:grants?|package))\b",
            r"\b(?:performance|annual|year-end|sign-on|signing|referral|yearly|quarterly)\s+bonus(?:es)?\b"
            r"|\b13th[- ]month\b",
            r"\b(?:gym|fitness)\s+(?:membership|allowance|reimbursement|subsidy)\b|\bwellness (?:programs?|"
            r"allowance|benefits?|budget|stipend|days?)\b|\bwell-?being (?:programs?|benefits?|allowance)\b",
            r"\bfree (?:lunch|lunches|meals?|snacks?|food|coffee|drinks|breakfast|dinner|parking|shuttle)\b",
            r"\b(?:meal|transport(?:ation)?|internet|phone|mobile|home[- ]office|learning|education|"
            r"training|book|conference|certification|wfh|remote work)\s+(?:allowance|stipend|budget|"
            r"reimbursement|subsidy)\b|\btuition (?:reimbursement|assistance)\b",
            r"\bflexible (?:working |work )?(?:hours|schedules?|arrangements?|time|location)\b"
            r"|\bwork[- ]life balance\b",
            r"\b(?:career|professional|personal)\s+(?:growth|development|progression|advancement)\s+"
            r"(?:opportunit\w*|path\w*|programs?|plans?|budget)\b|\b(?:growth|development|learning|career|"
            r"advancement)\s+opportunit\w*",
            # growth of the employee, not "the opportunity to develop scalable systems"
            r"\bopportunit(?:y|ies) (?:for|to) (?:\w+\s+){0,2}?(?:grow\w*|learn\w*|advance\w*|progress\w*|"
            r"upskill\w*)\b|\bopportunit(?:y|ies) (?:for|to) (?:develop (?:yourself|your|professionally|"
            r"personally|new skills)|(?:\w+\s+)?(?:development|growth|advancement)\b(?!\s+(?:teams?|work|"
            r"process\w*|of|projects?|cycles?)))",
            r"\bcareer[- ](?:advancing|advancement|growth|progression)\b",
            r"\b(?:our|we)\s+(?:\w+\s+){0,2}?(?:backing|support|encouragement|investment)\s+(?:to|in|for)\s+"
            r"(?:develop|grow|learn|explore|your)\b",
            r"\b(?:relocation|visa) (?:assistance|support|package|sponsorship)\b|\bemployee (?:discounts?|"
            r"assistance program|stock|benefits?|perks|wellness)\b",
            # not "join a team building the core platforms"
            # (not "team-building skills", a requirement; review of EXP-038)
            r"\bteam-?building\b(?!\s+(?:skills?|abilit(?:y|ies)|experience|capabilit\w*))"
            r"|\bteam building (?:activities|events?|budget|sessions?|"
            r"days?|trips?)\b|\bteam[- ]?(?:bonding|outings?|offsites?|lunches|dinners)\b|\bcompany "
            r"(?:trips?|outings?|retreats?|parties)\b|\bhappy hours?\b",
            r"\b(?:we|you(?:'ll| will)?|you can)\s+(?:also\s+)?(?:offer|provide|get|receive|enjoy|"
            r"be entitled to|be eligible for|have access to)\b[^.]{0,60}\b(?:benefits?|perks|insurance|"
            r"leave|bonus(?:es)?|allowances?|salary|package|holidays|vacation|discounts?|stipends?)\b",
            r"\bour (?:\w+\s+){0,2}?(?:benefits|perks|rewards)\b|\bbenefits (?:package|include|including|"
            r"such as)\b|\btotal rewards\b",
            # Indonesian
            r"\bgaji (?:pokok\s+)?(?:yang\s+)?(?:kompetitif|menarik|sesuai|di atas|umr|ump|\d)|\bbpjs\b"
            r"|(?<!industri )(?<!sistem )(?<!aplikasi )(?<!produk )(?<!bisnis )(?<!perusahaan )(?<!bidang )"
            r"\basuransi\b(?!\s+(?:klaim|sistem|aplikasi|produk|industri|bisnis|core)\b)|\btunjangan\b|\bthr\b|\bbonus (?:tahunan|kinerja|bulanan|proyek|project)\b",
            # "jenjang karir" alone is the job-level field of a job board ("Jenjang Karir:
            # Staf"); offered, it says so ("jenjang karir yang jelas")
            r"\bcuti (?:tahunan|melahirkan|\d)|\bjenjang kari[e]?r\s+yang\b|\b(?:pengembangan|peningkatan) "
            r"(?:kari[e]?r|diri)\b",
            r"\blingkungan kerja yang (?:\w+\s+)?(?:nyaman|menyenangkan|dinamis|kekeluargaan|positif|"
            r"profesional|kondusif|suportif|supportif|sehat|kolaboratif|asyik)\b",
            r"\bkesempatan (?:untuk )?(?:berkembang|belajar|mengembangkan diri)\b|\buang (?:makan|transport"
            r"|lembur|bensin|pulsa)\b|\binsentif\b|\bmakan siang\b"),
        soft=True,
        keys=(" salar", " pay ", " compensation ", " remuneration ", " package ", " benefit", " perks ",
              " rewards ", " bonus", " stock ", " equity ", " usd", " sgd", " aud", " myr", " idr", " rp",
              "$", "€", "£", " insurance ", " coverage ", " cover ", " plan ", " plans ", " time off ",
              " leave ", " leaves ", " holiday", " vacation ", " days off ", " pto ", " 401", " pension ",
              " retirement ", " esop ", " rsu", " 13th month ", " gym ", " fitness ", " wellness ",
              " well being ", " wellbeing ", " free ", " allowance", " stipend", " budget ",
              " reimbursement ", " subsidy ", " tuition ", " flexible hours ", " flexible working ",
              " flexible work ", " flexible schedul", " flexible arrangement", " flexible time ",
              " flexible location ", " life balance ", " opportunit", " path", " program ", " programs ",
              " career advancing ", " career advancement ", " career growth ", " career progression ",
              " backing ", " support to ", " support in ", " support for ", " encouragement ",
              " investment ", " relocation ", " visa ", " employee discount", " employee assistance ",
              " employee stock ", " employee perks ", " employee wellness ", " teambuilding ",
              " team building ", " team bonding", " teambonding", " team outing", " teamouting",
              " team offsite", " teamoffsite", " team lunches", " teamlunches", " team dinners",
              " teamdinners", " company trip", " company outing", " company retreat", " company parties ",
              " happy hour", " discount", " gaji ", " bpjs ", " asuransi ", " tunjangan ", " thr ",
              " cuti ", " jenjang ", " pengembangan kari", " pengembangan diri ", " peningkatan kari",
              " peningkatan diri ", " lingkungan kerja yang ", " kesempatan ", " uang ", " insentif ",
              " makan siang ", " continuous learning ", " career growth ", " career development ",
              " professional development ", " learning and development ", " learning & development ",
              " personal development ", " professional growth ", " personal growth ")),
    ContentRule(
        "growth_offer", "benefit",
        "A sentence that offers the reader growth of their own skills, knowledge or career ('you'll "
        "build the skills you want', 'Develop your skills in ...', a career path) goes to the benefit "
        "zone, unless that growth is asked of the candidate as a trait ('a desire to grow your "
        "expertise').",
        # a duty to develop OTHERS' skills opens with a work verb or names them ("their
        # skills") and is not matched
        # knowledge, expertise and a network count only as "your (own)": "expand the
        # network of sensors" is work (review of EXP-038)
        _rx(r"\b(?:develop|build|grow|expand|sharpen|hone|broaden|deepen|strengthen|advance|accelerate|"
            r"boost|elevate)\s+(?:(?:the\s+|your\s+|new\s+)(?:own\s+)?(?:skills?|careers?|potential)|"
            r"your\s+(?:own\s+)?(?:knowledge|expertise|network))\b|\bdevelop yourself\b"
            r"|\bbuild (?:a |your )?careers?\b",
            # offered, not asked for ("a drive for self-development" is a requirement)
            r"\bcontinuous (?:professional|personal) development\b|\bcareer path(?:s|ing|ways?)?\b"
            r"|\b(?:opportunit\w*|support|budgets?|programs?|resources)\s+(?:for|of)\s+self[- ]development\b",
            r"\b(?:mengembangkan|meningkatkan|mengasah|memperluas)\s+(?:diri\b|(?:kari[e]?r|keahlian|"
            r"keterampilan|skill|potensi|wawasan)\s+(?:anda|kamu)\b)"),
        soft=True,
        unless=_rx(r"\b(?:desire|keen|eager|eagerness|willing|willingness|motivat\w+|drive|hunger|hungry|"
                   r"passion|passionate|commitment|committed|ambition)\s+(?:to|for)\s+(?:continuously\s+|"
                   r"constantly\s+|always\s+|further\s+)?(?:develop|build|grow|expand|sharpen|hone|broaden|"
                   r"deepen|strengthen|advance|learn|improve|upskill)\w*\b"),
        keys=(" skill", " career", " potential ", " knowledge ", " expertise ", " network ", " yourself ",
              " continuous professional ", " continuous personal ", " self development ", " diri ",
              " karir ", " karier ", " keahlian ", " keterampilan ", " potensi ", " wawasan ")),
    ContentRule(
        "company_profile", "company",
        "A sentence that describes a company as an organisation (what kind of firm it is, how big or "
        "old, where it is based, where it operates, who its clients are) goes to the company zone.",
        # not "you are a team player", "who is a natural leader"
        _rx(r"(?<!you )(?<!who )\b(?:is|are|was|has been)\s+(?:a|an|the|one of the)\s+(?:[\w'&-]+\s+){0,5}?"
            r"(?:company|companies|firm|provider|providers|leaders?\s+(?:in|of|among|across)|startup|"
            r"start-up|corporation|enterprise|organi[sz]ation|consultancy|agency|conglomerate|partner|"
            r"(?<!team )player|employer|brand|retailer|manufacturer|bank|institution|marketplace|unicorn|"
            r"subsidiary|software house|vendor|integrator|innovator|pioneer|powerhouse)\b",
            r"\b(?:is|are)\s+(?:the\s+)?(?:world's|asia's|indonesia's|europe's|america's|australia's|"
            r"singapore's|region's|country's|nation's)\s+(?:\w+\s+)?(?:largest|leading|biggest|first|"
            r"fastest|most|top|premier|number one)\b",
            r"\b(?:founded|established|incorporated|headquartered)\s+in\s+(?:[\w,.'-]+\s+){0,3}?"
            r"(?:in\s+)?(?:19|20)\d\d\b|\bheadquartered in\b|\bsince (?:19|20)\d\d\b",
            r"\b(?:offices|operations|presence|hubs) (?:in|across) (?:over |more than )?\d+",
            r"\b(?:\d[\d,.]*\+?|thousands of|tens of thousands of|hundreds of thousands of)\s+"
            r"(?:employees|team members|staff|professionals|consultants|people|engineers|experts|talents)"
            r"\s+(?:in|across|worldwide|globally|around|from)\b",
            r"\bin (?:over |more than )?\d+\s+(?:countries|markets|nations|territories)\b",
            r"\b(?:our|its) (?:clients?|customers?|partners) (?:include|range|span|are|across)\b"
            r"|\btrusted by\b",
            r"\b(?:delivers|provides|offers)\s+(?:a\s+|an\s+)?(?:\w+\s+){0,2}?(?:portfolio|range|suite)\s+of\b",
            # Indonesian
            r"\b(?:adalah|merupakan)\s+(?:sebuah\s+|salah satu\s+)?(?:perusahaan|startup|start-up|penyedia|"
            r"grup|kelompok usaha|situs|platform|lembaga|institusi|bank|konsultan|distributor|produsen|"
            r"pemimpin|pelopor|software house)\b",
            r"\bbergerak (?:di|dalam) bidang\b|\b(?:didirikan|berdiri) (?:pada |sejak )?(?:tahun )?"
            r"(?:19|20)\d\d\b|\bsejak (?:tahun )?(?:19|20)\d\d\b|\b(?:berkantor pusat|berpusat) di\b",
            r"\bsalah satu (?:perusahaan|penyedia|pemimpin|pelopor|startup|bank)\b|\bterkemuka di\b"),
        soft=True,
        keys=(" is a ", " is an ", " is the ", " is one ", " are a ", " are an ", " are the ", " are one ",
              " was a ", " was an ", " was the ", " was one ", " been a ", " been an ", " been the ",
              " been one ", " world s ", " asia s ", " indonesia s ", " europe s ", " america s ",
              " australia s ", " singapore s ", " region s ", " country s ", " nation s ", " founded ",
              " established ", " incorporated ", " headquartered ", " since 19", " since 20",
              " offices in ", " offices across ", " operations in ", " operations across ", " presence in ",
              " presence across ", " hubs in ", " hubs across ",
              *(f" {n} {w} " for n in ("employees", "team members", "staff", "professionals",
                                       "consultants", "people", "engineers", "experts", "talents")
                for w in ("in", "across", "worldwide", "globally", "around", "from")),
              " countries ", " markets ", " nations ", " territories ", " our client", " its client",
              " our customer", " its customer", " our partners ", " its partners ", " trusted by ",
              " adalah ", " merupakan ", " bergerak ", " didirikan ", " berdiri ", " sejak ", " berkantor ",
              " berpusat ", " salah satu ", " terkemuka di ", " portfolio of ", " range of ", " suite of ")),
    ContentRule(
        "mission_culture", "company",
        "A sentence that states the company's mission, vision, values or culture, or a slogan about "
        "changing the world, goes to the company zone, unless it names an engineering practice the "
        "team follows ('we embrace TDD').",
        _rx(r"\b(?:our|its|their) (?:\w+\s+){0,2}?(?:mission|vision|values|culture|ethos|"
            r"philosophy|principles|beliefs|commitment|ambition|heritage)\b",
            # words that also modify a noun ("our legacy MDM tool", "our general purpose
            # assistant") count only where no noun follows (review of EXP-038)
            r"\b(?:our|its|their) (?:\w+\s+){0,2}?(?:purpose|dna|promise|story|legacy)\b(?=\s*(?:[.,;:!?)–—]|$)"
            r"|\s+(?:is|are|was|has|have|had|began|begins|started|remains?|lies|drives?|guides?|of|to|and|in|"
            r"we|that|which|continues?)\b)",
            # (not the object of a verb of building it: "..., fostering a culture of
            # accountability" is part of a duty; review of EXP-038)
            r"(?<!foster )(?<!fosters )(?<!fostering )(?<!build )(?<!builds )(?<!building )(?<!create )"
            r"(?<!creates )(?<!creating )(?<!promote )(?<!promotes )(?<!promoting )(?<!cultivate )"
            r"(?<!cultivating )(?<!nurture )(?<!nurturing )(?<!champion )(?<!championing )(?<!drive )"
            r"(?<!driving )(?<!establish )(?<!establishing )(?<!shape )(?<!shaping )(?<!maintain )"
            r"(?<!maintaining )(?<!instill )(?<!instilling )\ba culture (?:that|where|of)\b"
            r"|\bthe way we (?:work|deliver|build|do|serve|operate|think|"
            r"live)\b|\b(?:workplace|environment|culture|place) where (?:our\s+)?(?:employees|everyone|people|"
            r"you|all)\b",
            r"\b(?:mission|vision|purpose) (?:is|has always been) to\b|\bexists? to\b|\bon a mission to\b",
            r"\bwe (?:strongly |truly |firmly |deeply |all )?(?:believe|value|care|celebrate|embrace|"
            r"cherish|are passionate|are proud|pride ourselves|strive|aim|aspire|love|thrive|exist|live by|"
            r"stand for|champion|lead with)\b",
            r"\btogether,? we\b|\bwhen we\b|\b(?:great|best|better|happy) place to work\b|\blife at\b"
            r"|\bat the heart of (?:everything|what) we\b|\beverything we do\b"
            r"|\bwho we are\b(?!\s+(?:looking|seeking|searching|hiring))",
            r"\b(?:make|making|create|creating|have|having|drive|driving)\s+(?:a\s+|an\s+)?(?:(?:real|"
            r"positive|lasting|meaningful|big|bigger|global|significant)\W+)*(?:difference|"
            r"impact|change)\s+(?:in|on|for)\s+(?:the\s+|our\s+)?(?:world|society|people's lives|lives|"
            r"communities|planet|humanity|future|customers,? our communities)\b",
            r"\bbetter (?:working )?world\b|\b(?:shape|shaping|change|changing) the (?:future|world)\b",
            r"\b(?:visi|misi|budaya|nilai-nilai) (?:kami|perusahaan)\b|^(?:visi|misi)\b|\bkami\s+"
            r"(?:\w+\s+){0,2}?(?:percaya|yakin|berkomitmen|bangga|berupaya|berusaha|bertekad|menjunjung)\b"),
        soft=True,
        unless=_rx(_PRACTICE),
        keys=(" mission ", " vision ", " values ", " culture ", " purpose ", " ethos ", " dna ",
              " philosophy ", " principles ", " beliefs ", " promise ", " commitment ", " ambition ",
              " story ", " heritage ", " legacy ", " exist to ", " exists to ", " believe ", " value ",
              " care ", " celebrate ", " embrace ", " cherish ", " passionate ", " proud ", " pride ",
              " strive ", " aim ", " aspire ", " love ", " thrive ", " exist ", " live by ", " stand for ",
              " champion ", " lead with ", " together we ", " when we ", " place to work ", " life at ",
              " heart of ", " everything we do ", " who we are ", " world ", " society ", " lives ",
              " communities ", " planet ", " humanity ", " future ", " visi ", " misi ", " budaya ",
              " nilai nilai ", " kami ", " the way we ", " where our ", " where everyone ",
              " where employees ", " where people ", " where you ", " where all ")),
    ContentRule(
        "employer_voice", "company",
        "A sentence whose subject is the employer ('we', 'our company', 'our team', 'the company', "
        "'kami', 'perusahaan') describes the employer, not the candidate, and goes to the company "
        "zone, unless it names the tools or methods the team works with ('we use', 'our stack').",
        _rx(rf"^{_LEAD_IN}{_EMPLOYER_SUBJECT}\b",
            r"^at\s+[\w&.' -]{1,40}?\s+(?:we|kami)\b",
            r"(?:[,;:.!?–—]|\s-)\s+(?:and\s+|so\s+|here\s+)?(?:we|we're|we've|we'll|kami)\s+\w",
            # what the employer makes, as the subject: "the solutions we build help ..."
            r"\b(?:the|our)\s+(?:\w+\s+){0,2}?(?:solutions|products|services|platforms?|technology|"
            r"technologies|software|work)\s+we\s+(?:build|create|make|deliver|provide|offer|develop|design|do)\b"),
        soft=True,
        unless=_TOOLS_OR_METHODS),
)
RULE_NAMES = tuple(r.name for r in CONTENT_RULES)
GUARD_SAYS = ("A sentence that states a duty or a requirement of the candidate (it opens with a work "
              "verb, also where list items were joined without a mark, says what the candidate will do, "
              "must have or will work with) is never moved; the softer rules also spare a sentence that "
              "introduces the candidate ('we are looking for', 'the ideal candidate', 'in this role', "
              "'kami mencari').")
# Why a sentence a rule matched was kept: the rule's own stated exception, a
# stated duty or requirement, or (softer rules only) a sentence introducing the
# candidate.
SPARED_BY = ("exception", "duty", "candidate")


def content_rule(text: str, disabled: tuple[str, ...] | frozenset = ()
                 ) -> tuple[ContentRule | None, tuple[str, str] | None]:
    """The first content rule that moves this sentence and None, or None and
    (name of the first rule that matched but was stopped, one of SPARED_BY),
    or None and None when no rule matches."""
    t = _prep(text)
    tk = _key_text(t)
    duty = frame = None
    spared = None
    for rule in CONTENT_RULES:
        if (rule.name in disabled or (rule.keys and not any(k in tk for k in rule.keys))
                or not rule.pattern.search(t)
                or (rule.also is not None and not rule.also.search(t))):
            continue
        if rule.unless is not None and rule.unless.search(t):
            spared = spared or (rule.name, "exception")
            continue
        if duty is None:
            duty = _duty(t)
        if duty:
            spared = spared or (rule.name, "duty")
            continue
        if rule.soft:
            if frame is None:
                frame = bool(_CANDIDATE_FRAME.search(t))
            if frame:
                spared = spared or (rule.name, "candidate")
                continue
        return rule, None
    return None, spared


def key_misses(texts) -> list[tuple[str, str]]:
    """(rule name, text) for every sentence whose pattern matches although its
    keys are absent: such a sentence would be skipped. Must be empty."""
    out = []
    for text in texts:
        t = _prep(text)
        tk = _key_text(t)
        for rule in CONTENT_RULES:
            if rule.keys and rule.pattern.search(t) and not any(k in tk for k in rule.keys):
                out.append((rule.name, text))
    return out


def content_zone(text: str, disabled: tuple[str, ...] = ()) -> tuple[str, str] | None:
    """(zone, rule name) when a content rule moves the sentence, else None."""
    rule, _ = content_rule(text, frozenset(disabled))
    return (rule.zone, rule.name) if rule else None


# Where a segment of a merged line starts: after a sentence mark, a dash or bullet
# between spaces, or where a capitalised item follows a lower-case word with no
# mark at all ("... Agile methodologies Again, we work only with ...").
_SEGMENT_START = re.compile(r"[.!?;:]\s+|\s[-–—•▪●|]\s+|(?<=[a-z0-9)\]]) (?=[A-Z])")
# List material: separators of items (commas, semicolons, slashes, bullets) and
# items joined without a mark.
_LIST_SEPARATOR = re.compile(r"[,;/•▪●|]|(?<=[a-z0-9)\]]) (?=[A-Z])")
MIN_LIST_ITEMS = 2           # separators the text before the cut must hold


def cut_point(text: str, disabled: tuple[str, ...] | frozenset = (),
              min_prefix: int = 80, lookback: int = 60) -> int | None:
    """For a sentence a content rule moves: the offset in `text` before which
    its evidence is kept, or None to drop the whole sentence.

    The cut is the start of the segment that holds the earliest rule trigger:
    the last sentence mark, dash, bullet or join of items (a capitalised word
    right after a lower-case one) within `lookback` characters before it.
    It is made only when there is one, when it is at least `min_prefix` characters
    into the normalised sentence, the text before it holds list material (at
    least MIN_LIST_ITEMS separators of items) and no content rule moves that
    text on its own. The guard has already judged the whole line: a stated
    duty keeps all of it."""
    disabled = frozenset(disabled)
    t, where = _prep_map(text)
    tk = _key_text(t)
    starts = [m.start() for rule in CONTENT_RULES
              if rule.name not in disabled and (not rule.keys or any(k in tk for k in rule.keys))
              for m in [rule.pattern.search(t)] if m]
    if not starts:
        return None
    p = min(starts)
    if p < min_prefix:
        return None
    # the last segment start at or before the trigger: a mark, a dash or bullet, or a
    # join. None found means one sentence whose main clause is the trigger ("If you
    # love clean code, we'd love to hear from you"), not merged lines: no cut.
    cut = None
    for m in _SEGMENT_START.finditer(t, max(0, p - lookback), min(len(t), p + 3)):
        if m.start() <= p:
            cut = m.end()
    if cut is None or cut < min_prefix:
        return None
    prefix = t[:cut]
    if len(_LIST_SEPARATOR.findall(prefix)) < MIN_LIST_ITEMS:
        return None
    if content_rule(prefix, disabled)[0] is not None:
        return None
    return where[cut]


def fit(posting_ids, sent_indexes, texts, cfg: ZoningConfig | None = None) -> dict:
    """Weak labels, classifier, content rules, decision for every sentence.

    Returns {"keep": list[bool], "weak": list, "p_keep": list[float],
    "content_rule": list[str | None] (the rule that dropped a sentence the
    headers and the classifier would keep), "keep_before": list[int | None]
    (for such a sentence, the offset before which its evidence is kept: see
    `cut_point`; the sentence itself stays dropped, so a caller that reads
    only "keep" drops the whole line), "report": dict}. `filter_evidence`
    applies all of it to evidence units."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    cfg = cfg or ZoningConfig()
    unknown = set(cfg.disabled_rules) - set(RULE_NAMES)
    if unknown:
        raise ValueError(f"unknown content rule(s) {sorted(unknown)}; known: {RULE_NAMES}")
    weak = weak_labels(posting_ids, sent_indexes, texts, cfg.value_line_heads_a_section)
    y = np.array([1 if w in KEEP_ZONES else 0 if w in DROP_ZONES else -1 for w in weak])
    labelled = np.where(y >= 0)[0]
    report: dict = {"zoning_version": cfg.version, "settings": asdict(cfg),
                    "n_sentences": len(texts),
                    "n_headers": int(sum(1 for w in weak if w == "header")),
                    "n_under_a_header": int(len(labelled)),
                    "weak_zone_counts": {z: int(sum(1 for w in weak if w == z))
                                         for z in KEEP_ZONES + DROP_ZONES},
                    "n_postings_with_a_header": len({posting_ids[i] for i, w in enumerate(weak)
                                                     if w == "header"}),
                    "n_postings": len(set(posting_ids))}
    p_keep = np.full(len(texts), np.nan)
    if len(labelled) >= 50 and 0 < y[labelled].mean() < 1:
        vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=cfg.min_df,
                              max_features=cfg.max_features, sublinear_tf=True)
        # hold out whole postings, so a posting's wording is not on both sides
        rng = np.random.default_rng(cfg.seed)
        postings = sorted({posting_ids[i] for i in labelled})
        held = set(rng.choice(len(postings), size=max(1, int(len(postings) * cfg.test_share)),
                              replace=False).tolist())
        held_ids = {postings[k] for k in held}
        test = np.array([i for i in labelled if posting_ids[i] in held_ids])
        train = np.array([i for i in labelled if posting_ids[i] not in held_ids])
        clf = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced")
        if len(test) and 0 < y[train].mean() < 1:
            # the words and their weights come from the training postings only, so the
            # figure says how the filter reads postings it has never seen (up to v2 the
            # vocabulary had seen the held-out sentences)
            x_train = vec.fit_transform([texts[i] for i in train])
            clf.fit(x_train, y[train])
            pred = clf.predict(vec.transform([texts[i] for i in test]))
            tp = int(((pred == 0) & (y[test] == 0)).sum())      # "drop" is the class that matters
            fp = int(((pred == 0) & (y[test] == 1)).sum())
            fn = int(((pred == 1) & (y[test] == 0)).sum())
            report["agreement_with_weak_labels_on_held_out_postings"] = {
                "n_sentences": int(len(test)), "n_postings": len(held_ids),
                "accuracy": round(float((pred == y[test]).mean()), 4),
                "drop_precision": round(tp / (tp + fp), 4) if tp + fp else None,
                "drop_recall": round(tp / (tp + fn), 4) if tp + fn else None,
                "note": "agreement with the headers' own labels, not accuracy against people"}
        x_all = vec.fit_transform(texts)
        clf.fit(x_all[labelled], y[labelled])                    # final model: all weak labels
        p_keep = clf.predict_proba(x_all)[:, 1]
        report["classifier"] = "tf-idf (1-2 words) + logistic regression"
    else:
        report["classifier"] = "none: too few sentences under headers"
    disabled = frozenset(cfg.disabled_rules)
    keep: list[bool] = []
    rule_of: list[str | None] = [None] * len(texts)
    keep_before: list[int | None] = [None] * len(texts)
    how = {"header": 0, "under_keep_header": 0, "under_drop_header": 0,
           "classifier_keep": 0, "classifier_drop": 0, "kept_without_evidence": 0,
           "content_rule_drop": 0}
    per_rule = {r.name: {"dropped": 0, "from_under_keep_header": 0, "from_classifier_keep": 0,
                         "from_kept_without_evidence": 0, "also_dropped_by_classifier": 0,
                         "cut_at_trigger": 0,
                         **{f"kept_by_{how_}": 0 for how_ in SPARED_BY}, "postings": set()}
                for r in CONTENT_RULES}
    for i, w in enumerate(weak):
        if w == "header":
            keep.append(False)
            how["header"] += 1
            continue
        if w in DROP_ZONES:
            keep.append(False)
            how["under_drop_header"] += 1
            continue
        if w in KEEP_ZONES:
            base = "under_keep_header"
        elif np.isnan(p_keep[i]):
            base = "kept_without_evidence"
        elif p_keep[i] < cfg.drop_below:
            base = "classifier_drop"
        else:
            base = "classifier_keep"
        rule, spared = (content_rule(texts[i], disabled) if cfg.content_rules else (None, None))
        if spared and base != "classifier_drop":         # kept only because the rule was stopped
            per_rule[spared[0]][f"kept_by_{spared[1]}"] += 1
        if base == "classifier_drop":
            keep.append(False)
            how[base] += 1
            if rule:
                per_rule[rule.name]["also_dropped_by_classifier"] += 1
        elif rule:
            keep.append(False)
            how["content_rule_drop"] += 1
            rule_of[i] = rule.name
            st = per_rule[rule.name]
            st["dropped"] += 1
            st[f"from_{base}"] += 1
            st["postings"].add(posting_ids[i])
            if cfg.cut_at_trigger:
                keep_before[i] = cut_point(texts[i], disabled, cfg.cut_min_prefix, cfg.cut_lookback)
                st["cut_at_trigger"] += keep_before[i] is not None
        else:
            keep.append(True)
            how[base] += 1
    report["decisions"] = how
    report["n_kept"] = int(sum(keep))
    report["n_dropped"] = int(len(keep) - sum(keep))
    by_zone = Counter()
    rules_out = {}
    for r in CONTENT_RULES:
        st = per_rule[r.name]
        by_zone[r.zone] += st["dropped"]
        rules_out[r.name] = {"zone": r.zone, "rule": r.says, "switched_off": r.name in disabled,
                             **{k: v for k, v in st.items() if k != "postings"},
                             "n_postings": len(st["postings"])}
    report["content_rules"] = {
        "enabled": bool(cfg.content_rules), "order": list(RULE_NAMES), "guard": GUARD_SAYS,
        "n_dropped": how["content_rule_drop"],
        "n_cut_at_trigger": int(sum(1 for c in keep_before if c is not None)),
        "dropped_by_zone": {z: int(by_zone[z]) for z in DROP_ZONES},
        "rules": rules_out,
        "note": ("a sentence is counted under the first rule that moves it; 'from_*' says what "
                 "zoning-v1 would have done with it; 'kept_by_exception' / 'kept_by_duty' / "
                 "'kept_by_candidate' count sentences a rule matched and that stayed because of "
                 "the rule's stated exception, a stated duty or requirement, or a sentence "
                 "introducing the candidate; 'also_dropped_by_classifier' counts matches the "
                 "classifier dropped anyway; 'cut_at_trigger' counts dropped sentences that are a "
                 "list merged with an employer or admin tail, whose evidence before the tail's "
                 "segment is kept (by filter_evidence). Checked by the developer on samples of one "
                 "run, not against people")}
    return {"keep": keep, "weak": weak,
            "p_keep": [None if np.isnan(p) else float(p) for p in p_keep],
            "content_rule": rule_of, "keep_before": keep_before, "report": report}


def filter_evidence(res: dict, sentence_ids, evidence) -> tuple[list, dict]:
    """The evidence units `fit` keeps, and what the content rules did to them.

    `res` is `fit(...)`, `sentence_ids` the pool's ids in the same order, and
    `evidence` anything with .sentence_id, .tag and .end. A unit is kept when
    its sentence is kept, or when its sentence was cut at a trigger and the
    unit ends before the cut. A unit of a sentence missing from the pool is
    kept (as `competency.pipeline.zone_filter` does). Returns (kept units,
    {"evidence_dropped_by_rule": {rule: {tag: n}}, "evidence_kept_before_cut":
    {rule: {tag: n}}}) for the run report."""
    keep = dict(zip(sentence_ids, res["keep"]))
    rule_of = {s: r for s, r in zip(sentence_ids, res["content_rule"]) if r}
    cut = {s: c for s, c in zip(sentence_ids, res.get("keep_before") or []) if c is not None}
    kept, dropped, rescued = [], {}, {}
    for e in evidence:
        sid = e.sentence_id
        if keep.get(sid, True):
            kept.append(e)
            continue
        rule = rule_of.get(sid)
        c = cut.get(sid)
        if c is not None and e.end <= c:
            kept.append(e)
            rescued.setdefault(rule, Counter())[e.tag] += 1
        elif rule:
            dropped.setdefault(rule, Counter())[e.tag] += 1
    return kept, {"evidence_dropped_by_rule": {r: dict(v) for r, v in sorted(dropped.items())},
                  "evidence_kept_before_cut": {r: dict(v) for r, v in sorted(rescued.items())}}


def rule_effect(sentence_ids, content_rule_of, evidence_sentence_ids, evidence_tags) -> dict:
    """Evidence units the content rules removed, by rule and tag: what
    `competency.pipeline.zone_filter` can add to the run report. The first two
    arguments are the pool's sentence ids and `fit(...)["content_rule"]`."""
    rule_by_sentence = {s: r for s, r in zip(sentence_ids, content_rule_of) if r}
    out: dict[str, Counter] = {}
    for sid, tag in zip(evidence_sentence_ids, evidence_tags):
        r = rule_by_sentence.get(sid)
        if r:
            out.setdefault(r, Counter())[tag] += 1
    return {r: dict(c) for r, c in sorted(out.items())}
