"""Tests for governance.zoning: which sentences of a posting state a duty or a
requirement. Every sentence here is invented; "Acme" and "PT Contoh Teknologi"
stand for any employer.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_zoning.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from governance import zoning as Z                                            # noqa: E402


def test_headers_are_recognised_in_english_and_indonesian_and_nothing_else_is():
    for text, zone in [("Responsibilities", "duty"), ("Key Responsibilities:", "duty"),
                       ("What you'll do", "duty"), ("What you’ll do", "duty"),
                       ("Deskripsi Pekerjaan", "duty"), ("Tanggung jawab utama", "duty"),
                       ("Requirements", "requirement"), ("Preferred Qualifications", "requirement"),
                       ("What we're looking for", "requirement"), ("Kualifikasi:", "requirement"),
                       ("Benefits", "benefit"), ("What we offer", "benefit"),
                       ("What's in it for you?", "benefit"), ("Fasilitas", "benefit"),
                       ("About us", "company"), ("Company Description", "company"),
                       ("Tentang kami", "company"), ("Additional Information", "admin"),
                       ("Job Type: Full-time", "admin"), ("How to apply", "admin"),
                       ("* Requirements *", "requirement")]:
        assert Z.header_zone(text) == zone, text
    for text in ["Develop REST APIs with Spring Boot.", "Strong knowledge of data structures.",
                 "We offer health insurance and a yearly bonus for every employee of the company.",
                 "Requirements gathering with stakeholders", "Benefits of unit testing", ""]:
        assert Z.header_zone(text) is None, text
    assert set(Z.KEEP_ZONES) | set(Z.DROP_ZONES) == set(Z._HEADERS)


def test_a_sentence_takes_the_zone_of_the_last_header_before_it_in_its_posting():
    rows = [("p1", 0, "Join our growing team."),                # before any header
            ("p1", 1, "Responsibilities"),
            ("p1", 2, "Develop REST APIs."),
            ("p1", 3, "Benefits"),
            ("p1", 4, "Support you and your family."),
            ("p2", 0, "Maintain databases."),                    # another posting: no header yet
            ("p2", 1, "About us"),
            ("p2", 2, "We build on our values of respect.")]
    shuffled = [rows[i] for i in (4, 0, 7, 2, 5, 1, 3, 6)]       # input order must not matter
    weak = Z.weak_labels([r[0] for r in shuffled], [r[1] for r in shuffled],
                         [r[2] for r in shuffled])
    got = {(r[0], r[1]): w for r, w in zip(shuffled, weak)}
    assert got == {("p1", 0): None, ("p1", 1): "header", ("p1", 2): "duty", ("p1", 3): "header",
                   ("p1", 4): "benefit", ("p2", 0): None, ("p2", 1): "header",
                   ("p2", 2): "company"}


def _corpus(n=60):
    """Postings with headers teach the classifier; postings without need it."""
    pids, idx, texts = [], [], []

    def add(p, lines):
        for i, t in enumerate(lines):
            pids.append(p)
            idx.append(i)
            texts.append(t)
    duties = ["Develop REST APIs for internal services", "Maintain relational databases",
              "Write unit tests and review code", "Deploy services with Docker and Kubernetes",
              "Debug production issues in Python code", "Design database schemas"]
    perks = ["Health insurance for you and your family", "Annual bonus and paid leave",
             "Free lunch and a gym membership", "Flexible hours and remote work allowance",
             "We believe in an inclusive workplace", "Our mission is to delight customers"]
    for p in range(n):
        add(f"h{p}", ["Responsibilities", duties[p % 6], duties[(p + 1) % 6], "Benefits",
                      perks[p % 6], perks[(p + 2) % 6]])
    add("x1", ["Develop REST APIs and maintain databases in Python"])
    add("x2", ["Health insurance, annual bonus and free lunch for your family"])
    return pids, idx, texts


def test_a_label_with_its_value_heads_no_section():
    """(zoning-v3) "Job Type: Full-time" is dropped itself; the duties after it are not."""
    texts = ["Requirements", "Build REST APIs", "Job Type: Full-time", "Design databases",
             "Benefits", "Free lunch"]
    ids, idx = ["p"] * 6, list(range(6))
    assert Z.weak_labels(ids, idx, texts) == ["header", "requirement", "header", None,
                                              "header", "benefit"]
    assert Z.weak_labels(ids, idx, texts, value_line_heads_a_section=True) == [
        "header", "requirement", "header", "admin", "header", "benefit"]


def test_headers_decide_below_them_and_the_classifier_decides_where_there_is_none():
    pids, idx, texts = _corpus()
    res = Z.fit(pids, idx, texts, Z.ZoningConfig(min_df=1, drop_below=0.5))
    keep = dict(zip(zip(pids, idx), res["keep"]))
    assert keep[("h0", 1)] and keep[("h0", 2)]                  # under "Responsibilities"
    assert not keep[("h0", 4)] and not keep[("h0", 5)]          # under "Benefits"
    assert not keep[("h0", 0)] and not keep[("h0", 3)]          # the headers themselves
    assert keep[("x1", 0)] and not keep[("x2", 0)]              # no header: the classifier
    r = res["report"]
    assert r["n_headers"] == 120 and r["n_postings_with_a_header"] == 60 and r["n_postings"] == 62
    assert r["weak_zone_counts"]["duty"] == 120 and r["weak_zone_counts"]["benefit"] == 120
    assert r["decisions"]["classifier_keep"] == 1 and r["decisions"]["classifier_drop"] == 1
    held = r["agreement_with_weak_labels_on_held_out_postings"]
    assert held["accuracy"] >= 0.95 and "not accuracy against people" in held["note"]
    assert r["n_kept"] + r["n_dropped"] == len(texts)


def test_the_classifier_drops_only_when_it_is_confident():
    pids, idx, texts = _corpus()
    pids.append("x3")
    idx.append(0)
    texts.append("Quarterly planning with the wider group")      # resembles neither side
    loose = Z.fit(pids, idx, texts, Z.ZoningConfig(min_df=1, drop_below=0.5))
    strict = Z.fit(pids, idx, texts, Z.ZoningConfig(min_df=1, drop_below=0.02))
    assert strict["report"]["n_dropped"] <= loose["report"]["n_dropped"]
    assert strict["keep"][-1] is True                            # unsure means keep
    assert 0.0 <= loose["p_keep"][-1] <= 1.0


def test_without_headers_only_the_content_rules_drop_and_the_report_says_why():
    pids, idx, texts = ["a", "a", "b"], [0, 1, 0], ["Develop APIs.", "Free lunch.", "Maintain servers."]
    v1 = Z.fit(pids, idx, texts, Z.ZoningConfig(content_rules=False))
    assert v1["keep"] == [True, True, True]                      # zoning-v1: no evidence, keep
    assert v1["report"]["classifier"].startswith("none")
    assert v1["report"]["decisions"]["kept_without_evidence"] == 3
    v2 = Z.fit(pids, idx, texts)
    assert v2["keep"] == [True, False, True] and v2["content_rule"] == [None, "benefit_offer", None]
    rule = v2["report"]["content_rules"]["rules"]["benefit_offer"]
    assert rule["dropped"] == 1 and rule["from_kept_without_evidence"] == 1
    assert v2["report"]["decisions"]["kept_without_evidence"] == 2


def test_the_module_says_what_it_cannot_claim_and_stays_out_of_the_gold_standard():
    src = (PROJECT_ROOT / "governance" / "zoning.py").read_text(encoding="utf-8")
    assert "not validated against people" in src.lower() or "It is not validated" in src
    assert "to_parquet" not in src and "write_text" not in src   # it decides; it writes nothing
    assert Z.ZoningConfig().drop_below == 0.5 and Z.ZONING_VERSION == "zoning-v3"
    assert Z.ZoningConfig().content_rules is True and Z.ZoningConfig().disabled_rules == ()
    cfg = Z.ZoningConfig()
    assert cfg.cut_at_trigger is True and cfg.cut_min_prefix == 80 and cfg.cut_lookback == 60


# ---------------------------------------------------------------------------
# zoning-v2: content rules (EXP-038)
# ---------------------------------------------------------------------------

# Every rule, with invented sentences it must move: English and Indonesian.
MOVED = {
    "ai_in_hiring": [
        "Acme may rely on AI software when screening resumes, and final hiring decisions are made by people.",
        "Kecerdasan buatan dapat digunakan untuk membantu seleksi lamaran yang masuk.",
        "Use of AI in hiring: Acme may use automated tools to help sort applications."],
    "personal_data": [
        "By submitting your CV you agree that Acme stores your personal data for recruitment purposes.",
        "Data pribadi pelamar akan dijaga sesuai kebijakan privasi perusahaan."],
    "background_check": [
        "Final offers are contingent on a satisfactory background check.",
        "Successful candidates will be subject to a background check before the offer.",
        "Kandidat terpilih wajib melampirkan SKCK yang masih berlaku."],
    "fee_or_fraud": [
        "Acme never charges candidates any fee during the recruitment process.",
        "Beware of fake recruiters who ask for money by text message.",
        "Seluruh proses rekrutmen tidak dipungut biaya apa pun."],
    "equal_opportunity": [
        "Acme is an equal opportunity employer and welcomes applicants of every background.",
        "Reasonable adjustments are available at every interview stage on request.",
        "Kami memberikan kesempatan yang sama kepada semua pelamar tanpa memandang suku dan agama."],
    "apply_or_contact": [
        "Send your CV and portfolio to the address below before the end of the month.",
        "Apply directly with your CV and a short note.",
        "Join our growing family and shape the next chapter with us!",
        "Segera kirimkan lamaran dan CV terbaru Anda melalui tautan di bawah."],
    "benefit_offer": [
        "We offer a competitive salary, health insurance and 20 days of paid leave.",
        "You will receive a laptop allowance and private health insurance.",
        "Our Employee Assistance Program is there for you and your family.",
        "Gaji kompetitif, BPJS Kesehatan dan tunjangan transportasi.",
        "Anda akan mendapatkan BPJS dan tunjangan makan."],
    "growth_offer": [
        "Develop your skills in cloud security through our mentoring circle.",
        "You'll sharpen your skills alongside senior engineers.",
        "Mengembangkan keterampilan Anda lewat program mentoring dan pelatihan rutin."],
    "company_profile": [
        "Acme is a software consultancy founded in 2009 with offices in four cities.",
        "PT Contoh Teknologi merupakan perusahaan penyedia layanan cloud di Bandung."],
    "mission_culture": [
        "Our mission is to make healthy food affordable for every family.",
        "When we grow together, every idea finds a home.",
        "Visi kami adalah menjadi mitra digital terpercaya bagi UMKM."],
    "employer_voice": [
        "We design furniture for hotels and restaurants across the region.",
        "At Acme, we deliver end-to-end solutions for retail chains.",
        "Kami menyediakan layanan logistik untuk ratusan toko daring.",
        "Perusahaan menyediakan solusi pembayaran untuk pedagang kecil."],
}

# A stated duty or requirement stays, also when it names the employer; so does a
# sentence that introduces the candidate, against the softer rules.
KEPT = [
    "You will work with our team to build APIs.",
    "Kami mencari kandidat yang menguasai SQL.",
    "As part of our team you will design schemas.",
    "As a Data Engineer, you will join a team of analysts to help build reporting pipelines.",
    "The QA Engineer will design test plans for our mobile apps.",
    "Successful candidates will take part in projects to develop data products that change the world.",
    "We are looking for a backend engineer who has built payment systems.",
    "Our engineering team uses Go, Kafka and Kubernetes.",
    "Mengembangkan aplikasi internal perusahaan sesuai kebutuhan bisnis.",
    "Strong knowledge of our core banking platform is a plus.",
    "Experience as a mobile developer is required, and we offer flexible hours.",
    "Develop the skills of junior engineers through code reviews.",
    "Mentor new hires and help them build their careers.",
    "A desire to keep growing your expertise in distributed systems.",
    "Above all, you are dedicated to building accessible, inclusive interfaces.",
    "Champion a culture of quality across the delivery pipeline.",
    # list items the segmenter joined: the duty keeps the line
    "and reviewing pull requests Deploy services to staging and production Acme is an equal opportunity employer.",
    "Build streaming jobs, monitor data quality and document the pipeline.",
]


def test_each_content_rule_moves_its_kind_of_sentence_in_english_and_indonesian():
    assert set(MOVED) == set(Z.RULE_NAMES)
    zone_of = {r.name: r.zone for r in Z.CONTENT_RULES}
    assert set(zone_of.values()) <= set(Z.DROP_ZONES)
    for name, sentences in MOVED.items():
        for text in sentences:
            assert Z.content_zone(text) == (zone_of[name], name), (name, text, Z.content_zone(text))


def test_a_stated_duty_or_requirement_stays_also_when_it_names_the_employer():
    for text in KEPT:
        assert Z.content_zone(text) is None, (text, Z.content_zone(text))
    for text in KEPT[:3]:                     # the three cases named in the brief
        assert Z.states_duty(text), text
    assert Z.introduces_candidate("We are looking for a backend engineer who has built payment systems.")
    # the guard is not fooled by an offer in "you will" form, nor by a call to send a CV
    assert not Z.states_duty("You will receive a laptop allowance and private health insurance.")
    assert not Z.states_duty("Send your CV and portfolio to the address below.")
    # a capitalised noun of a name is not taken for a joined duty item
    assert not Z.states_duty("Our Employee Assistance Program is there for you and your family.")


def test_each_rule_says_why_a_matched_sentence_stayed():
    rule, spared = Z.content_rule("Our engineering team uses Go, Kafka and Kubernetes.")
    assert rule is None and spared == ("employer_voice", "exception")      # the rule's own exception
    rule, spared = Z.content_rule("We build payment APIs, and you will own their test suites.")
    assert rule is None and spared == ("employer_voice", "duty")
    rule, spared = Z.content_rule("We are hiring a frontend engineer to join our growing team.")
    assert rule is None and spared[1] == "candidate"                       # softer rules only
    rule, spared = Z.content_rule("Develop REST APIs.")
    assert rule is None and spared is None                                 # no rule matched
    # a notice is spared only by a stated duty, not by introducing the candidate
    assert Z.content_zone("We are looking for engineers; Acme is an equal opportunity employer.") == \
        ("admin", "equal_opportunity")


def _headerless_and_headed():
    """Header postings teach the classifier; a few lines sit under a keep header
    or under none, where the content rules apply."""
    pids, idx, texts = _corpus()

    def add(p, lines):
        for i, t in enumerate(lines):
            pids.append(p)
            idx.append(i)
            texts.append(t)
    add("y1", ["Requirements", "Strong knowledge of SQL.",
               "Acme is an equal opportunity employer and welcomes applicants of every background.",
               "Send your CV and portfolio to the address below before the end of the month."])
    add("y2", ["Requirements", "Experience with Kotlin.",
               "Acme is an equal opportunity employer and welcomes applicants of every background."])
    add("y3", ["We design furniture for hotels and restaurants across the region."])
    return pids, idx, texts


def test_the_switches_give_back_zoning_v1_and_turn_single_rules_off():
    pids, idx, texts = _headerless_and_headed()
    cfg = dict(min_df=1, drop_below=0.5)
    v1 = Z.fit(pids, idx, texts, Z.ZoningConfig(content_rules=False, **cfg))
    v2 = Z.fit(pids, idx, texts, Z.ZoningConfig(**cfg))
    assert v1["content_rule"] == [None] * len(texts)
    assert v1["report"]["content_rules"]["enabled"] is False
    assert v1["report"]["content_rules"]["n_dropped"] == 0
    # the rules only remove sentences zoning-v1 keeps; they never retrain the classifier
    assert v1["p_keep"] == v2["p_keep"]
    assert v2["keep"] == [k and r is None for k, r in zip(v1["keep"], v2["content_rule"])]
    assert sum(v1["keep"]) - sum(v2["keep"]) == v2["report"]["content_rules"]["n_dropped"] > 0
    off = Z.fit(pids, idx, texts, Z.ZoningConfig(disabled_rules=("equal_opportunity",), **cfg))
    assert "equal_opportunity" not in off["content_rule"]
    assert off["report"]["content_rules"]["rules"]["equal_opportunity"]["switched_off"] is True
    assert "apply_or_contact" in off["content_rule"]
    try:
        Z.fit(pids, idx, texts, Z.ZoningConfig(disabled_rules=("no_such_rule",), **cfg))
        raise AssertionError("an unknown rule name must be refused")
    except ValueError as exc:
        assert "no_such_rule" in str(exc)


def test_the_report_counts_what_each_rule_dropped_and_from_where():
    pids, idx, texts = _headerless_and_headed()
    res = Z.fit(pids, idx, texts, Z.ZoningConfig(min_df=1, drop_below=0.5))
    rep = res["report"]
    cr = rep["content_rules"]
    assert cr["enabled"] and cr["order"] == list(Z.RULE_NAMES) and cr["guard"] == Z.GUARD_SAYS
    eo = cr["rules"]["equal_opportunity"]
    assert eo["dropped"] == 2 and eo["from_under_keep_header"] == 2 and eo["n_postings"] == 2
    assert eo["zone"] == "admin" and eo["rule"].endswith(".") and eo["switched_off"] is False
    assert cr["rules"]["apply_or_contact"]["dropped"] == 1
    ev = cr["rules"]["employer_voice"]
    assert ev["dropped"] == 1 and ev["from_under_keep_header"] + ev["from_classifier_keep"] \
        + ev["from_kept_without_evidence"] == 1
    assert cr["n_dropped"] == rep["decisions"]["content_rule_drop"] == 4
    assert cr["dropped_by_zone"] == {"company": 1, "benefit": 0, "admin": 3}
    assert sum(cr["dropped_by_zone"].values()) == cr["n_dropped"]
    assert rep["n_kept"] + rep["n_dropped"] == len(texts) == sum(rep["decisions"].values())
    for st in cr["rules"].values():
        assert {"kept_by_exception", "kept_by_duty", "kept_by_candidate",
                "also_dropped_by_classifier"} <= set(st)
    import json
    json.dumps(rep)                                         # the run report must serialise


def test_rule_effect_counts_the_evidence_each_rule_removed_by_tag():
    out = Z.rule_effect(["s1", "s2", "s3"], ["benefit_offer", None, "employer_voice"],
                        ["s1", "s1", "s2", "s3", "s9"], ["SH", "TT", "SH", "SH", "SH"])
    assert out == {"benefit_offer": {"SH": 1, "TT": 1}, "employer_voice": {"SH": 1}}


def test_every_rule_is_one_plain_sentence_and_names_no_employer():
    for r in Z.CONTENT_RULES:
        assert r.says.endswith(".") and r.says.count(". ") == 0, r.name
        assert r.zone in Z.DROP_ZONES and re.fullmatch(r"[a-z_]+", r.name), r.name
        # patterns are lower-case words: no capitalised proper name hides in them
        for rx in (r.pattern, r.unless, r.also):
            if rx is None:
                continue
            src = re.sub(r"\(\?-i:[^)]*\)", "", rx.pattern)      # the case-sensitive cues (a capital)
            src = re.sub(r"\\.", "", src)
            assert not re.search(r"[A-Z]", src), (r.name, re.findall(r"\w*[A-Z]\w*", src)[:5])
    assert len(set(Z.RULE_NAMES)) == len(Z.RULE_NAMES)


def test_the_speed_keys_never_hide_a_match():
    sentences = [t for ts in MOVED.values() for t in ts] + KEPT + [MERGED]
    assert Z.key_misses(sentences) == []


# ---------------------------------------------------------------------------
# zoning-v2 after its review (EXP-038): exceptions widened, wording the rules
# caught by mistake, and the cut of a merged line
# ---------------------------------------------------------------------------

def test_employer_voice_spares_the_tools_and_practices_the_team_works_with():
    for text in ["We work with Laravel, Vue and MySQL.",
                 "Kami bekerja dengan Laravel, Vue dan MySQL.",
                 "We build high-traffic APIs in Go and Kubernetes.",
                 "Our platform runs on AWS and Terraform.",
                 "We practise TDD and continuous delivery.",
                 "Kami membangun aplikasi mobile dengan Flutter.",
                 "We ship to production several times a day with GitHub Actions.",
                 "We embrace agile and pair programming."]:              # the mission rule too
        rule, spared = Z.content_rule(text)
        assert rule is None and spared[1] == "exception", (text, rule, spared)
    # a capital after "with" or "in" is not enough on its own: people, places, "YOU"
    for text in ["We work closely with product and design.",
                 "We build software for banks in Jakarta.",
                 "We create benefits with YOU in mind.",
                 "Our culture is built on trust and kindness.",          # not a tool line
                 "We foster a culture of innovation and trust."]:
        assert Z.content_zone(text) is not None, text


def test_the_candidate_frame_allows_adjectives_adverbs_and_indonesian_wishes():
    for text in ["We desire a self-motivated individual who can thrive in a fast team.",
                 "We value curious, persistent, and pragmatic people who take ownership of quality.",
                 "We particularly value candidates who go beyond coursework.",
                 "We are especially excited by senior engineers who: love platforms.",
                 "Kami mengutamakan kandidat yang berdomisili di Bandung.",
                 "Kami berharap kandidat dapat bekerja dalam tim.",
                 "Kami menantikan kandidat yang teliti dan mau belajar."]:
        rule, spared = Z.content_rule(text)
        assert rule is None and spared[1] == "candidate", (text, rule, spared)
    # an invitation stays an invitation, and a benefit does not pass for a wish
    assert Z.content_zone("Kami menantikan lamaran Anda.") is not None
    assert Z.content_zone("Employee stock options: we want our people to share in our success, and we "
                          "reward them with ownership.") == ("benefit", "benefit_offer")


def test_requirement_and_technical_wording_is_not_taken_for_an_offer_or_a_slogan():
    for text in ["Team-building skills and stakeholder management.",
                 "Able to work flexible hours during release weekends.",
                 "Health insurance claims processing systems.",
                 "Expand the network of IoT sensors across warehouses.",
                 "Our own general purpose assistant answers support questions.",
                 "Key Responsibilities Design and develop new modules for our legacy billing tool.",
                 "Continuous learning: commitment to staying current with new frameworks.",
                 "Help build a culture of quality across the delivery teams.",
                 "Mentor junior engineers, fostering a culture of learning and code review.",
                 "You will join a team that builds payment systems for banks.",
                 "Backend Developer to join our team to design and maintain payment APIs."]:
        assert Z.content_zone(text) is None, (text, Z.content_zone(text))
    # ... while the offers and slogans these exceptions sit next to still move
    for text, zone in [("Team-building events every quarter and a yearly offsite.", "benefit"),
                       ("Flexible working hours and a home office allowance.", "benefit"),
                       ("Health insurance for you and your family.", "benefit"),
                       ("Grow your network at our monthly meetups.", "benefit"),
                       ("Our purpose is to make banking simple.", "company"),
                       ("Our story began in a small garage in 2009.", "company"),
                       ("Join our team today!", "admin")]:
        got = Z.content_zone(text)
        assert got is not None and got[0] == zone, (text, got)


def test_prep_map_gives_the_offset_of_every_normalised_character():
    for raw in ["•  Python,   Django and  SQL. ", "  - It’s  a  test", "3) Build APIs\n\nwith Go",
                "plain", "", "   "]:
        t, where = Z._prep_map(raw)
        assert t == Z._prep(raw) and len(where) == len(t) + 1 and where[-1] == len(raw)
        src = raw.translate(Z._PREP_TABLE)
        for i, c in enumerate(t):
            assert src[where[i]] == c or (c == " " and src[where[i]].isspace()), (raw, i)


# A requirement list the segmenter joined to an equal-opportunity footer.
MERGED = ("Python, Django, PostgreSQL, Redis, Docker and Kubernetes on cloud servers for the payment "
          "services. Acme is an equal opportunity employer and welcomes every applicant.")


def test_a_merged_line_is_cut_where_the_employer_tail_starts_and_one_sentence_is_not():
    assert Z.content_zone(MERGED) == ("admin", "equal_opportunity")
    assert Z.cut_point(MERGED) == MERGED.index("Acme")
    raw = "•  " + MERGED.replace(", ", ",  ")                   # the offset is one of the raw text
    assert Z.cut_point(raw) == raw.index("Acme")
    # one sentence whose main clause is the call to apply: no mark before it, no cut
    one = ("If you love clean code, automated tests, code review and mentoring others in a small team, "
           "we would love to hear from you.")
    assert Z.content_zone(one) is not None and Z.cut_point(one) is None
    # too little before the tail, or no list in it: the whole line goes
    assert Z.cut_point("Docker, Kubernetes. Acme is an equal opportunity employer.") is None
    plain = ("This posting was published on the careers page of the company last week for all "
             "regions. Acme is an equal opportunity employer and welcomes every applicant.")
    assert Z.content_zone(plain) is not None and Z.cut_point(plain) is None
    assert Z.cut_point(MERGED, min_prefix=200) is None


def test_fit_records_the_cut_and_filter_evidence_keeps_only_what_is_before_it():
    from types import SimpleNamespace as U
    pids, idx, texts = ["a", "b"], [0, 0], [MERGED, "Develop APIs."]
    res = Z.fit(pids, idx, texts)
    assert res["keep"] == [False, True] and res["content_rule"] == ["equal_opportunity", None]
    assert res["keep_before"] == [MERGED.index("Acme"), None]
    cr = res["report"]["content_rules"]
    assert cr["n_cut_at_trigger"] == 1 and cr["rules"]["equal_opportunity"]["cut_at_trigger"] == 1
    ev = [U(sentence_id="s1", tag="TT", end=MERGED.index(",")),                  # "Python"
          U(sentence_id="s1", tag="TT", end=MERGED.index(" on cloud")),          # "... Kubernetes"
          U(sentence_id="s1", tag="SH", end=MERGED.index(" and welcomes")),      # in the tail
          U(sentence_id="s2", tag="SH", end=7),
          U(sentence_id="s9", tag="SH", end=3)]                                  # not in the pool: kept
    kept, rep = Z.filter_evidence(res, ["s1", "s2"], ev)
    assert kept == [ev[0], ev[1], ev[3], ev[4]]
    assert rep == {"evidence_dropped_by_rule": {"equal_opportunity": {"SH": 1}},
                   "evidence_kept_before_cut": {"equal_opportunity": {"TT": 2}}}
    # the switch: without the cut the whole line goes, as before the review
    off = Z.fit(pids, idx, texts, Z.ZoningConfig(cut_at_trigger=False))
    assert off["keep"] == res["keep"] and off["keep_before"] == [None, None]
    assert off["report"]["content_rules"]["n_cut_at_trigger"] == 0
    kept_off, rep_off = Z.filter_evidence(off, ["s1", "s2"], ev)
    assert kept_off == [ev[3], ev[4]]
    assert rep_off["evidence_dropped_by_rule"] == {"equal_opportunity": {"TT": 2, "SH": 1}}
    # a result without "keep_before" (zoning-v1's shape) still filters by sentence
    old = {k: v for k, v in res.items() if k != "keep_before"}
    assert Z.filter_evidence(old, ["s1", "s2"], ev)[0] == [ev[3], ev[4]]
    import json
    json.dumps(res["report"])


def _run_standalone() -> int:
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:                                            # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
