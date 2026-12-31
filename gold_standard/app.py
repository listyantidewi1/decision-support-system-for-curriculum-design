"""Streamlit span-annotation UI for the gold standard — the interactive delivery
format, equivalent to the Form A-1 workbook (export_xlsx.py).

Span capture: the annotator clicks the words of the sentence (chips) and the app
derives start_char / end_char exactly, snapped to token boundaries (which the
guideline's boundary rules want anyway). The selection is highlighted in place.
Each annotator works in their own file, locked to their ?annotator= link and blind
to the others (guideline Bagian 10.1).

State model (important): every per-sentence widget is keyed by (annotator, sentence)
and every per-span widget by a nonce, so nothing bleeds across sentences or
annotators, and an un-judged sentence is never autosaved with a default value.

Run:  .venv-ml\\Scripts\\streamlit run gold_standard/app.py
Open with ?annotator=AV (or AI / AD).
Annotations autosave to DATA/gold_standard/annotations/<split>_<code>.json
and export to a Form A-1 CSV on demand.
"""
from __future__ import annotations

import html as _html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
ANN_DIR = GS_DIR / "annotations"

TAGS = {"SH": "SKILL_HARD", "SS": "SKILL_SOFT", "KN": "KNOWLEDGE",
        "TT": "TOOL_TECHNOLOGY", "WB": "WORK_BEHAVIOR"}
FLAGS = {"": "(tidak ada penanda)", "AL": "AMBIGUOUS_LABEL", "AB": "AMBIGUOUS_BOUNDARY",
         "IC": "INSUFFICIENT_CONTEXT", "OS": "OUT_OF_SCHEMA",
         "LU": "LANGUAGE_UNCERTAIN", "PD": "POSSIBLE_DUPLICATE",
         "GG": "GUIDELINE_GAP", "OP": "OVERLAP_POTENTIAL"}
# When each flag is used, shortened from guideline B v3.0, section 9. Display only: the
# stored value is always the flag's code.
FLAG_HELP = {"AL": "dua label atau lebih sama-sama masuk akal",
             "AB": "batas awal atau akhir span sulit ditentukan",
             "IC": "konteks tidak cukup untuk memutuskan",
             "OS": "relevan, tetapi bukan salah satu dari lima tag",
             "LU": "makna bahasanya belum cukup pasti",
             "PD": "tampak sama dengan butir lain",
             "GG": "pedoman belum mengatur kasus ini",
             "OP": "dua span berpotensi bertumpang tindih"}


def flag_label(c: str) -> str:
    return FLAGS[c] if not c else f"{FLAGS[c]} ({FLAG_HELP[c]})"


RELEVANCE = ["RELEVANT", "NON_RELEVANT", "UNCERTAIN"]
HAS_5TAG = ["YA", "TIDAK"]
CONFIDENCE = [4, 3, 2, 1]
CONF_WORD = {4: "sangat yakin", 3: "yakin", 2: "kurang yakin", 1: "tidak yakin"}
ANNOTATORS = {"AV": "Ahli Pendidikan Vokasi", "AI": "Ahli atau praktisi industri RPL",
              "AD": "Ahli sains data atau NLP"}
_TOKEN_RE = re.compile(r"\S+")

# The page's wording is natural and formal Indonesian (the researcher, 2026-12-03:
# "it is better to make every text in the UI more humanized, but formal"); the
# guideline's own terms (RELEVANT, has_5tag, the tag and flag names) stay as printed.
TAG_HELP = {
    "SH": "Tindakan kerja teknis yang dapat dilakukan, misalnya «mengembangkan REST API» atau «menulis kueri SQL».",
    "SS": "Kemampuan antarpribadi atau kemampuan mengelola diri, misalnya «komunikasi» atau «kolaborasi».",
    "KN": "Konsep atau prinsip yang perlu dipahami, misalnya «object-oriented programming» atau «struktur data».",
    "TT": "Nama teknologi tertentu, misalnya «Python», «Docker», atau «PostgreSQL».",
    "WB": "Sifat atau watak dalam bekerja, misalnya «teliti», «proaktif», atau «detail-oriented».",
}

# The SS/WB help (the researcher, 2026-12-09: "more thorough and comprehensive explanation
# to differentiate WB and SS ... Do not hallucinate ... add some edge cases"). Every rule
# and example comes from guideline B v3.0 (AG-RPL-LIMA-v3.0) with its section number;
# nothing here rules on a phrase the guideline does not rule on. Text inside «...» is
# quoted word for word, and tests/test_annotation_help.py fails if any «...» is not in
# the guideline. Never add an example the guideline does not give: the experts annotate
# against the guideline, and a ruling invented here would be a second, unvalidated one.
SS_WB_HELP = (
    "Kedua label ini paling sering tertukar, dan daftar pemeriksaan pedoman (§11) meminta "
    "agar «label SKILL_SOFT dan WORK_BEHAVIOR tidak tertukar». Semua definisi dan contoh di "
    "bawah dikutip dari Pedoman Anotasi AG-RPL-LIMA-v3.0. Nomor bagiannya dicantumkan agar "
    "dapat Anda periksa sendiri.",

    "**1. Perbedaan pokok**\n\n"
    "| | SKILL_SOFT (SS), §4.2 | WORK_BEHAVIOR (WB), §4.5 |\n"
    "|---|---|---|\n"
    "| Definisi | «Kemampuan antarpribadi atau kemampuan mengelola diri yang membantu "
    "seseorang melaksanakan pekerjaan, bekerja bersama orang lain, atau mengelola kegiatan "
    "kerjanya.» | «Sikap, disposisi, kebiasaan, atau kecenderungan perilaku yang diharapkan "
    "dalam bekerja.» |\n"
    "| Pertanyaan pembantu | «Apakah frasa ini menggambarkan kemampuan berkomunikasi, bekerja "
    "sama, memimpin, berkoordinasi, atau mengelola diri?» | «Apakah frasa ini menggambarkan "
    "sifat atau cara seseorang berperilaku?» |\n"
    "| Contoh entitas | «komunikasi; kolaborasi; kerja sama tim; manajemen waktu; "
    "penyelesaian konflik; presentasi; koordinasi; kepemimpinan; problem solving sebagai "
    "kemampuan umum» | «teliti; bertanggung jawab; proaktif; disiplin; adaptif; mau belajar; "
    "detail-oriented; self-motivated; perhatian terhadap kualitas» |\n"
    "| Bukan label ini bila frasanya… | sifat atau watak pribadi, seperti «teliti, proaktif, "
    "disiplin, dan adaptif» (itu WB) | kemampuan yang dilakukan bersama orang lain, seperti "
    "«collaborate dan communicate» (itu SS) |",

    "**Pegangan dari pedoman** (§4.2 dan §4.5): «SKILL_SOFT biasanya berupa kata kerja atau "
    "kemampuan yang dapat dilatih dan ditunjukkan dalam tugas, sedangkan WORK_BEHAVIOR "
    "berupa kata sifat atau watak yang dituntut dari orangnya.» Mohon perhatikan kata "
    "*biasanya*: bentuk kata hanya membantu. Pedoman sendiri memberi label WB pada «willing "
    "to learn», yang memuat kata kerja, dan pada «perhatian terhadap kualitas», yang berupa "
    "frasa benda. Jadi, putuskan berdasarkan apa yang digambarkan frasa itu, dengan bantuan "
    "kedua pertanyaan pembantu di atas.",

    "**2. Cara memutuskan**\n\n"
    "- Bila kategorinya belum jelas, ajukan pertanyaan urutan keputusan (§5) secara "
    "berurutan dan «berhenti pada jawaban \"ya\" yang pertama». Pertanyaan SS (nomor 4) "
    "diajukan sebelum pertanyaan WB (nomor 5).\n"
    "- Pertanyaan nomor 2 (tindakan teknis, SKILL_HARD) diajukan lebih dahulu daripada SS. "
    "Pedoman memberi contoh batas keduanya pada kasus c dan d di bawah.\n"
    "- Bila setelah itu dua label masih sama-sama masuk akal untuk span yang sama, beri "
    "penanda span AMBIGUOUS_LABEL (§7.15, §9). Tingkat keyakinan 2 berarti «Dua tafsir "
    "sama-sama cukup masuk akal» (§8). Halaman ini mewajibkan catatan untuk keduanya, "
    "misalnya dengan menuliskan dua tafsir yang Anda timbang.",

    "**3. Batas span**\n\n"
    "- Kata pembuka seperti *must*, *should*, *required to*, *able to*, dan *memiliki "
    "kemampuan* tidak dimasukkan ke dalam span (aturan 6.3). Pada «Must be proactive, "
    "detail-oriented, and willing to learn.», span-nya adalah «proactive», "
    "«detail-oriented», dan «willing to learn», tanpa *Must be* (§12, contoh 4).\n"
    "- Butir daftar yang dipisahkan oleh *dan*, *atau*, atau koma dianotasi terpisah "
    "(aturan 6.5). Karena itu, contoh 4 menghasilkan tiga span WB.\n"
    "- Pada «Collaborate effectively with product, QA, and design teams.», pedoman memberi "
    "label SKILL_SOFT pada seluruh frasa, termasuk *effectively* dan daftar tim di "
    "dalamnya. «QA» di sini bukan TOOL_TECHNOLOGY karena menunjuk fungsi atau tim "
    "(§12, contoh 3). Pada «Communicate technical issues to non-technical stakeholders.» "
    "pun seluruh frasa diberi label SKILL_SOFT (§4.2).",

    "**4. Contoh kasus yang mudah tertukar**\n\n"
    "| | Frasa dalam lowongan | Label | Keterangan | Dasar |\n"
    "|---|---|---|---|---|\n"
    "| a | «Collaborate with product and QA teams.» | SS | Kemampuan bekerja sama dengan "
    "orang lain. Pedoman menyebut *collaborate* dan *communicate* sebagai contoh yang "
    "bukan WB. | §5, §4.5 |\n"
    "| b | «Proactive and detail-oriented.» | WB, dua span | «Proactive» dan "
    "«detail-oriented» masing-masing diberi label WB. | §5 |\n"
    "| c | «Communicate technical issues to non-technical stakeholders.» | SS, seluruh "
    "frasa | Walaupun memuat kata *technical*, frasa ini menggambarkan kemampuan "
    "berkomunikasi. | §4.2 |\n"
    "| d | «Present technical designs to stakeholders.» dan «Facilitate Scrum "
    "ceremonies.» | SS dan SH | Frasa pertama SS. Frasa kedua SH «apabila konteksnya "
    "adalah tindakan dalam proses kerja profesional». | §5, §7.2 |\n"
    "| e | «willing to learn» dan «mau belajar» | WB | Memuat kata kerja, tetapi tetap "
    "WB menurut pedoman. | §4.5; §12, contoh 4 |\n"
    "| f | «manajemen waktu» dan «disiplin» | SS dan WB | Keduanya terdengar berdekatan, "
    "tetapi pedoman mencantumkan «manajemen waktu» sebagai contoh SS dan «disiplin» "
    "sebagai contoh WB. | §4.2, §4.5 |\n"
    "| g | «self-motivated» | WB | Terdengar seperti kemampuan «mengelola diri» (SS), "
    "tetapi pedoman mencantumkannya sebagai contoh WB. | §4.5 |\n"
    "| h | «perhatian terhadap kualitas» | WB | Berupa frasa benda, bukan kata sifat, "
    "tetapi tetap WB. | §4.5 |\n"
    "| i | «problem solving», «analytical thinking», «critical thinking» | SS | SS "
    "«apabila dinyatakan sebagai kemampuan». Pedoman tidak memberi contoh untuk keadaan "
    "sebaliknya; bila ragu, beri penanda AMBIGUOUS_LABEL. | §7.15, §4.2 |\n"
    "| j | «curious», «resilient», «ownership mindset» | WB | Ditetapkan sebagai WB oleh "
    "pedoman. | §7.15 |",

    "**5. Bila pedoman belum mengatur kasusnya**\n\n"
    "Banyak ungkapan dalam lowongan tidak tercantum pada contoh di atas. Untuk ungkapan "
    "seperti itu, gunakan definisi, pertanyaan pembantu, dan urutan keputusan. Bila dua "
    "label masih sama-sama masuk akal, beri penanda AMBIGUOUS_LABEL. Bila pedoman memang "
    "belum mengatur kasusnya, beri penanda GUIDELINE_GAP, karena kasus seperti ini «wajib "
    "dilaporkan untuk revisi pedoman» (§9). Tingkat keyakinan 1 mencakup keadaan ketika "
    "«pedoman belum mengatur kasus ini» (§8).",
)

# Punctuation outside the entity name is cut off the span's ends (rule 6.7). The rule
# lives in gold_standard/spans.py, shared with the agreement measure (iaa.py), so the
# page and the measure can never disagree; span-trim-v2 also handles brackets and
# quotation marks (the researcher's practice session, 2026-12-03).
import sys                                                     # noqa: E402

# `streamlit run gold_standard/app.py` (also on Streamlit Community Cloud) puts only this
# folder on the import path; the project root is needed for the package import below.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from gold_standard.spans import trim_span                     # noqa: E402
from gold_standard import consistency as has5_check            # noqa: E402
from gold_standard import span_checks, visual_guide            # noqa: E402
from gold_standard import save_sync                           # noqa: E402


def tokenize(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text or "")]


def esc(s: str) -> str:
    return _html.escape(s or "")


@st.cache_data
def load_sample(split: str) -> pd.DataFrame:
    return pd.read_parquet(GS_DIR / f"{split}.parquet")


def ann_path(split: str, code: str) -> Path:
    return ANN_DIR / f"{split}_{code}.json"


# --------------------------------------------------------------- persistence
# Two backends, same API. Local files for solo/offline work; the collector
# service when GS_API_URL is set, which is required for any hosted deployment
# because every free host has an EPHEMERAL filesystem — local autosaves there
# are silently lost on restart. The collector also scopes each annotator to
# their own token, replacing the guessable ?annotator= parameter.
API_URL = os.environ.get("GS_API_URL", "").rstrip("/")


def _api_token() -> str:
    return st.query_params.get("token", "") or os.environ.get("GS_API_TOKEN", "")


def api_enabled() -> bool:
    return bool(API_URL and _api_token())


def _http():
    """One connection per visit, kept open between calls (page-speed-v1, 2026-12-31). A new
    connection for every call was most of the wait after each click. A kept connection can
    have been closed by the other side, so a call that got no answer is sent once more; that
    is safe because every call here reads, or writes one sentence's whole record again."""
    if "_http" not in st.session_state:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        s = requests.Session()
        s.mount(API_URL, HTTPAdapter(max_retries=Retry(
            total=1, backoff_factor=0, respect_retry_after_header=False)))
        st.session_state["_http"] = s
    return st.session_state["_http"]


def _api(method: str, path: str, **kw):
    r = _http().request(method, f"{API_URL}{path}", timeout=20,
                        headers={"Authorization": f"Bearer {_api_token()}"}, **kw)
    r.raise_for_status()
    return r.json()


@st.cache_data(show_spinner=False)
def sentences_from_api(api_url: str, token: str) -> pd.DataFrame:
    """Fetch this token's sentences from the collector.

    The hosted UI is deployed from the repo, where DATA/gold_standard is
    gitignored, so there is no parquet on disk and the local loader would raise
    FileNotFoundError on first page load. Cached on (url, token) rather than on
    the split so nothing is read from st.query_params inside a cached function;
    two annotators on the same split still each get one fetch, which is cheap.
    """
    import requests
    r = requests.get(f"{api_url}/sentences", timeout=30,
                     headers={"Authorization": f"Bearer {token}"})
    r.raise_for_status()
    rows = r.json().get("rows") or []
    return pd.DataFrame(rows)


def api_whoami() -> dict:
    """Resolve the token to (annotator, split) server-side. The client never
    chooses its own identity, so one annotator cannot open another's workspace.

    Asked once per visit and token (page-speed-v1). Until 2026-12-31 it was asked on every
    click, before anything could be drawn. The collector still checks the token on every
    save and every read, so nothing rests on this copy but what the page shows. An answer
    that failed is not kept."""
    token = _api_token()
    kept = st.session_state.get("_who")
    if not kept or kept[0] != token:
        kept = (token, _api("GET", "/me"))
        st.session_state["_who"] = kept
    return kept[1]


def render_admin() -> None:
    """The researcher's overview, for an ADMIN token: how many sentences each annotator
    has judged and when, and the export for the agreement step. It shows no sentence and
    no annotation. (The links file has always printed the admin link on this page, but
    until 2026-12-03 the page knew only annotator tokens and refused it: "Token tidak
    terhubung ke anotator/split yang sah"; the researcher's practice session.)"""
    st.title("Ringkasan Anotasi (khusus peneliti)")
    st.caption("Halaman ini hanya untuk peneliti. Mohon tautan ini tidak dibagikan kepada "
               "anotator.")
    try:
        prog = _api("GET", "/admin/progress")
    except Exception as exc:                          # noqa: BLE001
        st.error("Ringkasan belum dapat dimuat dari server anotasi. Silakan muat ulang "
                 "halaman ini beberapa saat lagi.")
        st.caption(f"Keterangan teknis: {type(exc).__name__}")
        st.stop()
    rows = prog.get("progress") or []
    if not rows:
        st.info("Belum ada anotasi yang tersimpan.")
    else:
        st.dataframe([{"Kumpulan kalimat": r.get("split"), "Anotator": r.get("annotator"),
                       "Kalimat yang sudah dinilai": r.get("n_sentences"),
                       "Pertama disimpan (UTC)": r.get("first_saved"),
                       "Terakhir disimpan (UTC)": r.get("last_saved")} for r in rows],
                     hide_index=True, use_container_width=True)
        st.caption("practice_10 adalah kalimat latihan dan tidak dipakai dalam data acuan; "
                   "pilot_100 adalah anotasi pilot yang sebenarnya.")
    splits = prog.get("splits") or []
    if splits:
        st.subheader("Unduh hasil untuk perhitungan kesepakatan")
        pick = st.selectbox("Kumpulan kalimat", splits)
        if st.button("Siapkan berkas"):
            import requests
            r = requests.get(f"{API_URL}/admin/export", params={"split": pick}, timeout=60,
                             headers={"Authorization": f"Bearer {_api_token()}"})
            r.raise_for_status()
            st.session_state["_export"] = (pick, r.content)
        # The file is kept in the session and the download does not rerun the page. Until
        # 2026-12-09 the download button was drawn only inside `if st.button(...)`: its
        # click reran the page, the button was gone in that run, Streamlit dropped the
        # file, and the browser's download failed ("Site wasn't available").
        prepared = st.session_state.get("_export")
        if prepared and prepared[0] == pick:
            st.download_button(f"Unduh {pick}.zip", prepared[1],
                               file_name=f"annotations_{pick}.zip", mime="application/zip",
                               on_click="ignore")
        st.caption("Langkah berikutnya dijelaskan dalam docs/RUNBOOK_after_annotation.md.")
    st.stop()


def load_ann(split: str, code: str) -> dict:
    if api_enabled():
        return _api("GET", "/annotations")
    p = ann_path(split, code)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_ann(split: str, code: str, data: dict) -> None:
    """Local mode writes the whole file; API mode upserts only the sentences this visit
    changed (gold_standard/save_sync.py), so a refresh or a second tab cannot clobber
    earlier work. The copy to compare with is taken when the visit loads its answers."""
    if api_enabled():
        synced = st.session_state.setdefault("_synced", {})
        for sid in save_sync.changed(data, synced):
            rec = data[sid]
            # quote(): EVERY real sentence_id contains "#" (format
            # "<posting_id>#<nnn>"), and an unescaped "#" in a URL
            # starts a FRAGMENT — the server would receive only the
            # posting_id, so the 2 sentences drawn from one posting
            # would silently overwrite each other and every saved id
            # would lose its suffix. safe="" so the "#" and "/" are
            # both encoded.
            try:
                _api("PUT", f"/annotations/{quote(sid, safe='')}", json=rec)
            except Exception as exc:                  # noqa: BLE001
                # Stop here: the page must neither say "tersimpan" nor leave the sentence.
                # The sentence is not marked as sent, so the next save sends it again.
                st.error("Jawaban Anda belum tersimpan karena server anotasi tidak dapat "
                         "dihubungi. Mohon jangan menutup atau memuat ulang halaman ini. "
                         "Silakan tunggu sebentar, tekan Coba lagi, lalu simpan kembali. "
                         "Bila masalah berlanjut, mohon hubungi peneliti.")
                st.button("Coba lagi", key="retry_save")      # any press draws the page again
                st.caption(f"Keterangan teknis: {type(exc).__name__}")
                st.stop()
            synced[sid] = save_sync.copy_of(rec)      # marked as sent only after success
        return
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    data["_meta"] = {"annotator": code, "split": split,
                     "saved_utc": datetime.now(timezone.utc).isoformat()}
    ann_path(split, code).write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# Canonical Form A-1 column order shared with export_xlsx.py (one row per span;
# a span-less sentence emits one row with empty span fields).
FORM_A1_COLUMNS = ["annotator", "sentence_id", "posting_id", "country_iso", "site",
                   "language", "sentence_text", "relevance", "has_5tag", "span_no",
                   "span_text", "start_char", "end_char", "label", "confidence",
                   "flag", "parent_span_id", "note"]


def to_form_a1(sample: pd.DataFrame, ann: dict, code: str) -> pd.DataFrame:
    rows = []
    for rec in sample.itertuples(index=False):
        a = ann.get(rec.sentence_id, {})
        spans = a.get("spans", [])
        base = dict(annotator=code, sentence_id=rec.sentence_id,
                    posting_id=rec.posting_id, country_iso=rec.country_iso,
                    site=rec.site, language=rec.posting_language,
                    sentence_text=rec.sentence_text,
                    relevance=a.get("relevance", ""), has_5tag=a.get("has_5tag", ""))
        if not spans:
            rows.append({**base, "span_no": "", "span_text": "", "start_char": "",
                         "end_char": "", "label": "", "confidence": "",
                         "flag": a.get("flag", ""), "parent_span_id": "",
                         "note": a.get("note", "")})
        for i, s in enumerate(spans, 1):
            rows.append({**base, "span_no": i, "span_text": s["span_text"],
                         "start_char": s["start_char"], "end_char": s["end_char"],
                         "label": s["label"], "confidence": s["confidence"],
                         "flag": s.get("flag", ""),
                         "parent_span_id": s.get("parent_span_id", ""),
                         "note": s.get("note", "")})
    return pd.DataFrame(rows, columns=FORM_A1_COLUMNS)


def committed_token_idxs(toks: list, spans: list) -> set[int]:
    out = set()
    for s in spans:
        for i, (_t, a, b) in enumerate(toks):
            if a < s["end_char"] and b > s["start_char"]:
                out.add(i)
    return out


def highlight(sent: str, toks: list, sel: set[int], committed: set[int]) -> str:
    out, prev = [], 0
    for i, (t, a, b) in enumerate(toks):
        out.append(esc(sent[prev:a]))
        chip = esc(t)
        if i in sel:                       # in-progress selection -> yellow
            chip = f"<mark style='background:#ffd966;border-radius:3px'>{chip}</mark>"
        elif i in committed:               # already-saved span -> green
            chip = f"<mark style='background:#b6e3b6;border-radius:3px'>{chip}</mark>"
        out.append(chip)
        prev = b
    out.append(esc(sent[prev:]))
    return "".join(out)


# --------------------------------------------------------------------------- UI
st.set_page_config(page_title="Anotasi Data Acuan", layout="wide")
st.markdown(
    "<style>[data-testid='stToolbar'],#MainMenu,footer{visibility:hidden}"
    "mark{padding:0 1px}</style>", unsafe_allow_html=True)
# Identity and split. In API mode BOTH come from the server-side token: the
# client never names itself, so passing ?annotator=AI cannot open another
# annotator workspace, and a practice token loads the practice split instead of
# the pilot. In local mode (no API configured) the old ?annotator= link applies.
if API_URL and not _api_token():
    # A collector IS configured but this visit carries no token, so it is a bad
    # link — not a request for local mode. Falling through to the local branch
    # would render a fully working annotator UI whose judgements go to
    # DATA/gold_standard/annotations/<split>_<code>.json instead of the
    # collector, where gold_standard/iaa.py would later read them as if they
    # were real pilot work. That contamination has already happened once in this
    # study (see annotation_server/auth.py). Refuse instead.
    st.error("Tautan yang Anda gunakan tidak lengkap. Mohon buka kembali tautan pribadi "
             "yang dikirimkan peneliti kepada Anda, atau hubungi peneliti untuk meminta "
             "tautan baru.")
    st.caption("Keterangan teknis: tautan tidak memuat kode akses (token).")
    st.stop()

if api_enabled():
    try:
        _who = api_whoami()
    except Exception as exc:                        # noqa: BLE001
        st.error("Tautan ini belum dapat diverifikasi, atau server anotasi sedang tidak "
                 "dapat dihubungi. Silakan coba lagi beberapa saat lagi. Bila masalah "
                 "berlanjut, mohon hubungi peneliti.")
        st.caption(f"Keterangan teknis: {type(exc).__name__}")
        st.stop()
    if _who.get("admin"):
        render_admin()                               # stops: the overview, never a workspace
    code, split = _who.get("annotator", ""), _who.get("split", "")
    if code not in ANNOTATORS or not split:
        st.error("Tautan ini tidak terhubung dengan anotator mana pun. Mohon hubungi "
                 "peneliti untuk meminta tautan yang benar.")
        st.stop()
    with st.sidebar:
        st.header("Anotator")
        st.markdown(f"**{code} — {ANNOTATORS[code]}**")
        if split != "pilot_100":
            st.warning("Mode latihan. Anotasi pada halaman ini hanya untuk berlatih dan "
                       "tidak dipakai sebagai data acuan. Anotasi yang sebenarnya "
                       "dilakukan melalui tautan pilot yang dikirimkan peneliti.")
        st.caption("Pedoman: AG-RPL-LIMA-v3.0 beserta Adendum 1. Jawaban Anda disimpan di "
                   "server setiap kali Anda menekan Simpan, menambahkan atau menghapus "
                   "span, atau berpindah kalimat.")
else:
    split = os.environ.get("GS_SPLIT", "pilot_100")
    qp = st.query_params.get("annotator", "")
    with st.sidebar:
        st.header("Anotator")
        if qp in ANNOTATORS:
            code = qp
            st.markdown(f"**{code} — {ANNOTATORS[code]}**")
        else:
            code = st.selectbox("Kode anotator", list(ANNOTATORS),
                                format_func=lambda c: f"{c} — {ANNOTATORS[c]}")
        st.caption(f"Pedoman: AG-RPL-LIMA-v3.0 beserta Adendum 1. Kumpulan kalimat: "
                   f"{split}. Jawaban disimpan di komputer ini.")

try:
    sample = (sentences_from_api(API_URL, _api_token()) if api_enabled()
              else load_sample(split))
except FileNotFoundError:
    st.error(f"Kumpulan kalimat {split} belum tersedia.")
    st.caption("Keterangan untuk peneliti: jalankan python -m gold_standard.sample.")
    st.stop()
except Exception as exc:                            # noqa: BLE001
    # In API mode this is a DEPLOYMENT fault (collector down, or its sample CSV
    # missing), not something the annotator can fix by retrying — so say so
    # plainly instead of showing a stack trace to a domain expert.
    st.error("Kalimat belum dapat dimuat dari server anotasi. Anotasi yang sudah Anda "
             "simpan tetap aman. Silakan coba lagi beberapa saat lagi, atau hubungi "
             "peneliti bila masalah berlanjut.")
    st.caption(f"Keterangan teknis: {type(exc).__name__}")
    st.stop()
if sample.empty:
    st.error(f"Kumpulan kalimat {split} kosong. Mohon hubungi peneliti.")
    st.stop()

if "ann" not in st.session_state or st.session_state.get("ann_code") != code:
    st.session_state.ann = load_ann(split, code)
    st.session_state.ann_code = code
    # What the collector holds at the start of this visit: a save sends only the
    # sentences that differ from it (save-sync-v1; local mode does not use it).
    st.session_state["_synced"] = (save_sync.snapshot(st.session_state.ann)
                                   if api_enabled() else {})
    # Open where the annotator stopped: the last sentence of the list that has an answer
    # (the researcher, 2026-12-31; until then every visit opened on sentence 1). "Last" is
    # by the order of the list: the collector does not send the page any save times.
    st.session_state.idx = max(
        (n for n, s in enumerate(sample["sentence_id"])
         if (st.session_state.ann.get(s) or {}).get("relevance")), default=0)
ann = st.session_state.ann
st.session_state.setdefault("pills_nonce", 0)


def persist_sid(psid: str) -> None:
    """Save sentence-level answers for `psid`, reading the keyed widget state.
    Writes a record ONLY if the sentence was actually judged (relevance set), so
    navigating past an untouched sentence never fabricates a label.

    has_5tag is stored EXACTLY as the annotator answered it — never derived from
    the spans, never defaulted. It used to be forced to 'YA' whenever a span
    existed, forced to 'TIDAK' for NON_RELEVANT, and defaulted to 'TIDAK' when
    the radio was untouched. That made the has_5tag agreement statistic largely an
    artefact of this UI rather than three independent expert judgements, so no
    reliability figure could be claimed for it. An unanswered radio is now stored
    blank, and the IAA step treats blank as 'not answered' (it cannot count as
    agreement) and routes the sentence to adjudication."""
    r = st.session_state.get(f"rel::{code}::{psid}")
    if not r:
        # After a save that failed, the answers are in `ann` but their fields may be gone
        # from the screen: send what is still unsent before the sentence is left.
        if api_enabled():
            save_ann(split, code, ann)
        return
    rec = ann.setdefault(psid, {})
    rec["relevance"] = r
    rec["has_5tag"] = st.session_state.get(f"has5::{code}::{psid}") or ""
    sflag = st.session_state.get(f"sflag::{code}::{psid}", "")
    rec["flag"] = sflag
    rec["note"] = (st.session_state.get(f"snote::{code}::{psid}") or "").strip()
    ann[psid] = rec
    save_ann(split, code, ann)


done = sum(1 for s in sample["sentence_id"] if ann.get(s, {}).get("relevance"))
with st.sidebar:
    st.progress(done / len(sample), text=f"{done} dari {len(sample)} kalimat sudah dinilai")
    jump = st.number_input("Pindah ke kalimat nomor", 1, len(sample), st.session_state.idx + 1)
    target = int(jump) - 1
    if target != st.session_state.idx:                # persist the sentence we leave
        persist_sid(sample.iloc[st.session_state.idx]["sentence_id"])
        st.session_state.pills_nonce += 1
        st.session_state.idx = target
        st.rerun()
    # Every judged sentence whose relevance, has_5tag and spans contradict each other
    # (has5-consistency-v1, approved 2026-12-11 after the practice round: EXP-063 and
    # EXP-067). The open sentence is read from the answers on screen, not yet saved.
    _now = sample.iloc[st.session_state.idx]["sentence_id"]
    _live = {f: st.session_state[k] or "" for f, k in (
        ("relevance", f"rel::{code}::{_now}"), ("has_5tag", f"has5::{code}::{_now}"))
        if k in st.session_state}
    open_issues = has5_check.issues(list(sample["sentence_id"]), ann, {_now: _live})
    st.divider()
    st.markdown("**Perlu diperiksa kembali**")
    if open_issues:
        st.caption("Pada kalimat berikut, jawaban relevansi, has_5tag, dan span belum "
                   "saling sesuai. Klik untuk membuka kalimatnya.")
        for _no, _psid, _codes in open_issues:
            if st.button(f"Kalimat {_no}: {has5_check.describe(_codes)}",
                         key=f"issue::{_psid}", use_container_width=True):
                if _no - 1 != st.session_state.idx:
                    persist_sid(_now)
                    st.session_state.pills_nonce += 1
                    st.session_state.idx = _no - 1
                st.rerun()
    elif done:
        st.caption("Tidak ada. Jawaban has_5tag pada semua kalimat yang sudah dinilai "
                   "sesuai dengan span-nya.")
    st.divider()
    if st.button("Siapkan Formulir A-1 (CSV)", use_container_width=True):
        csv = to_form_a1(sample, ann, code).to_csv(index=False).encode("utf-8")
        st.download_button("Unduh Formulir A-1 (CSV)", csv,
                           file_name=f"{split}_{code}_form_a1.csv",
                           use_container_width=True)
    st.download_button("Unduh salinan anotasi (JSON)",
                       json.dumps(ann, ensure_ascii=False, indent=2).encode("utf-8"),
                       file_name=f"{split}_{code}.json", use_container_width=True)

i = st.session_state.idx
rec = sample.iloc[i]
sid = rec["sentence_id"]
cur = ann.get(sid, {})
toks = tokenize(rec["sentence_text"])
nonce = st.session_state.pills_nonce
sel_key = f"pills::{sid}::{nonce}"
sel = sorted(st.session_state.get(sel_key, []) or [])
sel_set = set(sel)
committed = committed_token_idxs(toks, cur.get("spans", []))

# One collapsed panel holds all the help (visual-guide-v1; the researcher, 2026-12-11: "a
# visualizer or infographic ... understand the guide easier", "keep the UI clean and
# user-friendly"). It replaced the short text guide and the SS/WB panel, which is a tab.
with st.expander("📖 Panduan anotasi bergambar: alur kerja, lima tag, batas span, contoh, "
                 "dan SS atau WB"):
    visual_guide.show(st, SS_WB_HELP)

st.subheader(f"Kalimat {i + 1} dari {len(sample)}")
st.caption(f"Negara: {rec['country_iso']} · Sumber: {rec['site']} · Bahasa: "
           f"{rec['posting_language']} · Periode: {rec['quarter']} · Kode kalimat: {sid}")
ctx = []
if rec["previous_sentence"]:
    ctx.append(f"<span style='color:#999'>… {esc(rec['previous_sentence'])}</span>")
ctx.append(f"<div style='font-size:1.3rem;font-weight:600;line-height:1.6;margin:"
           f".4rem 0'>{highlight(rec['sentence_text'], toks, sel_set, committed)}</div>")
if rec["next_sentence"]:
    ctx.append(f"<span style='color:#999'>{esc(rec['next_sentence'])} …</span>")
st.markdown("".join(ctx), unsafe_allow_html=True)
st.divider()

# --- sentence-level judgement (keyed per annotator+sentence; blank until chosen) --
c1, c2 = st.columns(2)
rel = c1.radio(
    "Relevansi kalimat", RELEVANCE,
    index=RELEVANCE.index(cur["relevance"]) if cur.get("relevance") in RELEVANCE else None,
    key=f"rel::{code}::{sid}")
has5 = c2.radio(
    "has_5tag: apakah kalimat ini memuat sedikitnya satu dari lima tag?", HAS_5TAG,
    index=HAS_5TAG.index(cur["has_5tag"]) if cur.get("has_5tag") in HAS_5TAG else None,
    horizontal=True, key=f"has5::{code}::{sid}")
sc1, sc2 = st.columns([1, 3])
sc1.selectbox("Penanda untuk kalimat (bila perlu)", list(FLAGS),
              index=list(FLAGS).index(cur.get("flag", "")) if cur.get("flag", "") in FLAGS else 0,
              format_func=flag_label, key=f"sflag::{code}::{sid}")
sc2.text_input("Catatan untuk kalimat (misalnya alasan penanda OUT_OF_SCHEMA: pendidikan, "
               "pengalaman, atau sertifikasi)",
               value=cur.get("note", ""), key=f"snote::{code}::{sid}")
# Consistency prompts: the app no longer rewrites has_5tag, so any contradiction
# is shown to the annotator to resolve themselves (their answer is the datum).
if has5 is None:
    # The second sentence of this prompt (that the system no longer fills the field) was
    # removed at the researcher's request, 2026-12-03: not relevant to annotators.
    st.warning("Pertanyaan has_5tag belum dijawab.")
elif has5 == "YA" and not cur.get("spans"):
    # A warning, not a grey caption: the caption did not stop a YA without spans in the
    # practice round (EXP-063). Guideline §3.3: every entity of a YA sentence is a span.
    st.warning("Anda menjawab has_5tag YA, tetapi kalimat ini belum memiliki span. Menurut "
               "Pedoman Bagian 3.3, setiap entitas pada kalimat ini dicatat sebagai span. "
               "Silakan tandai span-nya pada bagian di bawah.")
elif has5 == "TIDAK" and cur.get("spans"):
    st.warning("Anda menjawab has_5tag TIDAK, tetapi kalimat ini sudah memiliki span. "
               "Mohon periksa kembali salah satunya agar keduanya sesuai.")
if rel == "NON_RELEVANT" and has5 == "YA":
    st.warning("Menurut Pedoman Bagian 3.2, kalimat NON_RELEVANT seharusnya dijawab "
               "has_5tag TIDAK.")

# --- span capture (only for RELEVANT sentences) ---------------------------------
st.markdown("#### Menandai span")
st.caption("🟨 Kuning: kata yang sedang Anda pilih. 🟩 Hijau: span yang sudah ditambahkan.")
if rel != "RELEVANT":
    st.info("Span hanya ditandai pada kalimat RELEVANT. Bila kalimat ini relevan, silakan "
            "pilih RELEVANT di atas terlebih dahulu.")
# st.pills identifies chips by their displayed label, so repeated words collide;
# append i zero-width spaces to make every label unique while looking identical.
st.pills("Klik kata-kata yang membentuk span. Kata-kata itu harus berdampingan.",
         options=list(range(len(toks))),
         format_func=lambda n: toks[n][0] + "​" * n,
         selection_mode="multi", key=sel_key,
         disabled=(rel != "RELEVANT"))
span_text, span_start, span_end = "", 0, 0
if sel:
    if sel != list(range(sel[0], sel[-1] + 1)):
        st.warning("Kata-kata yang dipilih tidak berdampingan. Span diambil dari kata "
                   "pertama sampai kata terakhir yang dipilih.")
    span_start, span_end = trim_span(
        rec["sentence_text"], toks[sel[0]][1], toks[sel[-1]][2])
    span_text = rec["sentence_text"][span_start:span_end]
    if span_start == span_end:
        st.warning("Pilihan Anda hanya berisi tanda baca, sehingga belum ada teks span.")
    else:
        st.success(f"Span yang dipilih: «{span_text}» (posisi karakter "
                   f"{span_start}–{span_end})")

s1, s2, s3 = st.columns(3)
label = s1.selectbox("Label", [""] + list(TAGS), key=f"label::{nonce}",
                     format_func=lambda c: "Pilih label" if c == "" else f"{c} — {TAGS[c]}",
                     help="\n\n".join(f"**{c}**: {TAG_HELP[c]}" for c in TAGS))
conf = s2.selectbox("Tingkat keyakinan", [""] + CONFIDENCE, key=f"conf::{nonce}",
                    format_func=lambda x: "Pilih tingkat keyakinan" if x == "" else f"{x} — {CONF_WORD[x]}")
flag = s3.selectbox("Penanda untuk span (bila perlu)", list(FLAGS), key=f"flag::{nonce}",
                    format_func=flag_label)
parent = ""
if flag == "OP" and cur.get("spans"):
    parent = st.selectbox("Span induk (parent_span_id) untuk span yang bertumpang tindih",
                          [""] + list(range(1, len(cur["spans"]) + 1)),
                          key=f"parent::{nonce}")
note = st.text_input("Catatan untuk span (wajib diisi bila ada penanda atau tingkat "
                     "keyakinan 2 ke bawah)", key=f"note::{nonce}")

# Form reminders for the span being marked (span-form-checks-v1, the researcher's request of
# 2026-12-11): rules 6.3, 6.5, 6.8 and 6.9 only, shown and never enforced. Nothing here
# judges a label or a missed entity (§10.1: no model output in front of the expert).
reminders = span_checks.check(
    {"span_text": span_text, "start_char": span_start, "end_char": span_end, "label": label,
     "flag": flag, "parent_span_id": parent},
    cur.get("spans", [])) if rel == "RELEVANT" and span_text else []
if reminders:
    st.warning("\n\n".join(r["text"] for r in reminders)
               + "\n\n*Ini hanya pengingat tentang bentuk span. Bila Anda yakin, span tetap "
                 "dapat ditambahkan.*")

note_required = flag != "" or (conf != "" and conf <= 2)
add_disabled = (rel != "RELEVANT" or not sel or span_start == span_end
                or label == "" or conf == "" or (note_required and not note.strip()))
if st.button("➕ Tambah span", disabled=add_disabled, type="primary"):
    cur.setdefault("spans", []).append(
        {"span_text": span_text, "start_char": span_start, "end_char": span_end,
         "label": label, "confidence": conf, "flag": flag,
         "parent_span_id": parent, "note": note.strip()})
    cur["relevance"] = "RELEVANT"
    # has_5tag is NOT inferred from the presence of a span — it stays the
    # annotator's own answer so the agreement statistic measures their judgement
    # rather than this UI's bookkeeping. A contradiction (span present but
    # has_5tag=TIDAK) is surfaced below for the annotator to resolve themselves.
    cur["has_5tag"] = st.session_state.get(f"has5::{code}::{sid}") or ""
    cur["flag"] = st.session_state.get(f"sflag::{code}::{sid}", "")
    cur["note"] = (st.session_state.get(f"snote::{code}::{sid}") or "").strip()
    ann[sid] = cur
    # Fresh chips and span widgets, set before the save: if the save fails, the span is in
    # the list already and must not stay selected, or a second press would add it twice.
    st.session_state.pills_nonce += 1
    save_ann(split, code, ann)
    st.rerun()
if rel == "RELEVANT" and sel and label == "":
    st.caption("Silakan pilih label terlebih dahulu untuk menambahkan span.")
if rel == "RELEVANT" and sel and conf == "":
    st.caption("Silakan pilih tingkat keyakinan terlebih dahulu.")
if note_required and not note.strip():
    st.caption("Catatan wajib diisi karena span ini memiliki penanda atau tingkat "
               "keyakinan 2 ke bawah.")

if cur.get("spans"):
    st.markdown("**Span yang sudah ditambahkan pada kalimat ini:**")
saved_reminders = span_checks.check_saved(cur.get("spans", []))
for n, s in enumerate(cur.get("spans", [])):
    cols = st.columns([5, 3, 2, 1])
    cols[0].markdown(f"**{n + 1}.** «{esc(s['span_text'])}»")
    extra = (f" · {FLAGS.get(s['flag'], s['flag'])}" if s.get("flag") else "") + \
            (f" · span induk {s['parent_span_id']}" if s.get("parent_span_id") else "")
    cols[1].write(f"{s['label']} · keyakinan {s['confidence']}{extra}")
    cols[2].caption(f"posisi {s['start_char']}–{s['end_char']}")
    if cols[3].button("🗑", key=f"del{sid}{n}", help="Hapus span ini"):
        cur["spans"].pop(n)
        ann[sid] = cur
        save_ann(split, code, ann)
        st.rerun()
    if n in saved_reminders:
        st.caption("⚠️ Pengingat: " + "; ".join(r["short"] for r in saved_reminders[n])
                   + ". Bila perlu, hapus span ini lalu tandai ulang.")

st.divider()
n1, n2, n3 = st.columns(3)
if n1.button("⟵ Sebelumnya", disabled=i == 0, use_container_width=True):
    persist_sid(sid)
    st.session_state.pills_nonce += 1
    st.session_state.idx = max(0, i - 1)
    st.rerun()
if n2.button("💾 Simpan kalimat", use_container_width=True):
    persist_sid(sid)
    if st.session_state.get(f"rel::{code}::{sid}"):
        st.success("Jawaban untuk kalimat ini sudah tersimpan.")
    else:
        st.warning("Mohon pilih relevansi kalimat terlebih dahulu sebelum menyimpan.")
if n3.button("Berikutnya ⟶", disabled=i >= len(sample) - 1, use_container_width=True):
    persist_sid(sid)
    st.session_state.pills_nonce += 1
    st.session_state.idx = min(len(sample) - 1, i + 1)
    st.rerun()
if i >= len(sample) - 1 and open_issues:
    st.warning(f"Ini kalimat terakhir. Masih ada {len(open_issues)} kalimat yang perlu "
               "diperiksa kembali; daftarnya ada di bagian samping (Perlu diperiksa kembali).")
