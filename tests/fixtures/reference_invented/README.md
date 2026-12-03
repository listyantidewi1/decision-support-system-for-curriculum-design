# An INVENTED reference, for tests only

Everything in this folder is invented for `tests/test_reference_spektrum.py` and
`tests/test_reference_coverage.py`: the decrees, the bidang, the programme, the two
konsentrasi, the learning outcomes and the page texts under `source_texts/`. None of it
exists, and none of it may be cited or copied into `DATA/spektrum_keahlian/`.

It has the layout of the real reference (`DATA/spektrum_keahlian/reference_v1/`): an index
(`spektrum_ti.json`), the units (`cp_units.json`) and, so that the check of a keyed text
against its page can be tested without the researcher's PDFs, two page-text files under the
names the real extracts carry. Its rows are marked verified by "invented" so that both paths
of the loader can be tested; a test turns them to unverified in a temporary copy.
