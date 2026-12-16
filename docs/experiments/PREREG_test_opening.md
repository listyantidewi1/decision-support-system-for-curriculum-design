# Registration: how the sealed test set is opened

Status: **REGISTERED 2026-12-16**, at the researcher's word of that day ("fix and settle the
rule to enable the sealed test set. Remember, proposal can be implemented differently as long
as it is for the better towards the main goal"). Written by the developer. The promotors have
not seen it yet.

State of the data at registration: no split has been drawn, no test label exists, and
`test_open_log.jsonl` does not exist. The pilot annotation is in progress; the main sample
(1,200 sentences), from which the test set comes, is not drawn.

Code: `gold_standard/seal.py`, version **`test-opening-v1`**. Tests: `tests/test_split_seal.py`.

## What the proposal says

Section 3.3.3: selection is done on the development set, and "test set serta jendela hold-out
temporal hanya dibuka satu kali untuk konfigurasi terpilih".

## Why that sentence needed a rule

Read word for word, only the selected configuration could ever be scored on the test set. The
same proposal compares E0 to E6 and reports paired tests between them, and that comparison is
worth most on sentences that no configuration was chosen on. The code, on the other side, let
every new configuration open the test set once: somebody could try model after model on the
test set and report the best. Each opening was logged, but none was refused.

## The rule (general procedure)

1. Configurations are chosen and tuned on the development set only.
2. **Before** the test set is opened, a list is written down with `declare_opening`: the one
   configuration selected on the development set, the comparators it will be reported against
   (baselines and ablations), how the selected one was chosen, and who declares it.
3. The test set is then opened once for that list. Each configuration on it is scored one time.
4. The list can be rewritten while the test set is closed; earlier lists stay in the file. After
   the first score the list is final, and a list changed by hand is refused.
5. A configuration that is not on the list is refused. Without a list, the test set opens for
   one configuration only.
6. A forced opening needs a written reason, is logged, and gives a score marked
   `confirmatory: false`. Such a score is exploratory and is never reported as the result.
7. **The test scores do not choose.** The headline result is that of the selected
   configuration, also when a comparator scores higher; that is then reported as a finding.

## This study's values

| Item | Value |
|---|---|
| Splits it applies to | each split id separately (grouped random, temporal, cross-country) |
| Comparators | to be named in the list before the opening: those of E0 to E6 and D1 to D3 that were finished on the development set |
| Who declares | the researcher |

The temporal hold-back of January to June 2027 keeps its own rule
(`PREREG_temporal_holdback.md`); this document does not change it.

## Known limit

The scorer gives totals only, never errors per sentence. A paired test between two
configurations on the test set therefore still needs a function that compares two sets of
predictions inside the sealed module. It is not built; it must be built and tested before the
opening, and it changes nothing in this rule.

## Difference from the proposal

The proposal names the selected configuration only. This rule also scores the comparators named
beforehand, in the same single opening. Reason: the comparison of extractors is a main result of
the study, and naming the list first protects it against trying models on the test set.

## Evidence (amend this section only)

2026-12-16: registered. Found by an outside audit (Gemini) and confirmed in the code the same
day (experiment log, EXP-080).
