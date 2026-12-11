# Lexicon v5

`v5` is `v4` plus entries derived from **ESCO**, the European classification of Skills, Competences, Qualifications and Occupations, version 1.2.1, published by the European Commission. The ICT branch (ISCED-F 061, 355 concepts) was read from the published download *ESCO dataset - v1.2.1 - classification - en - csv*. The concepts were sorted into technology names and knowledge terms by the rules of `fivetag/build_lexicon_v3.py`, run by `fivetag/build_lexicon_v5.py`; this list has been modified from the original and is not an ESCO product. `ESCO_DERIVATION.tsv` traces every entry to its ESCO concept; `ESCO_ICT.tsv` keeps each concept's URI and parent group.

`v5` is the successor of `v3` (same rules; v3 read an unrecorded ESCO version through the web service and sat on `v2`). `v3` is unchanged.

Three rules were added to v3's because the download's labels are written differently from the web service's (see the head of `build_lexicon_v5.py`); entries each one changed in this build:

- `alt_label_must_be_a_name`: on, 24 entries
- `vendor_led_title_is_product`: on, 2 entries
- `stoplist_bars_knowledge_terms`: on, 1 entries

- input file: `skills_en.csv`, SHA-256 `d03b10efca94b4bcfa260a992cfde89c375f0fa12095d6662a663cfd2f9f2950`
- input file: `broaderRelationsSkillPillar_en.csv`, SHA-256 `56b70f4852b1f53c6192c979310c34c93f95436621d907083cf0d55b51d8e42d`
- input file: `skillGroups_en.csv`, SHA-256 `644b68a174299eb05336eec36e0716c4671a0c6bdd4ac268803ecd6533dc739d`
- technology entries added: 182
- knowledge terms added: 203

---

Inherited from `v4`:

# Lexicon v4

`v4` is `v1` plus technology names derived from the O*NET 31.0 Database (August 2026 release), file *Software Skills*, by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), used under the CC BY 4.0 licence. The names were filtered (SOC 15-12xx, Hot Technology or In Demand) and rewritten by the rules of `fivetag/build_lexicon_v2.py`, run by `fivetag/build_lexicon_v4.py`; this list has been modified from the original and is not an O*NET product. `ONET_DERIVATION.tsv` traces every added entry to the O*NET name it came from; its column `onet_commodity_title` holds the O*NET 31.0 *Element Name* (the successor of the commodity title of 30.2).

`v4` is the successor of `v2` (same base, same rules, O*NET 30.2). `v2` is unchanged.

- input file: `software_skills.csv`, SHA-256 `6aabb96b464288db849580e6510530efff3f80e25dde2bb23f1fc36bb526b016`
- O*NET names used: 199
- entries added to `technologies.txt`: 170
- all other files: identical to `v1`
