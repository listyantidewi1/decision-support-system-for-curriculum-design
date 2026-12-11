# Lexicon v4

`v4` is `v1` plus technology names derived from the O*NET 31.0 Database (August 2026 release), file *Software Skills*, by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), used under the CC BY 4.0 licence. The names were filtered (SOC 15-12xx, Hot Technology or In Demand) and rewritten by the rules of `fivetag/build_lexicon_v2.py`, run by `fivetag/build_lexicon_v4.py`; this list has been modified from the original and is not an O*NET product. `ONET_DERIVATION.tsv` traces every added entry to the O*NET name it came from; its column `onet_commodity_title` holds the O*NET 31.0 *Element Name* (the successor of the commodity title of 30.2).

`v4` is the successor of `v2` (same base, same rules, O*NET 30.2). `v2` is unchanged.

- input file: `software_skills.csv`, SHA-256 `6aabb96b464288db849580e6510530efff3f80e25dde2bb23f1fc36bb526b016`
- O*NET names used: 199
- entries added to `technologies.txt`: 170
- all other files: identical to `v1`
