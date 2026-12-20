# Companion arXiv Preprints Manifest (Tracks A v2, B v3, C v2, D v1)

All four companion manuscripts were audited on **2026-12-16** (Wave 12 Final Sync + concurrent **Operator Language Model (`OLM`, `arXiv:2612.22806`)** Related-Work & BibTeX update on Tracks C v2 and D v1) and verified via clean-room dual-mode TeX Live 2025 compilation (`pdflatex` x3 with bundled `.bbl` AND fresh `pdflatex -> bibtex -> pdflatex` x3, `0`-byte `.bbl` diff, `0` errors, `0` warnings, `0` undefined refs/cites, `0` overfull/underfull `\hbox`, `0` AppleDouble `._*` entries).

All **`30/30` unique arXiv references** across the four `.bib` files were verified live against the arXiv API (`export.arxiv.org`), including `toscano2026operatorlanguagemodel` (`arXiv:2612.22806`) added on 2026-12-16.

## Submission DAG & Verified Artifact Digests

Submission order follows the strict companion citation DAG (`A v2 -> B v3 -> C v2 -> D v1`):

| Seq | Track | Pages / Figs / Tables | Primary (Cross-List) | License | Source Bundle Size & SHA-256 | Reference PDF SHA-256 |
|---:|---|---|---|---|---|---|
| 1 | **Paper-Track A v2** | `22` pp / `14` figs / `14` tables | `cs.LG` (`cs.RO`, `physics.comp-ph`, `cs.AI`) | `CC BY 4.0` | `3,194,018` B (`3.05 MiB`)<br>`dacc669eff7c73a61e5b5916aa5f001445f85b2209fa254372d5d8af50d21a72` | `74d36b8ebd29d99051296e9e13cfe14310b9d59b344a7db03ea103d0fef414f2` |
| 2 | **Paper-Track B v3** | `11` pp / `6` figs / `7` tables | `cs.RO` (`cs.LG`, `eess.SY`, `physics.comp-ph`, `cs.AI`) | `CC BY 4.0` | `2,012,302` B (`1.92 MiB`)<br>`e5a4393bf1c00f9984d62e97861d4564bedf25ba35a0a437c20b91257df51beb` | `b214f181c85efdbe3c5acb2c1014d6d51508adba0d2202ec27c47f87f9b5b201` |
| 3 | **Paper-Track C v2** *(incl. Dec 16 `OLM` sync)* | `11` pp / `4` figs / `6` tables | `cs.LG` (`physics.comp-ph`, `cs.RO`, `cs.AI`) | `CC BY 4.0` | `2,104,821` B (`2.01 MiB`)<br>`bf40ca852ddeb0fbd3251965cee8a81106ecd04b927f1923bc38953416767abe` | `f9a09509eae3c2d9cce9b5000aa6f052aef90338e03fdad91a25037901970b7a` |
| 4 | **Paper-Track D v1** *(incl. Dec 16 `OLM` sync)* | `9` pp / `3` figs / `4` tables | `cs.RO` (`cs.LG`, `cs.AI`, `physics.comp-ph`) | `CC BY 4.0` | `1,148,521` B (`1.10 MiB`)<br>`b0ba16bd2a84c77451184c7b07b132ebf1382f23eb5a6d4a7eadd3e5a4c6b62e` | `1b631e3d35e523a98c8cadbb0f9b5cbb67a8321ebbd8833e6d19ec65d2808473` |

## Key Dec 16 Synchronization Highlights

- **Operator Language Model (`OLM`, `arXiv:2612.22806`) positioning:** Added explicit comparative discussion and verified BibTeX entry (`toscano2026operatorlanguagemodel`) to **Track C v2** (`ThermoForge`/`Stage 4D` non-spectral moving-source 3D Stefan phase change, multi-pass deposition, and 3D `J2` elastoplasticity vs. `OLM`'s 30 smooth spectral PDE families) and **Track D v1** (real 715-FPS camera assimilation and 3D Stefan Kalman filtering vs. 1D `OLM-EnKF`).
- **`WP-C4c` fallback parity fix verified:** `stage5_science/wp_c4c_pilgerschritt_stretch.py` evaluates `Stage 4D` directly on `base_sol_kin` (`L787`), eliminating the uninitialized `1e9` sentinel on the `2/50` conservative fallback rows.
- **Data IP governance:** Raw `pulse700fps` high-speed HDF5 camera files (`t9_.h5`–`t12_.h5`) are not redistributed in this repository or in Hugging Face artifact staging pending written third-party/partner IP clearance.
