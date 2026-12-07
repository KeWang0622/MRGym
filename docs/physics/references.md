# References

The papers and documents named in the scanner, the signal core, the checks and the comparison with measured data:
the record, what uses it, and how far it was checked. Papers of the design layer are in its module docstrings.

**How far a reference was checked** is the last column of every table:

- **abstract**: the value is stated in the abstract, and the abstract was read (tag [A] in `scanner/tissue.py`);
- **table, not re-checked**: the value is attributed to a table of the paper and was not compared with the full
  text (tag [T]);
- **full text**, **the document**, **the data**: read there;
- **not compared**: the formula is the one the paper is known for, written down by the authors of this package.
  A row of `mrgym validate` that is named checks the code against a separate calculation, not the citation;
- **to be verified**: a statement or number quoted from the abstract at second hand; nothing was read for this page;
- **not opened**: nothing of the paper was read.

**Records.** In the first two sections and under "Relaxation times", a DOI without a remark is a Crossref record
(`curl -s https://api.crossref.org/works/<DOI>`; 23 records, fetched 2026-11-24), as are Holz 2000 and Mills 1973.
"Record not fetched": the entry is what the source code states. Elsewhere the record is that of Europe PMC or
PubMed.

## Signal models and steady states

| Reference | Used in | Checked |
|---|---|---|
| R. R. Ernst, W. A. Anderson. *Rev Sci Instrum* 37(1):93-102, 1966. doi:10.1063/1.1719961 | `scanner/signal.py` (`spgr`) | not compared; S1, S4 |
| Y. Zur, M. L. Wood, L. J. Neuringer. *Magn Reson Med* 21(2):251-263, 1991. doi:10.1002/mrm.1910210210 | `validate.py` (S9) | not compared; S9 |
| C. Preibisch, R. Deichmann. *Magn Reson Med* 61(1):125-135, 2009. doi:10.1002/mrm.21776 | `validate.py` (S9) | not compared |
| V. L. Yarnykh. *Magn Reson Med* 57(1):192-200, 2007. doi:10.1002/mrm.21120 | `scanner/signal.py` (`afi`) | not compared; S2 |
| V. L. Yarnykh. *Magn Reson Med* 63:1610, 2010. Record not fetched | `tools/external/run_all.py` (L3.1 to L3.4): the operating points and the statement "below 2 %" of its abstract | to be verified |
| K. Nehrke. *Magn Reson Med* 61(1):84-92, 2009. doi:10.1002/mrm.21592 | `scanner/epg.py` (spoiler moments and RF phase increments of `afi`) | not compared; S5, S6 |
| M. Weigel. *J Magn Reson Imaging* 41(2):266-295, 2015. doi:10.1002/jmri.24619 | `scanner/epg.py` (state notation), `scanner/signal.py` | not compared; S5 to S8 |
| M. Weigel and others. *J Magn Reson* 205(2):276-285, 2010. doi:10.1016/j.jmr.2010.05.011 | `scanner/bloch.py`, `scanner/epg.py` (b-factors of the phase graph) | not compared; S6 checks the solver, not the formula |
| W. Hänicke, H. U. Vogel. *Magn Reson Med* 49(4):771-775, 2003. doi:10.1002/mrm.10410 | `validate.py` (`ssfp_fid`) | not compared; S7 |
| J. Hennig. *J Magn Reson* 78(3):397-407, 1988. doi:10.1016/0022-2364(88)90128-X | `scanner/signal.py` (`se`: refocusing efficiency sin²(β / 2)); the two-echo formulas of the datasheet supplement | not compared; S12, row N1 of the core |
| M. A. Bernstein, K. F. King, X. J. Zhou. *Handbook of MRI Pulse Sequences*. Elsevier, 2004. doi:10.1016/B978-0-12-092861-3.X5000-6 (the record lists no authors) | `scanner/signal.py` (`se`, "ch. 14") | not compared; the chapter number is not verified |
| R. Freeman, H. D. W. Hill. *J Magn Reson* 4(3):366-383, 1971. doi:10.1016/0022-2364(71)90047-3 | `scanner/signal.py` (`bssfp`) | not compared; S14 |
| K. Scheffler, S. Lehnhardt. *Eur Radiol* 13(11):2409-2418, 2003. doi:10.1007/s00330-003-1957-x | `scanner/signal.py` (`bssfp`) | not compared; S14 |

No publication is cited for the saturated steady states (`signal.mz_saturated`), the calibration of the slice
gradient (`rf.fwhm_factor`), the reduction of an echo train (`served.train_response`) and the bound of the line
basis (`served.line_basis`): they are derived in this package and checked by rows S16, S17, R13, R14, J8, J9, J12,
J13, J20 of `mrgym validate`.

## Image formation, RF, fields, noise, motion

| Reference | Used in | Checked |
|---|---|---|
| P. Jezzard, R. S. Balaban. *Magn Reson Med* 34(1):65-73, 1995. doi:10.1002/mrm.1910340111 | `validate.py` (K12) | not compared; K12 |
| H. Gudbjartsson, S. Patz. *Magn Reson Med* 34(6):910-914, 1995. doi:10.1002/mrm.1910340618 | `validate.py` (K16) | not compared; K16 |
| J. F. Schenck. *Med Phys* 23(6):815-850, 1996. doi:10.1118/1.597854 | `scanner/world.py` (field of an air sphere, susceptibility difference 9.4 ppm) | not compared; no row covers the dipole field |
| P. J. Beatty, D. G. Nishimura, J. M. Pauly. *IEEE Trans Med Imaging* 24(6):799-808, 2005. doi:10.1109/TMI.2005.848376 | `scanner/kspace.py` (Kaiser-Bessel kernel, width 4, shape 8.996) | not compared; the operator that uses the kernel: K2, K5 |
| D. C. Noll, D. G. Nishimura, A. Macovski. *IEEE Trans Med Imaging*, 1991. Record not fetched | `scanner/kspace.py`, `scanner/console.py` (homodyne reconstruction of partial Fourier data); K29, K30 | to be verified; the noise formula and the taper are written down by the authors of this package |
| J. Pauly, P. Le Roux, D. Nishimura, A. Macovski. *IEEE Trans Med Imaging*, 1991. doi:10.1109/42.75611 (record not fetched) | `scanner/rf.py` (hard-pulse cascade as Cayley-Klein parameters), `design/` | to be verified; the forward transform is checked numerically by R1, R2, L1.2 |
| S. J. Malik and others, 2011. Record not fetched | `scanner/rf.py`, `perturb.py`: 2D actual flip-angle imaging has systematic errors from the slice profile | to be verified |
| M. A. Dieringer and others. *PLOS ONE* 9:e91318, 2014. doi:10.1371/journal.pone.0091318 (Europe PMC; CC BY) | `validate.py` (R12), `tools/external` (L3.5), `tools/measured` (M2b), example 13: bias of uncorrected 2D variable-flip-angle T1, (-63 ± 1.5) % | full text: its phantom experiment and its pulse |
| B. T. Svedin, D. L. Parker, 2017. Record not fetched | the same places: 40 to 80 % underestimation of T1 without profile correction | to be verified |
| M. Zaitsev, J. Maclaren, M. Herbst. *J Magn Reson Imaging*, 2015 (PMC4517972; record not fetched) | `validate.py` (K25), `perturb.py`: periodic modulation of k-space lines gives coherent ghosts | to be verified; the ghost spacing is derived in `validate.py` |
| E. O. Stejskal, J. E. Tanner. *J Chem Phys* 42(1):288-292, 1965. doi:10.1063/1.1695690 (record not fetched) | `scanner/console.py` (`diffusion_b`), `scanner/served_checks.py` (J31 to J33) | not compared; the trapezoid form against the integral of the waveform (J32) |
| R. G. Newcombe. *Stat Med*, 1998. Record not fetched | `perturb.py` (`paired_difference`: interval for a difference of paired proportions) | to be verified; the coverage of the interval is checked by simulation in `tests/test_validity.py` |

## Tissue values (`scanner/tissue.py`)

**Relaxation times and the fat spectrum.**

| Reference | Used for | Checked |
|---|---|---|
| P. J. Wright and others. *Magn Reson Mater Phys* 21(1-2):121-130, 2008. doi:10.1007/s10334-008-0104-8 | T1 of white matter, grey matter, putamen and caudate at 1.5 and 3 T | abstract |
| W. D. Rooney and others. *Magn Reson Med* 57(2):308-318, 2007. doi:10.1002/mrm.21122 | T1 of cerebrospinal fluid | abstract |
| J. P. Wansapura and others. *J Magn Reson Imaging* 9(4):531-538, 1999. doi:`10.1002/(SICI)1522-2586(199904)9:4<531::AID-JMRI4>3.0.CO;2-L` | named for the T2 of grey and white matter at 3 T | not a source: its abstract is reported to print grey 80 / white 110 ms, the opposite of the table's 95 / 75 ms, which are tagged [C] |
| A. M. Peters and others. *Magn Reson Imaging* 25(6):748-753, 2007. doi:10.1016/j.mri.2007.02.014 | T2* of grey and white matter | table, not re-checked |
| G. J. Stanisz and others. *Magn Reson Med* 54(3):507-512, 2005. doi:10.1002/mrm.20605 | T1 and T2 of muscle, blood and spinal cord; Table 2 for `mt_table` (bound-pool fraction, exchange rate, bound-pool T2 at 3 T, and the 1.5 T values it lists) | relaxation: table, not re-checked; Table 2: full text (archived copy) |
| C. M. J. de Bazelaire and others. *Radiology* 230(3):652-659, 2004. doi:10.1148/radiol.2303021331 | T1 and T2 of abdominal organs, fat and marrow | 3 T: abstract; 1.5 T: table, not re-checked |
| G. Hamilton and others. *NMR Biomed* 24(7):784-790, 2011. doi:10.1002/nbm.1622 | the measured liver fat spectrum (Table 3: 4.7, 3.9, 0.6, 12.0, 70.0 and 8.8 % at 5.3, 4.2, 2.75, 2.1, 1.3 and 0.9 ppm); rows M4.1, M4.2 | Table 3, full text (PMC3860876). It is not the list of `tissue.FAT_PEAKS` |
| D. Hernando and others. *Magn Reson Med* 77(4):1516-1524, 2017. doi:10.1002/mrm.26228 (Europe PMC; PMC4835219); data doi:10.5281/zenodo.48266 (CC0) | `tissue.FAT_PEAKS`: the six-peak fat model (shifts -3.90, -3.50, -2.70, -2.04, -0.49, 0.50 ppm after a shift of 0.1 ppm for room temperature; amplitudes 0.087, 0.694, 0.128, 0.004, 0.039, 0.048); the table holds it without that shift. Rungs M4, M8 | the sentence of the Methods, full text; the data and its README. Against Hamilton's Table 3: amplitudes within 0.8 points, the glycerol peak at 4.31 ppm where the table has 4.2 |

Values tagged [C] have no source: T2 and T2* of deep grey matter, skull, skin, bowel fluid, T2* of abdominal tissue
and all lesion classes. Most proton densities carry no tag: treat them as [C]. [limits.md](limits.md), block 14,
says what that means.

**Diffusion coefficients** (`ADC_SOURCES`: the numbers and the quoted statements are in that table; a value that
lies outside its source is marked in `ADC_OUTSIDE_SOURCE`).

| Reference | Used for | Checked |
|---|---|---|
| Helenius and others. *AJNR* 23(2):194-199, 2002 (PMID 11847041) | white matter, cortical and deep grey matter (0.70 ± 0.03, 0.89 ± 0.04, 0.75 ± 0.03 × 10⁻³ mm²/s); lateral ventricle (Table 1) | abstract and full text |
| Annet and others. *Neuroradiology* 44:326, 2002 (PMID 11914809) | cerebrospinal fluid | abstract |
| Kılıçkesmez and others. *Diagn Interv Radiol* 14(2):83-87, 2008 (PMID 18553281) | liver, spleen, renal cortex and medulla, pancreas; the table's liver (1.10) lies below the abstract's range (1.34 to 1.77) | abstract |
| Bruegel and others. *Eur Radiol* 18:477, 2008 (PMID 17960390); Yoshikawa and others. *AJR* 187:1521, 2006 (PMID 17114546) | liver, a second and third source; liver lesions | abstract |
| Zaraiskaya and others. *J Magn Reson Imaging* 24:402, 2006 (PMID 16823776) | skeletal muscle (calf) | abstract |
| Weedall and others. *BJR Open* 6:tzae002, 2024 (PMC10873271) | lumbar muscles | full text |
| Funck and others. *Magn Reson Med* 79:2752, 2018 (PMID 28940621) | blood, ex vivo | abstract |
| Mamata and others. *J Magn Reson Imaging* 22:38, 2005 (PMID 15971186) | spinal cord | abstract |
| Skwierawska and others. *Diagnostics* 14:934, 2024 (PMC11083106) | skin | full text |
| Dietrich and others. *NMR Biomed* 30:e3333, 2017 (PMID 26114411) | vertebral bone marrow | abstract |
| Lehnert and others. *Magn Reson Imaging* 22:39, 2004 (PMID 14972393); Steidle and others. *Magn Reson Med* 65:1118, 2011 (PMID 21413077) | fat | abstract |
| Fernández-Seara and others. *Biophys J* 82:522, 2002 (PMID 11751339) | cortical bone | abstract |
| Roychowdhury and others. *AJNR* 21:869, 2000 (PMID 10815662) | lesions of multiple sclerosis | abstract |
| Kono and others. *AJNR* 22:1081, 2001 (PMID 11415902) | low-grade tumour; peritumoral oedema | abstract; full text |
| M. Holz, S. R. Heil, A. Sacco. *Phys Chem Chem Phys* 2(20):4740-4742, 2000. doi:10.1039/b005319h | `water_adc_um2_ms`: cerebrospinal fluid as free water at 37 °C | not opened; its constants were read in Fardis and others, *Int J Mol Sci* 23:14432, 2022 (PMC9697084, full text); the fit (tag [R]) gives 2.299 µm²/ms at 25 °C |
| R. Mills. *J Phys Chem* 77(5):685-688, 1973. doi:10.1021/j100624a025 | the value at 25 °C that the fit is checked against | not opened |

**Two pools** (`mt_table`, `core/operators.py`).

| Reference | Used for | Checked |
|---|---|---|
| Sled & Pike. *Magn Reson Med* 46:923-931, 2001 (PMID 11675644) | the definitions F = M0,r / M0,f and kr = kf / F that Table 2 of Stanisz 2005 is read with; T1 of the bound pool "set ... arbitrarily to 1 s-1" | full text (archived copy) |
| Morrison & Henkelman. *Magn Reson Med* 33:475-482, 1995 | "In CSF, as expected, there is no measurable exchange of magnetization"; the absorption lines of `operators.lineshape` are attributed to it | abstract; the line shapes were not read there |
| Weigel and others, 2010 (magnetisation transfer in turbo spin echo, 3 T) | "the MT effect in CSF and fat is negligible (<3.5%)"; up to 18.7 % signal loss of white matter with five slices | full text (archived copy) |
| Henkelman and others. *Magn Reson Med* 29:759-766, 1993 | the two-pool model and its closed form for continuous irradiation (row M2 of the core) | abstract; the row checks the formula against the linear solve of the two rate equations |
| McConnell. *J Chem Phys* 28:430, 1958 | the exchange equations of rows X6c and X6d of the core | not opened; the closed form is derived in the row |

**The ratio of the refocusing slice to the excited slice** (`console.REFOCUS_SLICE_RATIO`, parameter
`refocus_slice_ratio`; [measured.md](measured.md), rung M3b). Product sequences differ; the console keeps 1.5 and takes
1.0 to 3.0.

| Reference | What it states | Checked |
|---|---|---|
| N. Ben-Eliezer, D. K. Sodickson, K. T. Block. *Magn Reson Med* 73:809-817, 2015. doi:10.1002/mrm.25156 (PMC4169365) | a product multi-echo spin echo at 3 T: "refocusing / excitation slice-thickness factor = 1.2". Rung M3b keeps T1 and single-echo T2 of the nine tubes and the mean error per refocusing angle | Table 1 and the protocol line, full text |
| Ben-Eliezer 2016 (PMC4609223); Akhondi-Asl 2016 (PMC4854813); Santini 2021 (PMC7952742); Mehdizadeh & Wilman 2022 (PMC9321077) | the same factor, 1.2, on scanners of the same manufacturer | full text |
| Sarlls & Pierpaoli 2008 (PMC2597557); Huang 2013 (PMC3593752) | "the default refocusing slice width set by the manufacturer for FSE acquisition (150%)"; "about 1.6 times as thick" at half maximum | full text |
| Sammet 2013 (PMC3640690); Pell and others. *J Magn Reson Imaging* 23:248-252, 2006 | a preset turbo spin echo: "the refocusing and excitation slice thickness are the same"; a ratio of 3 : 1 for relaxometry with a CPMG sequence | full text; abstract |

## Reference objects and the examined outline

Documents read in the body for the phantom worlds (`anatomy.acr`, `anatomy.nist_t1`), the QA command (`qa.py`) and
the map (`physics_map.py`). Each number taken from them carries a tag in the source file; what they do not give is
tagged as declared.

| Reference | Used in | Checked |
|---|---|---|
| American College of Radiology. *Large and Medium Phantom Test Guidance for the ACR MRI Accreditation Program*, version dated 10.19.2022 | `scanner/anatomy.py` (`ACR`: dimensions, hole sizes, contrasts), `qa.py` (series, limits, definitions of the measurements, causes of failure) | the document, read in full (tag [G]); the relaxation times of the solution, the layout inside a section and the bandwidth are not in it (tag [D]) |
| K. F. Stupic and others. *Magn Reson Med* 86(3):1194-1211, 2021. doi:10.1002/mrm.28779 (PMC8252537; CC BY) | `scanner/anatomy.py` (`NIST_T1`: diameters, arrangement and T1 of the 14 spheres at 3 T, T1 and T2 of the Ni-12 solution; `NIST_S1`, `NIST_S2`, `nist_t2`); rungs M0, M2, M9 | the article body; Tables S1, S2, S4, S10 of the supporting information, compared digit by digit with the typed values |
| `rrsg2020/analysis` on GitHub, `src/nist.py` (no licence) | reference T1 of the NiCl2 array at 20 °C; rung M1 | the file: agrees with Table S1 in thirteen values and writes the fifth as 496 where the table has 496.7 |
| American Registry of Radiologic Technologists. *Examination Content Specifications: Magnetic Resonance Imaging*, implementation date February 1, 2025 | `physics_map.py` (a map of topics; no examination item is reproduced) | the document: names and numbering of the items |

## Measured data

Used by `tools/measured/` ([measured.md](measured.md)). The licence of each data set was read at its source; full
citations and checksums are in `tools/measured/sources.py` and under `docs/physics/measured/`. Chen 2025: the
record is that of the publisher's page.

| Reference | Used in | Read |
|---|---|---|
| M. Boudreau and others. *Magn Reson Med* 92:1115, 2024. doi:10.1002/mrm.30111 (CC BY); data: `rrsg2020/analysis`, `databases/3T_NIST_T1maps_database.csv` (no licence) | rung M1 | the data files; the article was not read in the body |
| K. E. Keenan and others. *PLOS ONE* 16:e0252966, 2021. doi:10.1371/journal.pone.0252966 (CC0) | rung M2 | the two sentences quoted in rows M2.1 and M2.2 |
| D. Hernando and others. *Magn Reson Med* 72:464, 2014. doi:10.1002/mrm.24951 | note of row M8.3 | one number: the slope of the fat-water shift against temperature |
| H. Lu and others. *Magn Reson Med* 52:679, 2004. doi:10.1002/mrm.20178 | row M5.2 | abstract |
| C. Baumgartner and others. *IT'IS Database for thermal and electromagnetic parameters of biological tissues*, Version 5.0, 2025 (IT'IS Foundation; relaxation times). doi:10.13099/VIP21000-05-0 (licence unclear) | rung M5, with `--fetch` only; nothing is stored | the two spreadsheets; which study gives which value is not in them |
| A. Drysdale and others. *hazen*, version 2.0.0, 2026 (Guy's and St Thomas' NHS Foundation Trust): `GSTT-CSC/hazen` on GitHub, `tests/data/acr` (Apache-2.0) | rung M6 | the 154 DICOM files (pixels and the header fields a protocol needs) |
| Q. Chen and others. *Magn Reson Mater Phys* 38(3):533-546, 2025. doi:10.1007/s10334-025-01247-1; data doi:10.5281/zenodo.14778552 (CC BY) | rung M7 | the data (23 DICOM images) and the sentence that gives T1 and T2 of the gel |
| N. Scholand and others. *Magn Reson Med* 90:520, 2023. doi:10.1002/mrm.29664; data doi:10.5281/zenodo.7654462 (CC BY) | rung M9 | the raw data (three files); Table 1 and the phantom paragraph of arXiv:2209.08027; the authors' scripts and reference values (`mrirecon/bloch-moba`) |

## Not cited in the source

Stated without a reference, so that a reader does not look for one:

- the Gibbs overshoot of 8.95 % (row K8), the Rayleigh moments 1.2533 and 0.6551 (row K16) and the null point
  T1 ln 2 (row S13) are standard results quoted as numbers;
- the proton gyromagnetic ratio 42.577478518 MHz/T carries no citation in the code;
- the sizes of the system errors and of the noise are choices of the package ([limits.md](limits.md), block 15).
