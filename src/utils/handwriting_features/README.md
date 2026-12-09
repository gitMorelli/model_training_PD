# handwriting_features

Per-cell handwriting features for grids of handwriting chunks. Each feature is
registered with its **group** (`generic` = the taxonomy of the thesis,
`pd` = PD-specific features from the PD literature) and its **family**
(the 8 families of `tab:taxonomy-handwriting-features`).

```
handwriting_features/
  core.py        FeatureConfig, CellContext (lazy, cached skeleton / contours /
                 components / skeleton segments), registry + decorators
  skeleton.py    skeleton segmentation and path helpers shared by both groups
  extract.py     grid loop, reductions, extract_image_properties & friends
  synthetic.py   synthetic grids with known slant / tremor / micrographia, auto grid
  generic/       layout, slant, contour, texture, gradient, region, topology, allograph
  pd/            profiles, segments (Helsper), curvature, density, tremor, trends
src/scripts/inspect_features.py      run / plot one feature at a time
src/tests/test_handwriting_features.py  ground-truth sanity tests
```

## Using it

```python
from src.utils.handwriting_features import (extract_image_properties,
    extract_generic_features, extract_pd_features, output_columns, list_features)
    

props = extract_image_properties(img, xs, ys)                 # all features (old args still work)
props = extract_image_properties(img, xs, ys, groups=("pd",)) # one group
props = extract_image_properties(img, xs, ys, families=("slant", "contour"))
props = extract_image_properties(img, xs, ys, include=["pd_pdad", "zones"])
props = extract_image_properties(img, xs, ys, tremor_sigma=3, legacy_compat=False)  # any FeatureConfig field
output_columns(groups=("pd",))   # {feature: columns} -> split a parquet table by group / family
```

Output columns: `cell_<key>_<reduction>` (per-cell scalars reduced over cells),
`hist_<feature>_<i>` (PDFs pooled over cells, sum to 1), `vec_<feature>_<i>`
(vectors averaged over cells), and plain keys for image-level features.
`n_feature_errors` counts features that raised (they return NaN instead of
killing the shard; pass `strict=True` to raise).

## Inspecting one feature

```bash
python src/scripts/inspect_features.py --list --group pd
python src/scripts/inspect_features.py --image data/X_white_bg.png --auto-grid --dark-ink --feature pd_segment_shape
python src/scripts/inspect_features.py --image img.png --x 0 64 128 --y 0 64 --family slant --cell 3
python src/scripts/inspect_features.py --synthetic tremor --feature pd_tremor_relative
```

Writes `overview.png` (grid + binarised ink, to check polarity), one figure per
feature with a panel per cell, `per_cell.csv` and `image_features.json`.

## Adding a feature

```python
@cell_feature("my_feature", group="pd", family="region", keys=("pd_my_a", "pd_my_b"), ref="bibkey")
def my_feature(ctx):          # ctx: CellContext (ctx.crop, ctx.skeleton, ctx.segments, ...)
    return {"pd_my_a": ..., "pd_my_b": ...}
```

Optionally add `@debug_view("my_feature")` with `fn(ctx, ax, values)` for the
inspection plot.

## `legacy_compat` (default True)

Reproduces two quirks of the original extractor so previously extracted
columns stay identical (verified bit-for-bit on the sample images):

* `stroke_width_*`: distance transform of the tight crop without padding, so
  strokes touching the bounding box are measured too wide (on
  `data/anteprima_dataset.png` 28/118 cells > 0.5 px off, worst 67 px);
* `slant_deg`: sign opposite to its docstring (> 0 = leaning left).

Set `legacy_compat=False` for new extractions. New features always use the
corrected distance transform and positive = leaning right.

## Not implemented (and why)

* margins, line spacing, whole-line skew: the grid is an assembly artefact,
  there is no page layout (in-chunk spacing / baseline are computed instead);
* SIFT, grapheme emission: need a codebook learnt on the training set;
* HMM texture models, curvelets, wavelet-domain LBP, LBP runs: little to add
  over LBP / wavelet energy on near-binary ~60 px cells;
* skeletal points distance (Zhi 2016): needs turning points annotated against
  a cursive template alphabet.

## Adaptations of PD features

* drawing-task tremor features (template radius) -> deviation from a
  Gaussian-smoothed copy of the trace (skeleton and contour), `tremor_sigma`;
* resized HPP/VPP area difference (longitudinal) -> every cell vs the first
  cell of the image, best on the `X` variant (same symbol in every cell);
* segmental curvature -> parametric spline curvature (paper formula fails on
  vertical strokes);
* critical points -> bends measured with `cp_arm` px arms along skeleton
  segments, forks per junction cluster (the raw 8-neighbour rule counts every
  pixel step of a diagonal as a 45 deg bump);
* Helsper segmentation -> skimage thinning instead of Safe Point Thinning;
  ruled lines = long, straight, near-horizontal segments.

## Feature list

### generic

| family | feature | kind | outputs | reference |
|---|---|---|---|---|
| layout | `word_gaps` | cell | 4 | al-qawasmehNovelFeaturesDetect2023 |
| layout | `projection_profile_stats` | cell | 4 | al-qawasmehNovelFeaturesDetect2023 |
| layout | `baseline` | cell | 2 | makenMethodAutomaticClassification2021 |
| slant | `slant_shear` | cell | 1 | legacy |
| slant | `slant_projection_entropy` | cell | 3 | basapatiHandwritingQualityAssessment2022 |
| slant | `slant_contour_direction` | cell | 2 | bulacuTextIndependentWriterIdentification2007 |
| slant | `slant_component_orientation` | cell | 2 | makenMethodAutomaticClassification2021 |
| contour | `contour_curvature` | cell | 3 | legacy |
| contour | `contour_direction_pdf` | pooled | 12 | bulacuTextIndependentWriterIdentification2007 |
| contour | `contour_hinge_pdf` | pooled | 64 | bulacuTextIndependentWriterIdentification2007, gattalHandwritingBasedGender2020, djeddiWriterRecognitionArabic2012 |
| contour | `direction_cooc_h_pdf` | pooled | 64 | bulacuTextIndependentWriterIdentification2007 |
| contour | `direction_cooc_v_pdf` | pooled | 64 | bulacuTextIndependentWriterIdentification2007 |
| contour | `edge_window_pdf` | pooled | 16 | al-maadeedAutomaticHandednessDetection2013, hassaineSetGeometricalFeatures2012 |
| contour | `chain_code_pdf` | pooled | 8 | al-maadeedAutomaticHandednessDetection2013, tanMultifeatureSelectionHandwriting2016, hassaineSetGeometricalFeatures2012 |
| contour | `chain_code_pair_pdf` | pooled | 64 | al-maadeedAutomaticHandednessDetection2013, tanMultifeatureSelectionHandwriting2016 |
| contour | `edge_curvature_pdf` | pooled | 10 | hassaineSetGeometricalFeatures2012, al-maadeedAutomaticHandednessDetection2013, al-maadeedNovelApproachHandedness2016 |
| contour | `cold_pdf` | pooled | 32 | heWriterIdentificationUsing2017, gattalHandwritingBasedGender2020 |
| contour | `polygon_stats` | cell | 4 | tanMultifeatureSelectionHandwriting2016 |
| contour | `skeleton_tangent_pdf` | pooled | 12 | hassaineSetGeometricalFeatures2012, al-maadeedAutomaticHandednessDetection2013 |
| contour | `tortuosity` | cell | 7 | hassaineSetGeometricalFeatures2012, al-maadeedAutomaticHandednessDetection2013 |
| texture | `run_length_stats` | cell | 8 | legacy |
| texture | `ink_run_h_pdf` | pooled | 15 | bulacuTextIndependentWriterIdentification2007, djeddiWriterRecognitionArabic2012 |
| texture | `ink_run_v_pdf` | pooled | 15 | bulacuTextIndependentWriterIdentification2007, djeddiWriterRecognitionArabic2012 |
| texture | `gap_run_h_pdf` | pooled | 15 | bulacuTextIndependentWriterIdentification2007, djeddiWriterRecognitionArabic2012 |
| texture | `gap_run_v_pdf` | pooled | 15 | bulacuTextIndependentWriterIdentification2007, djeddiWriterRecognitionArabic2012 |
| texture | `glcm` | cell | 10 | bouadjenekAgeGenderHandedness2015a, gornaleBehavioralBiometricData2021 |
| texture | `lbp_pdf` | pooled | 10 | bouadjenekAgeGenderHandedness2015a, gornaleBehavioralBiometricData2021 |
| texture | `glbp_pdf` | pooled | 10 | bouadjenekAgeGenderHandedness2015a, gornaleBehavioralBiometricData2021 |
| texture | `autocorr_h` | pooled | 10 | bulacuTextIndependentWriterIdentification2007 |
| texture | `local_stats` | cell | 3 | gornaleBehavioralBiometricData2021 |
| texture | `ink_intensity` | cell | 3 | gornaleBehavioralBiometricData2021 |
| texture | `gabor_energy` | cell | 8 | akbariWaveletbasedGenderDetection2017a |
| texture | `fourier_spectrum` | cell | 8 |  |
| texture | `wavelet_energy` | cell | 6 | akbariWaveletbasedGenderDetection2017a |
| texture | `fractal_dimension` | cell | 2 | rabaevAutomatedGenderClassification2023 |
| texture | `obif_pdf` | pooled | 46 |  |
| gradient | `phog` | pooled | 45 | bouadjenekAgeGenderHandedness2015a, gornaleBehavioralBiometricData2021, pradeepAutomatedDetectionParkinsons2025 |
| gradient | `grid_microstructure_pdf` | pooled | 28 | tanMultifeatureSelectionHandwriting2016 |
| region | `basic_size` | cell | 7 | legacy, gornaleBehavioralBiometricData2021, basapatiHandwritingQualityAssessment2022 |
| region | `second_moments` | cell | 5 | legacy |
| region | `stroke_width` | cell | 8 | legacy |
| region | `outline` | cell | 2 | legacy, gornaleBehavioralBiometricData2021, pradeepAutomatedDetectionParkinsons2025, makenMethodAutomaticClassification2021 |
| region | `ellipse_props` | cell | 7 | makenMethodAutomaticClassification2021, gornaleBehavioralBiometricData2021, pradeepAutomatedDetectionParkinsons2025 |
| region | `hu_moments` | cell | 7 | basavarajaAgeEstimationUsing2019 |
| region | `zernike_moments` | cell | 15 |  |
| region | `fourier_descriptors` | cell | 19 |  |
| topology | `components` | cell | 4 | legacy, basavarajaAgeEstimationUsing2019 |
| topology | `holes` | cell | 2 | legacy, basavarajaAgeEstimationUsing2019 |
| topology | `euler_disconnectedness` | cell | 2 | gornaleBehavioralBiometricData2021, ghoshGraphologyBasedHandwritten2020, basavarajaAgeEstimationUsing2019 |
| allograph | `skeleton_keypoints` | cell | 2 | legacy, ghoshGraphologyBasedHandwritten2020 |
| allograph | `junctions` | cell | 3 | ghoshGraphologyBasedHandwritten2020 |
| allograph | `zones` | cell | 4 | ghoshGraphologyBasedHandwritten2020 |
| allograph | `loops` | cell | 5 | ghoshGraphologyBasedHandwritten2020, makenMethodAutomaticClassification2021 |
| allograph | `bars` | cell | 4 | ghoshGraphologyBasedHandwritten2020 |

### pd

| family | feature | kind | outputs | reference |
|---|---|---|---|---|
| layout | `pd_pp_peaks` | cell | 3 | zhiObjectiveQuantitativeAssessment2016 |
| layout | `pd_profile_area_diff` | image | 4 | zhiMonitoringParkinsonsAnalysis2017 |
| slant | `pd_segment_slant` | cell | 2 | helsper1996preclinical |
| contour | `pd_segment_shape` | cell | 5 | helsper1996preclinical |
| contour | `pd_spline_curvature` | cell | 2 | zhiObjectiveQuantitativeAssessment2016 |
| contour | `pd_critical_points` | cell | 9 | zhiObjectiveQuantitativeAssessment2016 |
| contour | `pd_tremor_relative` | cell | 6 | aliIntegratedSystemUnbiased2022, senatoreAutomaticDiagnosisNeurodegenerative2019, pereiraNewComputerVisionbased2016 |
| contour | `pd_curvature_rms` | cell | 2 | aliIntegratedSystemUnbiased2022, senatoreAutomaticDiagnosisNeurodegenerative2019, pereiraNewComputerVisionbased2016 |
| contour | `contour_jitter` | cell | 1 | legacy |
| region | `pd_segment_size` | cell | 8 | helsper1996preclinical |
| region | `pd_ink_deposit` | image | 2 | zhiMonitoringParkinsonsAnalysis2017 |
| region | `pd_pixel_density_variation` | cell | 2 | zhiMonitoringParkinsonsAnalysis2017 |
| region | `pd_pdad` | cell | 5 | zhiObjectiveQuantitativeAssessment2016 |
| region | `pd_tremor_deviation` | cell | 8 | aliIntegratedSystemUnbiased2022, senatoreAutomaticDiagnosisNeurodegenerative2019, pereiraNewComputerVisionbased2016 |
| region | `trends` | image | 8 | legacy |
