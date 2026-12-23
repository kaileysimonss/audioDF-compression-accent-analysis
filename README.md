# audioDF-compression-accent-analysis

# When Real Speech Is Flagged as Fake: Evaluating Accent Bias in Audio Deepfake Detectors Under Compression

**Harvard NCRC 2027**

Does compressing audio make deepfake detectors more likely to mistake real voices for AI-generated ones? For example, if someone sends a voice note over WhatsApp, is their voice more likely to be flagged as fake than in the original recording? Does this vary across English accents?

## Study design

| Stage | Plan |
| --- | --- |
| **Inputs** | Use genuine English speech from the GLOBE and [OpenSLR 83](https://www.openslr.org/83/) datasets. Sample up to five clips per speaker and report speaker counts by accent. |
| **Training** | Use two pretrained detectors, AASIST and an SSL-based detector. Freeze both models. No training is needed. |
| **Validation** | Reserve 20% of GLOBE's US English speakers to set one threshold per model, targeting a 5% false positive rate on original audio. |
| **Testing** | Use the remaining GLOBE speakers and OpenSLR 83 speakers. Score each clip in three versions: original, Opus at 12 kbps, and G.711 (codec compression). |

## Research questions and metrics

| Research question | Measure |
| --- | --- |
| Which accents see more false flags? | False positive rate (FPR) by accent and model. |
| Does compression widen accent gaps? | Change in FPR in percentage points by accent, relative to the change for US English. |
| How often does the same clip flip? | Share of originally accepted clips flagged as fake after compression, by codec. |
| Do the patterns hold across datasets? | Compare FPR changes for shared accent groups across both datasets and detectors. |

Weight speakers equally and bootstrap speakers for 95% confidence intervals.

## Team and deadlines

**Dec 23–28:** Kyra and Claire take the lead on implementation, including data preparation, model inference, and evaluation, with Kailey assisting (~10 hours of work needed). Kailey and Rashmi will review progress.

**Dec 28:** Target for preliminary results. If needed, Kailey and Rashmi will step in to complete the implementation given the tight timeline.

**Dec 29:** Submit the 250-word abstract.
