# Interview preparation

**What was reconstructed?** The report preserves partial PyTorch excerpts, diagrams and historical comparisons, which guide an independently implemented local prototype. I traced the comparison and verification tables to different studies and designed the evaluation to measure the new code directly.

**Why start with pre-extracted ROIs?** A region of interest is the area of the image used for recognition. Official crops let us measure the recognition stage independently of how a new detector handles hand alignment.

**What is the difference between identification and verification?** Closed-set identification asks which trained palm class best fits the image. Verification tests a specific claim against an enrolled template. A classifier probability alone gives no calibrated accept/reject rule for a new enrollment.
