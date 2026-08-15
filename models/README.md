# Model artifacts

This folder is intentionally shipped empty apart from this note.

`house_price_pipeline.pkl` (~97 MB) and `candidate_pipeline.pkl` (~19 MB) are
build outputs, not source. They are regenerated on demand:

* Section 3 of `notebooks/Group103_Assignment2_Points4to9.ipynb` trains and
  saves the production pipeline if the file is absent.
* Section 7 trains the candidate used for the shadow-deployment demo.
* `python -m house_price_ml.modeling` does the same from the command line.

Keeping ~130 MB of binaries out of the submission keeps the archive small and
avoids shipping an artifact that may not match the code beside it.
