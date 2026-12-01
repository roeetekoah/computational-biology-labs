# Computational Biology Labs

Three ways to infer structure from observations: locating changes in a signal, decoding hidden states along a sequence, and reconstructing ancestral states on a tree.

### [Change-point segmentation](change-point-segmentation/)

Where should a noisy signal be split into stretches with different means? This dynamic program balances the error within each stretch against the cost of adding a cut. For several channels it finds one set of boundaries and estimates a different mean for each channel. The lab includes a runnable two-channel example, an exhaustive check on small inputs, and the original runtime and memory measurements.

![Measured runtime of the one-channel dynamic program across sequence lengths and maximum segment lengths](change-point-segmentation/results/time_vs_n_by_q.png)

### Related course projects

| Project | Inference problem |
| --- | --- |
| [CpG Island Prediction with HMMs](https://github.com/roeetekoah/cpg-island-prediction) | Predict hidden island states along a sequence and compare two decoders. |
| [Phylogenetic Inference & Ancestral Reconstruction](https://github.com/roeetekoah/phylogenetic-inference) | Compare inferred trees and estimate ancestral states with sitewise uncertainty. |

Roee Tekoah · Computational biology coursework, Hebrew University of Jerusalem.
