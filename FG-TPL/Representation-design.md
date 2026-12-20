# E2: Representation and observed prototypes

Authority: the registered FG-TPL proposal and v02 protocol. This file describes
local implementation interfaces. See [synthetic timing](Synthetic-timing.md)
for the separate one-epoch engineering check.

## Encoders

`FG_TPL.encoders.build_encoder(kind, window, seed=1701)` constructs a CPU encoder
for a four- or eight-quarter corrected history. The identity, echo-state
reservoir, masked convolutional autoencoder, and small positional Transformer
produce W, 32, 4, and 4 coordinates, respectively. Use
`model.eval().encode(x, visible=None)` for a fully observed batch. The last-state
reservoir uses a fixed seed and a recurrent spectral radius of 0.8. There is no
fitting or calibration in the factory or a forward pass.

For both learned architectures `forward(x, visible)` returns normalized
reconstruction values with shape `[N, W]`. `visible` is Boolean, with true for
observed positions. Only visible values determine centering and the L2 scale.
The input model receives a zero at hidden positions and a separate visibility
channel. A visible scale below the numerical floor does not mean that the
underlying full episode is flat. Historical seasonal correction and the
training-derived full-window near-flat screen belong to the input pipeline.

`hidden_reconstruction_loss(prediction, x, visible)` evaluates squared error
only at hidden positions, using the same visible coordinates. Future fitting
requires an explicitly authorized call to `fit_masked` with disjoint inner
training and validation tensors. The four-quarter task masks one position; the
eight-quarter task masks two consecutive positions. The method uses a shared
batch of validation masks across epochs, Adam with learning rate 0.001 and
batches of 32, at most 80 epochs, and restores the lowest validation-loss
checkpoint after patience eight. The Transformer is a sensitivity arm, not a
replacement for the primary convolutional architecture.

## Training medoids and validation

`FG_TPL.prototypes.assign(features, medoids)` accepts a finite feature matrix
and a matrix of observed medoids (or a `MedoidModel`). It returns nearest row
indices and relative margins in the representation's Euclidean space. The
first listed medoid wins a tie; the margin at a tie is zero. The returned margin
does not measure explanation fidelity.

`fit_observed` returns observed training indices, frozen feature vectors,
source countries, and caller-supplied episode identifiers. Pass stable keys
including economy and quarter to preserve source identities. Its deterministic
order and seeded restarts generate local minimum candidates. A partition that
omits any cluster with five distinct histories from two economies is
unsupported. The retained one-medoid reference is for distortion, not margin.
For stability, pass training resamples as row indices from the protocol's
country/calendar resampler. Refit labels are aligned on the original training
histories before applying their permutation to held-out assignments. Unsupported
refits are counted; repeated draws of one episode cannot manufacture support.

`select_k` takes `InnerRepresentationFold` inputs, each already encoded with
its own training-only transformation. It compares K from two to six by mean
refit ARI on identical inner validation histories, then lower original-shape
distortion, then smaller K. A candidate missing the stated support in any inner
fold is excluded, not rescored on fewer folds. After the choice, the caller
must fit the selected K on the outer training partition. The raw-shape
distortion, one-medoid gain, silhouette, boundary concentration, and agreement
helpers operate on common held-out rows. The one-quarter restricted DTW helper
compares only raw ordered normalized episodes, never latent features. External
k-Shape and UMAP/K-means adapters are not implemented in this unit.

Current invariant tests use fixture medoids and forward passes of unfitted
encoders. They do not call fitting, optimization, resampling refits, or any
data-preparation/inference campaign.
