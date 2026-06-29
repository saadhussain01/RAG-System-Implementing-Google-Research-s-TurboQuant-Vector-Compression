# TurboQuant: How It Works

TurboQuant is a data-oblivious vector quantization algorithm developed by
researchers at Google Research and New York University, published at
ICLR 2026 (arXiv:2504.19874, authors Amir Zandieh, Majid Daliri, Majid
Hadian, and Vahab Mirrokni). Data-oblivious means the quantizer never looks
at the data distribution to build its codebook -- the codebook is derived
purely from the mathematics of high-dimensional rotations, so there is no
training pass and no rebuild required as a corpus grows.

The algorithm proceeds in stages. First, every input vector is normalized:
its length is stripped out and stored as a single scalar, leaving a unit
direction on the hypersphere. Second, all vectors are multiplied by the
same randomly generated orthogonal rotation matrix. This rotation is the
central trick of the paper -- after rotation, each coordinate of the vector
independently follows a Beta distribution that converges to a Gaussian
N(0, 1/d) as dimensionality d grows, and this holds true regardless of what
the original input data looked like.

Because the post-rotation distribution is known in advance, the algorithm
can apply Lloyd-Max scalar quantization, which computes optimal bucket
boundaries and centroids to minimize mean squared error, without ever
training on the actual dataset. At 2-bit width, each coordinate is reduced
to one of 4 buckets; at 4-bit width, one of 16 buckets. These quantized
values are then packed tightly into bytes.

A known issue with scalar quantization is that it introduces bias into
inner product estimation -- the reconstructed vector tends to be slightly
shorter than the original, systematically underestimating similarity
scores. The original paper addresses this with a 1-bit Quantized
Johnson-Lindenstrauss (QJL) sketch applied to the residual. Some
open-source implementations instead adapt a length-renormalization
correction from the RaBitQ paper to achieve the same unbiased-estimation
property at effectively zero additional search-time cost.

In nearest-neighbor search benchmarks, TurboQuant has been shown to
outperform existing product quantization techniques in recall while
reducing indexing time to near zero, since there is no codebook training
phase to run. For memory-bound systems such as large language model KV
caches and large-scale vector databases for retrieval-augmented
generation, this combination of strong compression, fast indexing, and
competitive recall is the central practical contribution of the paper.
