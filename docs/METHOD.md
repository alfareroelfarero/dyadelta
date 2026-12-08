# Method and serialized format

## Domain

The normalized benchmark input is a finite unit vector x in R^d with d >= 8 divisible by 8. The implementation accepts b in {2,4}, sweeps in {0,1,2}. Unit mode checks each input norm within 1e-4 of one and normalizes internally. Non-unit mode records the input norm as FP32; it was evaluated on Llama in the candidate-only experiment; the historical three-dataset experiment used unit mode exclusively. The exact source is the normative implementation.

## Learned model

Four initial anchors are selected from distinct fit rows using SplitMix64 (seed + 222). Apply 24 spherical k-means iterations: assign by maximal dot product and normalize the sum of each nonempty group. Empty groups retain their anchor. Anchors are serialized as FP32 and renormalized when used.

For an anchor c, choose H = I - 2vv^T/(v^Tv) with v = c - e_1 (identity when v^Tv <= 1e-28). In exact arithmetic H is symmetric orthogonal and Hc=e_1 when the non-identity branch is used (or c=e_1 exactly); the near-pole identity fallback is an implementation approximation. Let a = <x,c>, y = tail(Hx), r = ||y||, and u = y/r for r > 0 (zero otherwise). Quantize sqrt(d-1) u coordinatewise to the nearest fixed symmetric level in the source arrays L2/L4; the resulting vector of levels is w. These levels are fixed constants, not learned per dataset. Write z = w/||w||. All levels are nonzero.

Optional coordinate sweeps greedily improve <u,w>/||w|| by trying all levels at each coordinate, accepting only improvements greater than 1e-13 in the computed objective. This establishes local monotonicity of that objective in the implemented arithmetic, not global optimality or monotonic Recall.

Let beta = r <u,z>. For each group fit a grid of 256 angles: 16 evenly spaced over [0,pi], plus 240 evenly spaced over the clipped interval between the 0.5th and 99.5th percentiles of the target angle, padded by 0.025 radians; use [0,pi] for groups with at most five observations. The target maximizes a cos(t)+beta sin(t) on [0,pi]: atan2(beta,a) for beta >= 0; otherwise select the appropriate endpoint. Choose the better of the two neighboring grid entries around the target (ties choose lower index). Bounds are serialized as FP32; grid points are recomputed from persisted bounds.

## Reconstruction and score

Reconstruction is x_hat = n [cos(t)c + sin(t) H(0,z)], where n=1 in unit mode and the stored norm otherwise. In exact arithmetic the two terms are orthogonal unit directions before scaling, so ||x_hat||=n for the exact reflector construction; floating-point roundoff and the near-pole fallback can perturb this identity. For unit x, minimizing squared reconstruction distance is equivalent to maximizing <x,x_hat>, since ||x-x_hat||² = 2-2<x,x_hat>. The angle and refinement steps optimize their respective conditional objectives; they do not prove global rate-distortion optimality.

For a query q, prepare <q,c> and tail(Hq) per anchor. By orthogonality and symmetry of H,

    score(q,code) = n [cos(t)<q,c> + sin(t) <tail(Hq),w>/||w||].

Next evaluates the numerator and squared denominator directly over packed indices, without allocating a reconstructed vector. It caches only a deterministic decoding of model bytes, including trigonometric tables. It does not cache queries, original vectors or per-vector data. With debias=false, this is algebraically the same dot product as the scalar reference (subject to floating-point rounding). The experimental debias=true multiplies the tangent term by a fit-derived per-group gain in [1,2]; this is NOT a proven unbiased estimator and is not the primary configuration.

## Byte layout

Little-endian packing, least significant bits first, no record header:

| Field | Size |
|---|---:|
| d-1 level indices | b(d-1) bits |
| Anchor ID | 2 bits |
| Unused padding | b-2 bits |
| Angle index | 8 bits |
| Optional non-unit norm | 32 bits |

Record size = bd/8 + 1 bytes in unit mode, +4 bytes for non-unit mode. Model size = 4(4d+2^b+8) bytes, plus 16 bytes only with debias. Effective serialized rate = 8(code_bytes + model_bytes/N)/d. At 384D unit mode, records occupy 97 or 193 bytes (b=2 or 4). This counts the shared model but excludes transient runtime allocations, index structures and container metadata.

## Complexity

For N vectors, dimensionality d, fixed four anchors and b bits: fit performs 24 assignment/update passes O(Nd) plus quantization and angle calibration; sorting angle samples costs O(N log N). The reference uses O(Nd) fit workspace. Encode per row O(d*2^b*(1+sweeps)) (fixed b), with O(d) temporary workspace. Query preparation O(d) for four anchors, packed scoring O(d) per candidate. Output arrays and transient decoded model have separate memory costs. This is a lossy codec, not a proof of a universal information quantum or a new physical memory.
