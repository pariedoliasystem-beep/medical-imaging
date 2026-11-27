# medical-imaging
Segmentation metrics beyond Dice for medical imaging: HD95, ASSD, surface Dice. NumPy/SciPy.
Beyond Dice: Segmentation Metrics for Medical Imaging

Dice is the default metric for medical image segmentation, and it is a good one. But a high Dice score does not always mean a clinically useful mask. This repo explains where Dice misleads and shows how to compute the metrics that fill the gaps: IoU, Hausdorff distance (HD), HD95, average surface distance (ASSD) and surface Dice.

Everything here uses only numpy and scipy, so you can drop it into any pipeline.

Why Dice alone is not enough

Dice measures volume overlap. That makes it blind to some failure modes:

Situation	What Dice shows	What is actually wrong
Large organ (liver, lung) with a small boundary error	Very high, e.g. 0.97	A few mm of error may matter for surgical planning
Tiny lesion off by a few voxels	Drops sharply	The lesion may be clinically fine, and the score is unstable
One stray fragment far from the target	Barely changes (HD95 may miss it too)	A distant false positive can be clinically serious
Under- vs over-segmentation	Same score possible	The direction of the error is hidden

No single number captures all of this, so report an overlap metric and a boundary metric.

The metrics
Dice (DSC): 2|A ∩ B| / (|A| + |B|). Overlap, sensitive to size.
IoU (Jaccard): |A ∩ B| / |A ∪ B|. Overlap, always lower than or equal to Dice.
Hausdorff distance (HD): the largest distance from any boundary point in one mask to the nearest boundary point in the other. Catches stray fragments but is very sensitive to a single outlier.
HD95: the 95th percentile of those distances. A more stable version of HD, widely used in challenges.
ASSD: the mean boundary distance in both directions. Describes typical boundary error.
Surface Dice at tolerance τ: the fraction of boundary points lying within τ mm of the other boundary. Lets you say "the boundary is acceptable within 2 mm", which maps better to clinical tolerance.
Code
python
import numpy as np
from scipy import ndimage as ndi


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    denom = a.sum() + b.sum()
    if denom == 0:
        return 1.0  # both empty: treat as perfect agreement
    return 2.0 * np.logical_and(a, b).sum() / denom


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return np.logical_and(a, b).sum() / union


def _boundary(mask):
    """Boundary voxels = mask minus its erosion."""
    return mask & ~ndi.binary_erosion(mask)


def surface_distances(a, b, spacing=(1.0, 1.0, 1.0)):
    """
    Distances (in mm) from each boundary voxel of `a` to the nearest
    boundary voxel of `b`, and vice versa.
    Returns (d_a_to_b, d_b_to_a), or None if either mask is empty.
    """
    a, b = a.astype(bool), b.astype(bool)
    if not a.any() or not b.any():
        return None

    a_surf, b_surf = _boundary(a), _boundary(b)

    # Distance map to the *other* mask's surface, in physical units
    dist_to_b = ndi.distance_transform_edt(~b_surf, sampling=spacing)
    dist_to_a = ndi.distance_transform_edt(~a_surf, sampling=spacing)

    return dist_to_b[a_surf], dist_to_a[b_surf]


def hausdorff(a, b, spacing=(1.0, 1.0, 1.0), percentile=100):
    d = surface_distances(a, b, spacing)
    if d is None:
        return np.inf
    all_d = np.concatenate(d)
    return float(np.percentile(all_d, percentile))


def hd95(a, b, spacing=(1.0, 1.0, 1.0)):
    return hausdorff(a, b, spacing, percentile=95)


def assd(a, b, spacing=(1.0, 1.0, 1.0)):
    d = surface_distances(a, b, spacing)
    if d is None:
        return np.inf
    return float(np.concatenate(d).mean())


def surface_dice(a, b, tolerance_mm, spacing=(1.0, 1.0, 1.0)):
    """
    Fraction of boundary voxels (both masks) within `tolerance_mm` of the
    other mask's boundary. Voxel-count approximation of surface Dice.
    """
    d = surface_distances(a, b, spacing)
    if d is None:
        return 0.0
    d_ab, d_ba = d
    within = (d_ab <= tolerance_mm).sum() + (d_ba <= tolerance_mm).sum()
    return float(within / (len(d_ab) + len(d_ba)))
Example: same Dice, different story
python
import numpy as np

spacing = (1.0, 1.0, 1.0)  # mm per voxel (z, y, x)

def sphere(shape, center, radius):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return ((z - center[0])**2 + (y - center[1])**2 + (x - center[2])**2) <= radius**2

shape = (64, 64, 64)
reference = sphere(shape, (32, 32, 32), 16)

# Prediction A: slightly shifted organ (clean boundary)
pred_a = sphere(shape, (32, 32, 34), 16)

# Prediction B: good organ + a distant false-positive blob
pred_b = reference | sphere(shape, (8, 8, 8), 4)

for name, pred in [("A: shifted", pred_a), ("B: stray blob", pred_b)]:
    print(name)
    print(f"  Dice         : {dice(reference, pred):.3f}")
    print(f"  IoU          : {iou(reference, pred):.3f}")
    print(f"  HD95 (mm)    : {hd95(reference, pred, spacing):.2f}")
    print(f"  HD (mm)      : {hausdorff(reference, pred, spacing):.2f}")
    print(f"  ASSD (mm)    : {assd(reference, pred, spacing):.2f}")
    print(f"  Surface Dice @2mm : {surface_dice(reference, pred, 2.0, spacing):.3f}")

Output from running the code above:

Prediction	Dice	IoU	HD95 (mm)	HD (mm)	ASSD (mm)	Surface Dice @2mm
A: shifted organ	0.907	0.830	2.00	2.00	1.01	1.000
B: stray blob	0.993	0.985	0.00	29.44	0.67	0.974

Two things stand out:

Prediction B looks nearly perfect on Dice (0.993), yet it contains a false-positive blob almost 30 mm from the target. Only the full Hausdorff distance exposes it.
HD95 misses the blob too (0.00 mm). The blob's boundary is a small share of all boundary points, so it falls inside the 5% that HD95 discards. HD95 is more stable than HD, but that stability is exactly why it can hide isolated false positives. If stray fragments matter for your task, also report HD or count connected components.
Prediction A scores lower on Dice (0.907) but passes surface Dice at 2 mm (1.000), because the whole boundary is off by a consistent, small amount. Whether that is acceptable depends on the clinical task, which is the point of choosing a tolerance.
Practical notes
Always pass real voxel spacing. Boundary metrics in voxels are not comparable across scans. Read spacing from the DICOM or NIfTI header, in the same axis order as your array.
Empty masks need a policy. Decide what to report when the reference or prediction is empty (many challenges score these separately). The functions above return inf for distance metrics, and you should handle that case explicitly.
Masks touching the image edge: binary_erosion treats voxels outside the volume as background, so edge voxels count as boundary. This is usually fine, but be aware of it for cropped volumes.
Surface Dice here is a voxel-count approximation. Reference implementations weight boundary points by surface area element. For anisotropic spacing or formal benchmarking, use an established library.
Choose the tolerance clinically. Ask the clinician what error is acceptable for the task, then use that as τ. Do not pick a number just because it gives a good score.
Report several metrics together (for example Dice + HD95 + surface Dice) rather than choosing the most flattering one.
Measure human disagreement first. If two experts only reach Dice 0.85 on a structure, expecting a model to reach 0.95 is unrealistic. Inter-annotator agreement sets the realistic ceiling.
When to use which
Goal	Suggested metrics
Quick overall comparison	Dice, IoU
Surgical or radiotherapy planning	HD95, ASSD, surface Dice at a clinical τ
Detecting stray false positives	Hausdorff distance, connected-component count
Small lesion detection	Lesion-wise detection rate plus Dice on detected lesions
Dataset quality audit	Inter-annotator Dice and surface Dice between annotators
About

Maintained by Pareidolia Systems LLP, a medical image annotation, segmentation, 3D model creation and quality control company based in Kolkata, India. Questions or suggestions are welcome through Issues.

License

MIT
