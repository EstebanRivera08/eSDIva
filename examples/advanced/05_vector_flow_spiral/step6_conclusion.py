"""
Step 6: why is the last design the best?

Reads the scores of step 5 (run it first) and draws the best design along and across
the vessel. What each change bought, with noise, in % of the 0.5 m/s peak:

- Coherently compounding the transmit caps before the receive petals (design 2 -> 3) is what removes
  the false arrows: the floor of a sparse aperture falls when both the transmit and
  the receive sides are spread (two-way floor). Precision jumps, but with 5
  projections instead of 40 the random error doubles.
- k-shift directions (3 -> 4) cut the systematic error: the mean path from the
  geometry overestimates the lateral part of each projection's direction.
- More caps per frame, more receive angles, then more frames (5 -> 7) bring the random
  error back down. Receive angles stop helping after about eight: every projection
  sees the same blood scatterers in the same frames, so their speckle errors are
  shared. Frames bring new looks, as the blood moves on between them.
- The longer packet also lowers the systematic error, and the control says why: two
  8-frame velocity maps averaged do not gain, Kasai on all 16 frames does. The angle
  of a short, noisy R(1) is biased, and pooling R(1) over more frames before taking
  the angle removes part of that bias.

One phantom, laptop settings: a ranking to check on more phantoms, not a final result.

    uv run examples/advanced/05_vector_flow_spiral/step6_conclusion.py
"""

# %% Setup.
import pickle

from step5_strategies import RESULTS_FILE


def print_table(scores, control):
    print(f"{'':47s}random  systematic  precision  recall")
    for name, s in scores.items():
        print(
            f"{name:47s}{s['random']:5.0f} %{s['systematic']:9.0f} %"
            f"{s['precision']:10.0f} %{s['recall']:7.0f} %"
        )
    print(f"design 7 as two 8-frame maps averaged: systematic {control:.1f} %")


# %% Run: the table and the two figures of design 7.
if __name__ == "__main__":
    from figures import render_3d, save, slices_figure, step6_figure

    results = pickle.loads(RESULTS_FILE.read_bytes())
    print_table(results["scores"], results["control"])
    image_3d = render_3d(*results["best"], results["voxels"], "")
    save(
        step6_figure(results["scores"], results["control"], image_3d),
        "step6_conclusion",
    )
    title = "Design 7: 16 caps compounded, centre + 8 overlapping petals, 16 frames"
    save(slices_figure(*results["best"], results["axes"], title), "step6_best_design")
