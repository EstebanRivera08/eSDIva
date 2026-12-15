"""
Step 3 — acquire the RF of every diverging wave, saved as it goes.

- The probes carry their `impulse_response` and the bare drive is the `excitation`,
  as in Learn 07: without the impulse responses the PSF widens by about 60 % and the
  side lobes rise.
- `Reception(method="spectral")`: with a thousand receive channels it builds every
  channel's spectrum in one call, about 3x faster per transmit than the other path.
- `sequence_rf(out_path=...)` saves every transmit to ``out/<scenario>/RF/`` as soon as
  it is done: a stopped run resumes, and a changed setup (probe, impulse responses,
  phantom, drive, sequence) is refused with the list of differences.

Run with (pick the scenario in step 1 or with the SCENARIO environment variable):
    uv run examples/advanced/02_3d_phantom_volume/step3_acquire_RF.py
"""

# %% Setup.
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from step1_define_phantom_TX_RX import (
    C,
    DOWNSAMPLING,
    FS,
    RF_DIR,
    SC,
    SCENARIO,
    build_phantom,
    dw_events,
    excitation,
)

from esdiva.reception import Reception

# %% The phantom, the probe and the simulator.
scat_pos, scat_amp = build_phantom(SC)
print(
    f"'{SCENARIO}': {scat_pos.shape[0]:,d} scatterers, "
    f"{len(SC['vs_mm'])} diverging waves"
)

# Separate TX/RX instances: reception applies RX delays per channel, so a
# shared object would leak each event's TX delays onto the receive channels.
tx, rx = SC["make_probe"](SC["fc"]), SC["make_probe"](SC["fc"])
sim = Reception(
    tx,
    rx,
    c=C,
    fs=FS,
    excitation=excitation(SC["fc"]),
    method="spectral",
    verbose=True,
)

# %% Simulate every diverging wave, saving each one as it is done (Learn 05).
# The events carry their virtual source for the beamformer (step 4); the
# simulator — and the checkpoint fingerprint — only consume delays/apodization.
events = [
    {"delays": ev["delays"], "apodization": ev["apodization"]}
    for ev in dw_events(tx, SC["vs_mm"])
]

t_start = time.perf_counter()
rf, coords = sim.sequence_rf(
    scat_pos,
    scat_amp,
    events,
    downsampling=DOWNSAMPLING,
    out_path=RF_DIR,
    checkpoint_chunks=SC["checkpoint_chunks"],
)
t_total = time.perf_counter() - t_start
print(f"RF of {len(events)} events in {RF_DIR} ({t_total / 60:.1f} min this run)")
