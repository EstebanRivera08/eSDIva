"""
Step 3: fire the sequence and record every cap.

Each compound frame is `N_TRANSMITS` diverging waves; `PACKET` frames (the Doppler packet) make the slow-time
signal the Doppler estimator reads. The RF of every emission is saved as it is computed,
so an interrupted run resumes where it stopped. Sizes come from `settings.py`.

    uv run examples/advanced/vector_flow_spiral/step3_acquire_rf.py
"""

from step1_spiral_probe import diverging_transmits, make_simulator, spiral_positions
from step2_flow_phantom import N_EMISSIONS, build_phantom
from settings import PACKET, MACHINE, OUT, PHANTOM_SEEDS

from esdiva.utilities import estimate_sequence_runtime

RF_FOLDER = OUT / f"phantom_{PHANTOM_SEEDS[0]}" / "RF_4_central"

if __name__ == "__main__":
    positions = spiral_positions()
    simulator = make_simulator(positions)
    scatterers, amplitudes = build_phantom()

    print(f"Settings for the {MACHINE}")
    estimate_sequence_runtime(simulator, scatterers, N_EMISSIONS, amplitudes=amplitudes)

    RF_FOLDER.parent.mkdir(parents=True, exist_ok=True)
    rf, _ = simulator.sequence_rf(
        scatterers,
        amplitudes,
        diverging_transmits(positions) * PACKET,
        out_path=RF_FOLDER,
    )
    print(f"RF {rf.shape} (emissions, caps, samples) saved to {RF_FOLDER}")
