"""Independent TensorFlow graph evaluation for zero-padded/ambiguous LTR inputs.

Run only in the existing isolated TensorFlow environment. Numeric checkpoint
arrays are loaded through the previously audited graph reconstruction.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    path = root / "test/2026-11-13_ltr10_evolution/scripts/verify_convolution_tf.py"
    spec = importlib.util.spec_from_file_location("tf_convolution_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = module.TensorFlowConvolutionReference(Path(args.checkpoint))
    outputs = {}
    with np.load(args.inputs, allow_pickle=False) as cases:
        for case in cases.files:
            for tap, value in reference(cases[case]).items():
                outputs[case + "__" + tap] = value
    np.savez_compressed(args.output, **outputs)


if __name__ == "__main__":
    main()
