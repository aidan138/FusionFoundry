from argparse import _SubParsersAction, Namespace
import importlib.util
import logging
from pathlib import Path


logger = logging.getLogger(__name__)


def _load_oppp():
    """Load opportunity++.py via importlib — the filename is not a valid Python identifier."""
    module_path = Path(__file__).parent.parent / "datakit" / "opportunity++.py"
    spec   = importlib.util.spec_from_file_location("opportunity_pp", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(args: Namespace) -> None:
    oppp    = _load_oppp()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    logger.info("Preprocessing Opportunity++ data")
    logger.info("  raw-dir : %s", raw_dir)
    logger.info("  out-dir : %s", out_dir)

    out_paths = oppp.preprocess_all(raw_dir, out_dir, conf_threshold=args.conf_threshold)

    logger.info("Done — %d sessions written:", len(out_paths))
    for p in out_paths:
        logger.info("  %s", p.name)


def cmd_preprocess(subparsers: _SubParsersAction) -> None:
    """Register the ``preprocess`` subcommand."""
    parser = subparsers.add_parser(
        "preprocess",
        help="Preprocess raw Opportunity++ sensor and pose data into .npz files.",
    )
    parser.add_argument(
        "--raw-dir",
        required=True,
        metavar="DIR",
        help="Root directory containing per-session subdirectories (e.g. data/raw/data).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        metavar="DIR",
        help="Directory where processed .npz files will be written.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.2,
        metavar="FLOAT",
        help="Keypoint confidence threshold for pose visibility mask (default: 0.2).",
    )
    parser.set_defaults(func=_run)
