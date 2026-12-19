"""Train, resume or export the P4-conditioned CWGAN-GP model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from noisenet_revision.cwgan_lpd_training import CWGANTrainConfig, export_checkpoint, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("train")
    start.add_argument("--config", required=True)
    for command in (start, commands.add_parser("resume")):
        command.add_argument("--output", required=True)
        command.add_argument("--stop-after", type=int)

    export = commands.add_parser("export")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--count", type=int, default=1000)
    export.add_argument("--seed", type=int, default=370041)
    export.add_argument("--batch-size", type=int, default=8)
    export.add_argument("--device", default="cpu")

    args = parser.parse_args()
    if args.action == "export":
        result = export_checkpoint(
            args.checkpoint, args.output, count=args.count, seed=args.seed,
            batch_size=args.batch_size, device=args.device,
        )
    else:
        resume = args.action == "resume"
        path = Path(args.output) / "config.json" if resume else args.config
        result = train(
            CWGANTrainConfig.load(path), args.output, resume=resume, stop_after=args.stop_after,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
