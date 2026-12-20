"""Explicit-budget independent MLSP23 GAN training, resumption, and export."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from noisenet_revision.mimo_gan2023 import MIMOGAN2023Config
from noisenet_revision.mimo_gan_training import TrainConfig, train_gan, export_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    train = sub.add_parser("train", help="Native31 by default; choose the G budget explicitly")
    train.add_argument("--output", required=True)
    train.add_argument("--config", help="Exact saved TrainConfig JSON; no overrides")
    train.add_argument("--generator-steps", type=int)
    train.add_argument("--device", default=None)
    train.add_argument("--length", type=int, default=None)
    train.add_argument("--classes", type=int, default=None)
    train.add_argument("--lambda-orth", type=float, default=None)
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--validation-every", type=int, default=None)
    train.add_argument("--validation-batches", type=int, default=None)
    train.add_argument("--export-batches", type=int, default=None)
    train.add_argument("--stop-after", type=int, help="Checkpoint early at this G update")
    train.add_argument("--allow-length-adaptation", action="store_true",
                       help="Acknowledge non-native lengths/classes as an adaptation")
    resume = sub.add_parser("resume", help="Continue a trusted local run with its saved configuration")
    resume.add_argument("--output", required=True)
    resume.add_argument("--stop-after", type=int)
    export = sub.add_parser("export", help="Export an explicitly named checkpoint without training")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--device", default="cpu")
    export.add_argument("--seed", type=int, default=370041)
    export.add_argument("--batches", type=int, default=2)
    args = parser.parse_args()
    if args.action == "export":
        result = export_checkpoint(args.checkpoint, args.output, seed=args.seed,
                                   batches=args.batches, device=args.device)
    elif args.action == "resume":
        config = TrainConfig.load(Path(args.output) / "config.json")
        result = train_gan(config, args.output, resume=True, stop_after=args.stop_after)
    else:
        overrides = ["generator_steps", "device", "length", "classes", "lambda_orth", "seed",
                     "validation_every", "validation_batches", "export_batches"]
        if args.config:
            if any(getattr(args, key) is not None for key in overrides):
                parser.error("--config cannot be combined with configuration overrides")
            config = TrainConfig.load(args.config)
        else:
            if args.generator_steps is None:
                parser.error("--generator-steps is required; the paper specifies no total budget")
            model = MIMOGAN2023Config().to_dict()
            for key, target in [("length", "length"), ("classes", "num_classes"), ("lambda_orth", "lambda_orth")]:
                if getattr(args, key) is not None:
                    model[target] = getattr(args, key)
            settings = {key: getattr(args, key) for key in ["device", "seed", "validation_every",
                        "validation_batches", "export_batches"] if getattr(args, key) is not None}
            config = TrainConfig(generator_steps=args.generator_steps, model=model, **settings)
        if (config.model.get("length", 31), config.model.get("num_classes", 31)) != (31, 31):
            if not args.allow_length_adaptation:
                parser.error("Non-native length/classes require --allow-length-adaptation")
        result = train_gan(config, args.output, stop_after=args.stop_after)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
