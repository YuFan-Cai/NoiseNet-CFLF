import argparse
import json
from pathlib import Path

from .config import Experiment
from .training import require_empty_output, train, write_json


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate NoiseNet waveform–receiver pairs.")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("train")
    one.add_argument("config")
    one.add_argument("output")
    one.add_argument("--stop-after", type=int)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("run")
    evaluate.add_argument("--pairs", type=int, default=None,
                          help="Explicit evaluation cap; default is all direct-bank members or 20 generator outputs")
    evaluate.add_argument("--max-diversity-pairs", type=int, default=1000)
    evaluate.add_argument("--no-robustness", action="store_true")
    evaluate.add_argument("--force", action="store_true", help="Recompute even if the evaluation cache matches")
    suite = sub.add_parser("suite")
    suite.add_argument("plan")
    suite.add_argument("output")
    suite.add_argument("--limit", type=int)
    suite.add_argument("--pairs", type=int, default=None,
                       help="Explicit evaluation cap; default is all direct-bank members or 20 generator outputs")
    suite.add_argument("--max-diversity-pairs", type=int, default=1000)
    suite.add_argument("--no-robustness", action="store_true")
    suite.add_argument("--force-evaluate", action="store_true")
    for command in (one, suite):
        command.add_argument("--resume", action="store_true",
                             help="Continue interrupted runs or reuse completed runs in a trusted local directory.")
    args = parser.parse_args()
    if args.command == "train":
        result = train(Experiment.load(args.config), args.output, resume=args.resume, stop_after=args.stop_after)
        print(json.dumps(result), flush=True)
    elif args.command == "evaluate":
        from .evaluation import evaluate_run
        result = evaluate_run(args.run, representative_pairs=args.pairs,
                              max_diversity_pairs=args.max_diversity_pairs,
                              include_robustness=not args.no_robustness, use_cache=not args.force)
        print(json.dumps({"run": Path(args.run).name, "mean_focusing_error": result["aggregate_focusing_error"]}))
    else:
        from .evaluation import evaluate_run
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8-sig"))
        output = Path(args.output).resolve()
        if not args.resume:
            require_empty_output(output)
        output.mkdir(parents=True, exist_ok=True)
        rows = []
        for number, item in enumerate(plan["runs"]):
            if args.limit is not None and number >= args.limit:
                break
            config = Experiment(**item).validate()
            run_id = f"{config.name}_seed{config.seed}"
            run_dir = output / run_id
            if run_dir.name != run_id or run_dir.resolve().parent != output:
                raise ValueError("Use a single directory name for each suite run.")
            resume_run = args.resume and run_dir.exists() and any(run_dir.iterdir())
            write_json(output / "suite_status.json", {"state": "running", "index": number,
                                                       "total_runs": len(plan["runs"]), "run": run_id})
            training = train(config, run_dir, resume=resume_run)
            evaluation = evaluate_run(run_dir, representative_pairs=args.pairs,
                                      max_diversity_pairs=args.max_diversity_pairs,
                                      include_robustness=not args.no_robustness,
                                      use_cache=not args.force_evaluate)
            rows.append({"run": config.name, "seed": config.seed,
                         "focusing_error": evaluation["aggregate_focusing_error"],
                         "training_seconds": training["elapsed_seconds"], "output": run_id})
            write_json(output / "summary.json", rows)
        write_json(output / "suite_status.json", {"state": "complete" if len(rows) == len(plan["runs"]) else "partial",
                                                   "finished_runs": len(rows), "total_runs": len(plan["runs"])})


if __name__ == "__main__":
    main()
