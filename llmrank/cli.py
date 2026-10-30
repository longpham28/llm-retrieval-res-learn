"""Command-line interface."""

import argparse
from pathlib import Path
import tomllib

from .baselines import METHODS
from .config import load_config, save_config, to_toml
from .data.download import download
from .data.prepare import prepare
from .embed import embed
from .evaluate import evaluate
from .run import run


def parser(common):
    result = argparse.ArgumentParser(prog="llmrank", parents=[common])
    commands = result.add_subparsers(dest="command", required=True)
    acquisition = commands.add_parser("download", parents=[common])
    acquisition.add_argument("--from-dir")
    acquisition.add_argument("--no-verify", action="store_true")
    for name in ("discovery_data_1", "discovery_data_2", "dev_data", "dev_qrels"):
        acquisition.add_argument("--url-" + name, "--url-" + name.replace("_", "-"), dest="url_" + name)
    commands.add_parser("prepare", parents=[common])
    vectors = commands.add_parser("embed", parents=[common])
    vectors.add_argument("--encoder", choices=("bge", "mpnet", "bge-v1.5"), required=True)
    evidence = commands.add_parser("evidence", parents=[common])
    evidence.add_argument("--k-max", type=int)
    pretrain = commands.add_parser("stage1", parents=[common])
    pretrain.add_argument("--setting", choices=("all-llm", "new-llm"), required=True)
    pretrain.add_argument("--k", type=int, choices=(0, 3, 5, 10), required=True)
    pretrain.add_argument("--llm-slot", choices=("token", "none"), default="token")
    pretrain.add_argument("--resume", action="store_true")
    prediction = commands.add_parser("run", parents=[common])
    prediction.add_argument("--setting", choices=("all-llm", "new-llm"), required=True)
    prediction.add_argument("--method", choices=(*METHODS, "evidence"), required=True)
    prediction.add_argument("--folds", type=int, nargs="+")
    prediction.add_argument("--k", type=int, choices=(0, 3, 5, 10))
    prediction.add_argument("--llm-slot", choices=("token", "none", "answer-rate"))
    prediction.add_argument("--no-stage1", action="store_true", default=None)
    prediction.add_argument("--resume", action="store_true")
    evaluation = commands.add_parser("evaluate", parents=[common])
    evaluation.add_argument("--setting", choices=("all-llm", "new-llm"), required=True)
    evaluation.add_argument("--reference")
    efficiency = commands.add_parser("efficiency", parents=[common])
    efficiency.add_argument("--pools", choices=("real", "synthetic"))
    efficiency.add_argument("--n-values", type=int, nargs="+")
    cost = commands.add_parser("cost", parents=[common])
    cost.add_argument("--llms", nargs="+")
    cost.add_argument("--checkpoint")
    cost.add_argument("--tokens-only", action="store_true", default=None)
    commands.add_parser("show-config", parents=[common])
    return result


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    common.add_argument("--config")
    common.add_argument("--set", action="append", default=[], dest="overrides")
    common.add_argument("--seed", type=int)
    common.add_argument("--work-dir")
    common.add_argument("--device")
    common.add_argument("--smoke", action="store_true", default=None)
    common_args, rest = common.parse_known_args(argv)
    cli = parser(common)
    args = cli.parse_args(rest)
    try:
        cfg = load_config(common_args.config, common_args.overrides, seed=common_args.seed,
                          work_dir=common_args.work_dir, device=common_args.device, smoke=common_args.smoke)
        if args.command == "show-config":
            save_config(cfg, Path(cfg["runtime"]["work_dir"]))
            print(to_toml(cfg), end="")
        elif args.command == "download":
            if args.from_dir:
                cfg["download"]["from_dir"] = args.from_dir
            if args.no_verify:
                cfg["download"]["verify"] = False
            for name in cfg["data"]["sources"]:
                url = getattr(args, "url_" + name)
                if url:
                    cfg["data"]["sources"][name]["url"] = url
            download(cfg)
        elif args.command == "prepare":
            prepare(cfg)
        elif args.command == "embed":
            embed(cfg, args.encoder)
        elif args.command == "evidence":
            from .evidence import build_dev_cache
            if args.k_max is not None:
                cfg["evidence"]["k_max"] = args.k_max
            build_dev_cache(cfg)
        elif args.command == "stage1":
            from .stage1 import stage1
            stage1(cfg, args.setting, args.k, args.llm_slot, resume=args.resume)
        elif args.command == "run":
            run(cfg, args.setting, args.method, args.folds, k=args.k, llm_slot=args.llm_slot,
                no_stage1=args.no_stage1, resume=args.resume)
        elif args.command == "evaluate":
            evaluate(cfg, args.setting, args.reference)
        elif args.command == "efficiency":
            from .efficiency import efficiency
            if args.pools is not None:
                cfg["efficiency"]["pools"] = args.pools
            if args.n_values is not None:
                cfg["efficiency"]["n_values"] = args.n_values
            efficiency(cfg)
        elif args.command == "cost":
            from .cost import cost
            for key in ("llms", "checkpoint", "tokens_only"):
                value = getattr(args, key)
                if value is not None:
                    cfg["cost"][key] = value
            cost(cfg, explicit_llms=args.llms is not None)
    except (ValueError, OSError, KeyError, tomllib.TOMLDecodeError) as error:
        cli.exit(2, f"llmrank: {error}\n")
    return 0
