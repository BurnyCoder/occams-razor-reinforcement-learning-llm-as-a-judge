"""Published, one-phase-at-a-time runner. Run with python -m occam_rl.chain."""

import argparse
import resource
import time
import traceback

from ..io import EventLog, now, read_json, runs_dir
from ..publication import assert_published, require_hf_publication
from ..schema import PROMPT_ARMS, TRAINED_ARMS
from .data import settings, prepare
from .design import EXTRA
from .longer import LONG, ORDER
from .sampling import ARMS
from .study import directory, train, evaluate, freeze_budget


def main():
    """Keep live logs out of the committed tree until the corresponding phase closes."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for action in ("prepare", "prepare-sampling", "prepare-long", "profile", "budget", "report"):
        commands.add_parser(action)
    commands.add_parser("sample").add_argument("arm", choices=ARMS)
    commands.add_parser("long").add_argument("arm", choices=ORDER)
    progress = commands.add_parser("progress")
    progress.add_argument("stage", choices=("train", "sample", "long"))
    progress.add_argument("arm", choices=ORDER)
    progress.add_argument("--paused", action="store_true", help="Record a verified checkpoint after training stops")
    for action in ("train", "evaluate", "collect", "verify", "publish"):
        command = commands.add_parser(action)
        choices = [*TRAINED_ARMS, *EXTRA]
        if action != "train":
            choices.extend(PROMPT_ARMS)
        if action != "evaluate":
            choices.extend(["pilot", *LONG])
        command.add_argument("arm", choices=choices)
        if action == "train":
            command.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg, commit = settings(), assert_published()
    stamp = now().replace(":", "-")
    path = runs_dir() / "operations" / f"{stamp}-chain-{args.phase}.jsonl"
    if args.phase == "train":
        path = directory(args.arm) / "events.jsonl"
    elif args.phase == "evaluate":
        path = directory(args.arm) / "evaluation.jsonl"
    elif args.phase == "sample":
        path = directory(args.arm) / "sampling.jsonl"
    elif args.phase == "long":
        path = directory(args.arm) / "long.jsonl"
    log = EventLog(path)
    start = time.monotonic()
    log.emit("phase_start", arguments=vars(args), git_commit=commit, study="chain")
    try:
        if args.phase in ("prepare", "prepare-sampling", "prepare-long"):
            prepare(cfg, log, sampled=args.phase == "prepare-sampling", longer=args.phase == "prepare-long")
        elif args.phase == "profile":
            from ..preflight import profile
            from ..gpu import MemoryMonitor
            require_hf_publication(commit)
            with MemoryMonitor(cfg["headroom_mib"], log, "full_profile"):
                profile(cfg, log)
        elif args.phase == "budget":
            freeze_budget(cfg, log)
        elif args.phase == "train":
            train(cfg, log, commit, args.arm, args.resume)
        elif args.phase in ("evaluate", "sample", "long"):
            evaluate(cfg, log, commit, args.arm, sampled=args.phase == "sample", longer=args.phase == "long")
        elif args.phase == "collect":
            from .report import collect, report
            collect(cfg, args.arm)
            report(cfg)
        elif args.phase in ("progress", "report"):
            from .report import report
            if args.phase == "progress":
                from .progress import record
                record(args.stage, args.arm, paused=args.paused)
            report(cfg)
        elif args.phase == "verify":
            from .evidence import replay
            from .report import RESULTS
            checked = replay(cfg, args.arm)
            if checked != read_json(RESULTS / args.arm / "replay.json"):
                raise ValueError("Full replay differs from the collected evidence")
            log.emit("replay_verified", arm=args.arm, **checked)
        else:
            from .publish import publish
            publish(cfg, log, commit, args.arm)
    except BaseException as exc:
        log.emit("phase_failed", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        raise
    usage = resource.getrusage(resource.RUSAGE_SELF)
    log.emit("phase_complete", phase=args.phase, seconds=time.monotonic()-start,
             peak_process_mib=usage.ru_maxrss/1024, cpu_seconds=usage.ru_utime+usage.ru_stime)


if __name__ == "__main__":
    main()
