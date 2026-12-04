"""Print the train.py arguments that repeat a finished run with another seed.

Usage, from src/: python reseed.py <run> <seed>
The arguments are read from the ARGS line of runs/<run>/log.txt. The output folder is runs/<run> with the
suffix _seed0 replaced by _seed<seed> (or _seed<seed> appended). The ViT-Ti start checkpoint
init/vit_tiny_r224_seed0_vit.pt becomes init/vit_tiny_r224_seed<seed>_vit.pt. Every other option is unchanged.
"""
import argparse, json, os, shlex, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
run, seed = sys.argv[1], int(sys.argv[2])
args = next(json.loads(l[5:]) for l in open(f"runs/{run}/log.txt", encoding="utf-8") if l.startswith("ARGS "))
args["seed"] = seed
name = run[:-len("_seed0")] if run.endswith("_seed0") else run
args["out"] = f"runs/{name}_seed{seed}"
if (args.get("init") or "").endswith("init/vit_tiny_r224_seed0_vit.pt"):
    args["init"] = args["init"].replace("init/vit_tiny_r224_seed0_vit.pt", f"init/vit_tiny_r224_seed{seed}_vit.pt")
argv = []
for a in T.parser()._actions:
    if not a.option_strings or a.dest not in args or a.dest == "help":
        continue
    v, flag = args[a.dest], a.option_strings[0]
    if isinstance(a, argparse.BooleanOptionalAction):
        argv.append(flag if v else "--no-" + flag[2:])
    elif isinstance(a, argparse._StoreTrueAction):
        if v: argv.append(flag)
    elif v is None:
        continue
    elif isinstance(v, list):
        argv += [flag] + [str(x) for x in v]
    else:
        argv += [flag, str(v)]
print(" ".join(shlex.quote(x) for x in argv))
