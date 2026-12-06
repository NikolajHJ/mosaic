"""Submit a sealed sequential pair using the validated bridge launch template."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile


def main(args):
    root = args.root.resolve()
    archive = root/"source.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != args.digest:
        raise ValueError("Release checksum mismatch")
    with tarfile.open(archive) as tar:
        if tar.extractfile("experiments/vae/submit_frozen_correction.py").read() != Path(__file__).read_bytes():
            raise ValueError("Unsealed submitter")
    template = json.loads((args.bridge/"control0.submission.json").read_bytes())["argv"]
    if "-w" in template or template[template.index("-q")+1] != "gpuv100":
        raise ValueError("Unexpected scheduler template")
    sys.path.insert(0,str(Path.home()/"dbmol-control/vae-margin-benchmark-20261126a"))
    from submit_margin_benchmark import submit_once
    predecessor = None
    for arm, hours in (("blend",3),("correction",5)):
        argv = template.copy()
        changes = {"-J":"vae-frozen-"+arm, "-W":"%02d:00"%hours,
                   "-oo":root/(arm+".%J.out"), "-eo":root/(arm+".%J.err"),
                   "--archive":archive,"--archive-sha256":args.digest,
                   "--receipt":root/(arm+".launch.json"),"--release":root/("release-"+arm),
                   "--run-seconds":hours*3600-1800,"--variant":arm,"--output":root/arm}
        for flag,value in changes.items():
            argv[argv.index(flag)+1] = str(value)
        argv[argv.index("LATENTMOL_EVALUATION_MODULE=experiments.vae.bridge_confirmation")] = (
            "LATENTMOL_EVALUATION_MODULE=experiments.vae.frozen_correction")
        if predecessor:
            argv[1:1] = ["-w","done(%s)"%predecessor]
        if args.dry_run:
            print(json.dumps(argv))
            predecessor = 1
        else:
            predecessor = submit_once(root,arm,argv)
            print(arm,predecessor,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("digest")
    p.add_argument("bridge",type=Path)
    p.add_argument("--dry-run",action="store_true")
    main(p.parse_args())
