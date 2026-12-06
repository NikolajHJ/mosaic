"""Finish the interrupted base_full endpoint without changing its teacher or schedule."""
import argparse
from copy import deepcopy
from pathlib import Path

from experiments.vae.attention_next_leg import run
from experiments.vae.single_decoder import LossStudy
from experiments.vae.submit_bridge_confirmation import START, STEPS, PARENTS, read
from latentmol.training.projected_continuation import _read_resume
from latentmol.experiments import write_json

OFFSET = 1000
CHECKPOINT = "e9abbe7082c73a3b537b7e9822853e9ac6ec563f390ed3ccec4a3fb32cd746ec"


class Recovery(LossStudy):
    def resume(self, template, parent, source, payload, size, identity):
        # Restore the parent independently for selective distillation and the
        # fixed aromatic bank. Neither may be rebuilt from the partial student.
        template, original = super().resume(template, parent, source, payload, size, identity)
        self.previous = self.original_study = self.args.interrupted
        self.parent_template = deepcopy(template)
        self.parent_state = original["model_state"]
        self.parent_template.load_state_dict(self.parent_state)
        receipt, saved = _read_resume(self.previous/"latest.json", identity,
                                      dict(source, microbatch=16), template, payload, 3, size)
        if receipt["updates"] != START+OFFSET or receipt["sha256"] != CHECKPOINT:
            raise ValueError("Unexpected interrupted checkpoint")
        self.offset = OFFSET
        return template, saved

    def configure(self, model, optimizer, output):
        super().configure(model, optimizer, output)
        if self.encoder_sha != read(self.previous/"architecture.json")["encoder"]:
            raise ValueError("Frozen encoder changed")
        self.teacher.load_state_dict(self.parent_template.decoder.state_dict())
        # DecoderStudy.prepare recreates and checks the original bank, restores
        # the baseline, and keeps update offsets relative to START.


def main(args):
    policy = read(args.interrupted/"fork.json")["objective_continuations"][-1]["policy"]
    if (policy["ablation"] != "base_full" or policy["repair_replay"]
            or policy["projection"] != .375 or policy["updates"] != STEPS
            or policy["coordinated_sha256"] != PARENTS["control"]):
        raise ValueError("Only the matched non-replay control is resumable here")
    args.variant, args.arm = "control0", "bundle"
    study = Recovery(dict(policy,checkpoint_updates=START),args)
    report = run(args,continuation=policy,configure_student=study.configure,
                 resume_study=study.resume,update_fn=study.update,
                 evaluation_guard_factory=study.prepare,target_update=START+STEPS)
    if report["segment_updates"] != STEPS-OFFSET or report["updates"] != START+STEPS:
        raise RuntimeError("Incomplete resumed endpoint")
    write_json(args.output/"recovery.json",dict(original=str(args.interrupted),
               sha256=CHECKPOINT,previous_updates=OFFSET,completed_updates=STEPS))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("config","source-dir","resume-expanded-from","output","policy","parent","interrupted"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--resume-sha256",required=True)
    parser.add_argument("--variant",choices=["base_full"],required=True)
    main(parser.parse_args())
