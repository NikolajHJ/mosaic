"""Use Boltz 2.2.1 with native CPU FP32 arithmetic."""

from boltz import main as inference


native_trainer = inference.Trainer


def cpu_trainer(*args, **kwargs):
    if kwargs.get("accelerator") != "cpu":
        raise ValueError("This entry point is only for direct CPU inference")
    kwargs["precision"] = "32-true"
    return native_trainer(*args, **kwargs)


inference.Trainer = cpu_trainer
inference.cli()
