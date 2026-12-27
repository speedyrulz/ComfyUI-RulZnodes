"""KSampler that can move to the next sampler and / or scheduler in the list after each run.

The stepping happens in the browser (web/ksampler_step.js), like the seed's control after generate: each queued
run carries its own sampler and scheduler, so a queue of several runs goes through the list and every saved
image has the values it was made with.
"""
import nodes

AFTER_RUN = ("fixed", "increment")


def _after_run(what):
    return (list(AFTER_RUN), {
        "default": "fixed",
        "tooltip": f"What happens to the {what} after each run. fixed: it stays. increment: the next one in the "
                   "list is selected, and after the last one the first. With both on increment, sampler and scheduler "
                   "move on together.",
    })


class RulZKSamplerStep:
    @classmethod
    def INPUT_TYPES(cls):
        # KSampler's own settings, so its lists (and samplers added by other packs) are here as well.
        required = {}
        for name, spec in nodes.NODE_CLASS_MAPPINGS["KSampler"].INPUT_TYPES()["required"].items():
            required[name] = spec
            if name == "sampler_name":
                required["sampler_after_run"] = _after_run("sampler")
            elif name == "scheduler":
                required["scheduler_after_run"] = _after_run("scheduler")
        return {"required": required}

    RETURN_TYPES = ("LATENT", "STRING", "STRING")
    RETURN_NAMES = ("LATENT", "sampler_name", "scheduler")
    OUTPUT_TOOLTIPS = (
        "The denoised latent.",
        "The sampler this run used, for a label or a file name.",
        "The scheduler this run used, for a label or a file name.",
    )
    FUNCTION = "sample"
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "KSampler that can select the next sampler and / or scheduler in the list after each run, to try them "
        "one after another. To compare them fairly, set the seed's 'control after generate' to fixed."
    )
    SEARCH_ALIASES = ["ksampler", "sampler", "increment sampler", "next scheduler", "compare samplers"]

    def sample(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image,
               denoise=1.0, sampler_after_run="fixed", scheduler_after_run="fixed"):
        latent, = nodes.common_ksampler(
            model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=denoise
        )
        return {
            "ui": {"text": [f"{sampler_name} / {scheduler}"]},
            "result": (latent, sampler_name, scheduler),
        }


NODE_CLASS_MAPPINGS = {"RulZKSamplerStep": RulZKSamplerStep}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZKSamplerStep": "RulZ KSampler Step"}
