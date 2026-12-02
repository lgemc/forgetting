"""Code for "An essay about the catastrophic forgetting from a mechanistic point of view".

    hub          where the models, the crosscoder and the data live on the Hugging Face Hub
    data         the two tasks (tool use, science), their prompts for SFT and SDFT, and the scoring rules
    training     SFT and SDFT with the essay's hyperparameters, and the two-stage sequence
    sdft         the authors' SDFT trainer (vendored)
    evaluation   greedy evaluation of a checkpoint on a task
    crosscoder   the joint BatchTopK crosscoder
    activations  reading the residual stream of several models on the same text
    joint        training the crosscoder over the five checkpoints
    rotation     the analyses of chapter 2 (cross-task latents, bent shares, rotate back, Procrustes)
    latents      the latents made readable: autointerp cache, logit lens, report, label table, cards
    autointerp   naming the target latents with delphi (needs the `autointerp` extra)
"""
