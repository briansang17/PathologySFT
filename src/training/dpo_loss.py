"""Direct preference optimization loss.

This is the Bradley-Terry DPO objective from Rafailov et al. (2023). It is not
a supervised cross-entropy loss. MLX training code calls the same formula.

Example:
    python -c "from training.dpo_loss import dpo_loss; print(dpo_loss(-10, -20, -10, -20, 0.1)['loss'])"
"""

import math


def dpo_loss(
    policy_chosen_logp: float,
    policy_rejected_logp: float,
    reference_chosen_logp: float,
    reference_rejected_logp: float,
    beta: float = 0.1,
) -> dict:
    """Return DPO loss and reward terms for one preference pair.

    Loss is -log sigmoid(beta * ((pi_c - pi_r) - (ref_c - ref_r))).
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    logits = (policy_chosen_logp - policy_rejected_logp) - (
        reference_chosen_logp - reference_rejected_logp
    )
    scaled = beta * logits
    # -log(sigmoid(scaled)) with a stable softplus.
    if scaled >= 0:
        loss = math.log1p(math.exp(-scaled))
    else:
        loss = -scaled + math.log1p(math.exp(scaled))
    chosen_reward = beta * (policy_chosen_logp - reference_chosen_logp)
    rejected_reward = beta * (policy_rejected_logp - reference_rejected_logp)
    return {
        "loss": loss,
        "chosen_reward": chosen_reward,
        "rejected_reward": rejected_reward,
        "margin": chosen_reward - rejected_reward,
        "accuracy": chosen_reward > rejected_reward,
        "logits": logits,
    }
