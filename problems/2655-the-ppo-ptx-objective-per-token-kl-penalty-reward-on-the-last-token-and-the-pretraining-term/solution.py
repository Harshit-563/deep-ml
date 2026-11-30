import numpy as np


def token_rewards(score, logp_rl, logp_sft, beta=0.02):
    """Per-token rewards: KL penalty at every token, the RM score on the last one."""

    rewards = -beta * (np.array(logp_rl) - np.array(logp_sft))
    rewards[-1] += score

    return rewards.tolist()


def ppo_ptx_objective(scores, logp_rl, logp_sft, pretrain_logp,
                      beta=0.02, gamma=27.8):
    """KL-penalized reward term, pretraining log-likelihood term, and the combined objective."""

    kl_penalties = [
        np.sum(np.array(rl) - np.array(sft))
        for rl, sft in zip(logp_rl, logp_sft)
    ]

    mean_log_ratio = np.mean(kl_penalties)

    rl_term = np.mean([
        score - beta * kl
        for score, kl in zip(scores, kl_penalties)
    ])

    ptx_term = (
        np.mean([np.sum(seq) for seq in pretrain_logp])
        if len(pretrain_logp) > 0
        else 0.0
    )

    objective = rl_term + gamma * ptx_term

    return {
        "mean_log_ratio": round(float(mean_log_ratio), 4),
        "rl_term": round(float(rl_term), 4),
        "ptx_term": round(float(ptx_term), 4),
        "objective": round(float(objective), 4),
    }


def rlhf_settings(iteration, n_episodes=256000):
    """InstructGPT's RLHF settings, with the warmed-up learning-rate scale for this iteration."""

    batch = 512
    minibatch = 64
    minibatches = batch // minibatch
    inner_epochs = 1

    iterations = n_episodes // batch
    gradient_steps = iterations * minibatches * inner_epochs

    pretrain_per_minibatch = 512
    pretrain_total = gradient_steps * pretrain_per_minibatch

    lr_scale = 0.1 + 0.9 * min(iteration, 10) / 10

    return {
        "batch": batch,
        "minibatch": minibatch,
        "minibatches": minibatches,
        "inner_epochs": inner_epochs,
        "iterations": iterations,
        "gradient_steps": gradient_steps,
        "beta": 0.02,
        "gamma": 27.8,
        "clip": 0.2,
        "ema_decay": 0.992,
        "pretrain_per_minibatch": pretrain_per_minibatch,
        "pretrain_total": pretrain_total,
        "lr_scale": round(float(lr_scale), 2),
    }


def ema_update(ema, params, decay=0.992):
    """One update of the exponential moving average of the weights."""

    updated = decay * np.array(ema) + (1 - decay) * np.array(params)

    return updated.tolist()