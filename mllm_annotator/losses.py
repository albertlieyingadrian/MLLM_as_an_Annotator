"""The student's losses (Sec. 3.2): the distillation loss L_dist under the joint condition, and the unlikelihood loss
L_rep on the repeated n-grams of rollouts that loop."""
import torch

LOOP_THRESHOLD = 0.5                    # a rollout loops when more than this share of its 4-grams repeat


def distillation_loss(student_logps, self_teacher_logps, direction, keep):
    """L_dist of one rollout. Token t gets the weight rho_t = s * relu(s * delta_t): the direction s (+1 or -1) from the
    pseudo-answer and the magnitude delta_t = log pi_T(o_t) - log pi_theta(o_t) from the self-teacher (no gradient), so
    it is updated only when the two agree. Loss = -(1/L) sum_t keep_t * rho_t * log pi_theta(o_t)."""
    delta = (self_teacher_logps - student_logps).detach()
    return -(direction * torch.relu(direction * delta) * keep * student_logps).sum() / max(1, student_logps.numel())


def repetition_rate(token_ids, n=4):
    """Share of the n-grams of a rollout that repeat an earlier n-gram."""
    if len(token_ids) <= n:
        return 0.0
    grams = [tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def repeated_positions(token_ids, n=4):
    """Bool [L]: position l completes an n-gram that already ended at an earlier position."""
    seen, out = set(), [False] * len(token_ids)
    for i in range(n - 1, len(token_ids)):
        g = tuple(token_ids[i - n + 1:i + 1])
        out[i] = g in seen
        seen.add(g)
    return out


def unlikelihood_loss(student_logits, completion, mask):
    """L_rep per token: -log(1 - p_theta(o_t)) at the masked positions, 0 elsewhere: [L] (fp32)."""
    ids = torch.as_tensor(completion, device=student_logits.device).view(-1, 1)
    logp = torch.log_softmax(student_logits.float(), dim=-1).gather(-1, ids).squeeze(-1)
    return -torch.log1p(-logp.exp().clamp(max=1 - 1e-5)) * mask.float()
