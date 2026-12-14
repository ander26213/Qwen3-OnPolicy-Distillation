"""Full-vocabulary reverse KL on fixed or student-sampled causal-LM trajectories."""

import math

import torch


def assert_shared_tokenizer(student_tokenizer, teacher_tokenizer):
    """The same input IDs must represent the same tokens for both models."""
    if student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError("Student and teacher token-to-ID mappings differ")
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if getattr(student_tokenizer, name) != getattr(teacher_tokenizer, name):
            raise ValueError(f"Student and teacher disagree on {name}")


def reverse_kl_loss(student_logits, teacher_logits, labels, **temperatures):
    return distillation_kl_loss(student_logits, teacher_logits, labels, direction="reverse",
                                **temperatures)


def distillation_kl_loss(student_logits, teacher_logits, labels, *, direction="reverse",
                         student_temperature=1.0, teacher_temperature=1.0):
    """Compute the selected KL direction at response positions, including real EOS.

    Feed both models the very same trajectory. Labels are [batch, time] token
    IDs with prompt and padding marked -100, as produced by core.build_feature.
    At each response prefix use the whole next-token distribution. Eq. (2) of
    GKD averages over tokens within each response, then over examples.
    """
    if student_logits.ndim != 3 or student_logits.shape != teacher_logits.shape:
        raise ValueError("Both models must return the same [batch, time, vocab] shape")
    if labels.shape != student_logits.shape[:2] or labels.shape[0] == 0 or labels.shape[1] < 2:
        raise ValueError("Expected labels for a nonempty batch of prompt/response sequences")
    for temperature in (teacher_temperature, student_temperature):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Distillation temperatures must be finite and positive")

    if (labels[:, 0] != -100).any():
        raise ValueError("The first input token must be in the masked prompt")
    response_mask = labels[:, 1:] != -100
    lengths = response_mask.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("Each example needs at least one response token")

    # labels[:, t+1] selects logits[:, t], i.e. the prefix before this token.
    rows, positions = response_mask.nonzero(as_tuple=True)
    student = student_logits[rows, positions].float() / student_temperature
    teacher = teacher_logits.detach()[rows, positions].float() / teacher_temperature
    student_logp = student.log_softmax(dim=-1)
    teacher_logp = teacher.log_softmax(dim=-1)
    if direction == "reverse":
        token_kl = (student_logp.exp() * (student_logp - teacher_logp)).sum(dim=-1)
    elif direction == "forward":
        token_kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(dim=-1)
    else:
        raise ValueError(f"Unknown KL direction: {direction}")
    return (token_kl / lengths[rows]).sum() / labels.shape[0]
