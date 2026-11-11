import torch
import torch.nn.functional as F

from data import get_batch
from train import BATCH_SIZE, BLOCK_SIZE


def distill(student, teachers, server_data, steps, lr, temperature, device):
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr)
    for teacher in teachers:
        teacher.eval()
    student.train()

    for _ in range(steps):
        x, _ = get_batch(server_data, BATCH_SIZE, BLOCK_SIZE, device)

        with torch.no_grad():
            teacher_probs = 0
            for teacher in teachers:
                teacher_probs = teacher_probs + F.softmax(teacher(x) / temperature, dim=-1)
            teacher_probs = teacher_probs / len(teachers)

        student_log_probs = F.log_softmax(student(x) / temperature, dim=-1)
        vocab_size = student_log_probs.shape[-1]
        loss = F.kl_div(
            student_log_probs.reshape(-1, vocab_size),
            teacher_probs.reshape(-1, vocab_size),
            reduction="batchmean",
        )
        # Multiplying by T squared keeps the size of the gradients similar for any temperature (Hinton et al. 2015).
        loss = loss * temperature ** 2

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return loss.item()
