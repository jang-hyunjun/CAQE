import torch
import torch.nn.functional as F


def compute_vocab_loss(logits, target_ids, ignore_index=-100):
    return F.cross_entropy(
        logits,
        target_ids,
        ignore_index=ignore_index,
    )


def compute_e2e_loss(
    out,
    target_ids,
    lambda_vq=1.0,
    ignore_index=-100,
):
    vocab_loss = compute_vocab_loss(
        logits=out["logits"],
        target_ids=target_ids,
        ignore_index=ignore_index,
    )

    vq_loss = out["vq_loss"]

    total_loss = vocab_loss + lambda_vq * vq_loss

    loss_dict = {
        "loss": total_loss,
        "vocab_loss": vocab_loss,
        "vq_loss": vq_loss,
        "recon_loss": out["recon_loss"],
        "quant_loss": out["quant_loss"],
        "commit_loss": out["commit_loss"],
        "codebook_loss": out["codebook_loss"],
    }

    if "perplexity" in out:
        loss_dict["perplexity"] = out["perplexity"]

    return total_loss, loss_dict


@torch.no_grad()
def init_codebook_usage(num_embeddings, device="cpu"):
    """
    validation 전체에서 codebook 사용량을 누적할 counter.
    """
    return torch.zeros(
        num_embeddings,
        dtype=torch.long,
        device=device,
    )


@torch.no_grad()
def update_codebook_usage(usage_counter, indices):
    """
    usage_counter: [num_embeddings]
    indices      : [B]
    """
    indices = indices.detach().view(-1).to(usage_counter.device)

    counts = torch.bincount(
        indices,
        minlength=usage_counter.numel(),
    )

    usage_counter += counts

    return usage_counter


@torch.no_grad()
def summarize_codebook_usage(usage_counter):
    """
    validation 전체 codebook 사용 통계.
    """
    usage_counter = usage_counter.detach()

    total_assignments = usage_counter.sum().item()
    used_codes = (usage_counter > 0).sum().item()
    num_embeddings = usage_counter.numel()
    dead_codes = num_embeddings - used_codes

    usage_ratio = used_codes / max(num_embeddings, 1)

    probs = usage_counter.float()
    probs = probs / probs.sum().clamp_min(1.0)

    perplexity = torch.exp(
        -torch.sum(probs * torch.log(probs + 1e-10))
    ).item()

    return {
        "used_codes": used_codes,
        "dead_codes": dead_codes,
        "num_embeddings": num_embeddings,
        "usage_ratio": usage_ratio,
        "global_perplexity": perplexity,
        "total_assignments": total_assignments,
    }