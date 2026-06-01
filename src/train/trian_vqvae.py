import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPResidualLayer(nn.Module):
    def __init__(self, dim, res_hidden_dim, dropout=0.1):
        super().__init__()

        self.res_block = nn.Sequential(
            nn.LeakyReLU(0.1),
            nn.Linear(dim, res_hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(res_hidden_dim, dim),
        )

    def forward(self, x):
        return x + self.res_block(x)


class MLPResidualStack(nn.Module):
    def __init__(self, dim, res_hidden_dim, n_res_layers=2, dropout=0.1):
        super().__init__()

        self.stack = nn.ModuleList([
            MLPResidualLayer(
                dim=dim,
                res_hidden_dim=res_hidden_dim,
                dropout=dropout,
            )
            for _ in range(n_res_layers)
        ])

    def forward(self, x):
        for layer in self.stack:
            x = layer(x)

        return F.leaky_relu(x, negative_slope=0.1)


class VQVAE(nn.Module):
    def __init__(
        self,
        input_dim=768,
        hidden_dim=512,
        bottleneck_dim=128,
        num_embeddings=8000,
        embedding_dim=64,
        beta=0.25,
        res_hidden_dim=128,
        n_res_layers=2,
        dropout=0.1,
        decay=0.99,
        epsilon=1e-5,
        dead_code_threshold=1.0,
        revive_noise_scale=0.01,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta

        self.decay = decay
        self.epsilon = epsilon
        self.dead_code_threshold = dead_code_threshold
        self.revive_noise_scale = revive_noise_scale

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            MLPResidualStack(
                dim=hidden_dim,
                res_hidden_dim=res_hidden_dim,
                n_res_layers=n_res_layers,
                dropout=dropout,
            ),

            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LeakyReLU(0.1),

            nn.Linear(bottleneck_dim, embedding_dim),
        )

        self.codebook = nn.Embedding(num_embeddings, embedding_dim)

        nn.init.uniform_(
            self.codebook.weight,
            -1.0 / num_embeddings,
            1.0 / num_embeddings,
        )

        # EMA/dead code revival용 buffer
        self.register_buffer(
            "cluster_size",
            torch.ones(num_embeddings),
        )

        self.register_buffer(
            "embedding_avg",
            self.codebook.weight.data.clone(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, bottleneck_dim),
            nn.LeakyReLU(0.1),

            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            MLPResidualStack(
                dim=hidden_dim,
                res_hidden_dim=res_hidden_dim,
                n_res_layers=n_res_layers,
                dropout=dropout,
            ),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def quantize(self, z_e):
        """
        z_e: [batch_size, embedding_dim]
        """

        z_norm = torch.sum(z_e ** 2, dim=1, keepdim=True)
        e_norm = torch.sum(self.codebook.weight ** 2, dim=1)

        dists = (
            z_norm
            + e_norm
            - 2 * torch.matmul(z_e, self.codebook.weight.t())
        )

        indices = torch.argmin(dists, dim=1)
        z_q = self.codebook(indices)

        commit_loss = torch.mean((z_q.detach() - z_e) ** 2)
        codebook_loss = torch.mean((z_q - z_e.detach()) ** 2)

        # 원문 스타일
        quant_loss = commit_loss + self.beta * codebook_loss

        z_q_st = z_e + (z_q - z_e).detach()

        counts = torch.bincount(
            indices,
            minlength=self.num_embeddings,
        ).float()

        avg_probs = counts / counts.sum().clamp_min(1.0)

        perplexity = torch.exp(
            -torch.sum(avg_probs * torch.log(avg_probs + 1e-10))
        )

        return {
            "quant_loss": quant_loss,
            "z_q": z_q,
            "z_q_st": z_q_st,
            "indices": indices,
            "perplexity": perplexity,
            "commit_loss": commit_loss,
            "codebook_loss": codebook_loss,
        }

    @torch.no_grad()
    def update_code_usage_and_revive(self, z_e, indices):
        """
        code usage를 EMA로 누적하고,
        dead code를 active code 주변으로 재초기화.
        """

        z_e = z_e.detach()
        indices = indices.detach()

        one_hot = F.one_hot(
            indices,
            num_classes=self.num_embeddings,
        ).float()

        batch_cluster_size = one_hot.sum(dim=0)
        batch_embed_sum = one_hot.t() @ z_e

        # code usage EMA
        self.cluster_size.mul_(self.decay).add_(
            batch_cluster_size,
            alpha=1.0 - self.decay,
        )

        # code vector 평균 EMA
        self.embedding_avg.mul_(self.decay).add_(
            batch_embed_sum,
            alpha=1.0 - self.decay,
        )

        # EMA codebook update
        n = self.cluster_size.sum()

        cluster_size_normalized = (
            (self.cluster_size + self.epsilon)
            / (n + self.num_embeddings * self.epsilon)
            * n
        )

        self.codebook.weight.data.copy_(
            self.embedding_avg / cluster_size_normalized.unsqueeze(1)
        )

        # dead code revive
        dead_mask = self.cluster_size < self.dead_code_threshold

        if not dead_mask.any():
            return

        n_dead = dead_mask.sum().item()
        n_replace = min(n_dead, z_e.size(0))

        if n_replace <= 0:
            return

        dead_indices = dead_mask.nonzero(as_tuple=True)[0][:n_replace]

        # 가장 많이 쓰인 active code를 기준점으로 사용
        active_indices = torch.argsort(
            self.cluster_size,
            descending=True,
        )[:n_replace]

        noise = torch.randn_like(
            self.codebook.weight.data[active_indices]
        ) * self.revive_noise_scale

        revived_codes = self.codebook.weight.data[active_indices] + noise

        self.codebook.weight.data[dead_indices] = revived_codes
        self.embedding_avg.data[dead_indices] = revived_codes

        # 바로 다시 dead로 잡히지 않도록 최소 usage 부여
        self.cluster_size.data[dead_indices] = self.dead_code_threshold

    @torch.no_grad()
    def init_codebook(self, centers):
        """
        centers: [num_embeddings, embedding_dim]
        K-means로 codebook 초기화할 때 사용.
        """

        if not torch.is_tensor(centers):
            centers = torch.tensor(
                centers,
                dtype=self.codebook.weight.dtype,
            )

        centers = centers.to(self.codebook.weight.device)

        assert centers.shape == self.codebook.weight.shape, (
            f"centers shape {centers.shape} != "
            f"codebook shape {self.codebook.weight.shape}"
        )

        self.codebook.weight.copy_(centers)
        self.embedding_avg.copy_(centers)
        self.cluster_size.fill_(1.0)

    def get_code_usage_stats(self):
        """
        현재 cluster_size 기준 codebook 사용 통계.
        """

        with torch.no_grad():
            used_codes = (self.cluster_size > self.dead_code_threshold).sum().item()
            dead_codes = self.num_embeddings - used_codes
            usage_ratio = used_codes / max(self.num_embeddings, 1)

            probs = self.cluster_size.float()
            probs = probs / probs.sum().clamp_min(1.0)

            global_perplexity = torch.exp(
                -torch.sum(probs * torch.log(probs + 1e-10))
            ).item()

        return {
            "used_codes": used_codes,
            "dead_codes": dead_codes,
            "usage_ratio": usage_ratio,
            "global_perplexity": global_perplexity,
        }

    def forward(self, x):
        z_e = self.encode(x)

        q_out = self.quantize(z_e)

        z_q = q_out["z_q"]
        z_q_st = q_out["z_q_st"]
        indices = q_out["indices"]

        if self.training:
            self.update_code_usage_and_revive(
                z_e=z_e,
                indices=indices,
            )

        x_recon = self.decode(z_q_st)

        recon_loss = F.mse_loss(x_recon, x)

        vq_loss = recon_loss + q_out["quant_loss"]

        usage_stats = self.get_code_usage_stats()

        return {
            "loss": vq_loss,
            "vq_loss": vq_loss,
            "quant_loss": q_out["quant_loss"],
            "recon_loss": recon_loss,
            "commit_loss": q_out["commit_loss"],
            "codebook_loss": q_out["codebook_loss"],
            "perplexity": q_out["perplexity"],
            "indices": indices,
            "x_recon": x_recon,
            "z_e": z_e,
            "z_q": z_q,
            "z_q_st": z_q_st,
            "used_codes": usage_stats["used_codes"],
            "dead_codes": usage_stats["dead_codes"],
            "usage_ratio": usage_stats["usage_ratio"],
            "global_perplexity": usage_stats["global_perplexity"],
        }


class VocabClassifier(nn.Module):
    def __init__(
        self,
        vqvae_model,
        vocab_size,
        embedding_dim=64,
    ):
        super().__init__()

        self.vqvae = vqvae_model

        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),

            nn.Linear(256, 1024),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),

            nn.Linear(1024, vocab_size),
        )

    def forward(self, x):
        out = self.vqvae(x)

        logits = self.classifier(out["z_q_st"])

        out["logits"] = logits

        return out