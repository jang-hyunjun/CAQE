import torch
import torch.nn as nn
import torch.nn.functional as F


class VQVAE(nn.Module):
    def __init__(
        self,
        input_dim=768,
        hidden_dim=512,
        bottleneck_dim=128,
        num_embeddings=8000,
        embedding_dim=64,
        beta=0.25,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),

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

        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, bottleneck_dim),
            nn.LeakyReLU(0.1),

            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),

            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def quantize(self, z_e):
        """
        z_e: [batch_size, embedding_dim]

        return:
            quant_loss : VQ quantization loss
            z_q        : raw quantized vector
            z_q_st     : straight-through quantized vector
            indices    : selected codebook indices
            perplexity : codebook usage perplexity
        """

        # 거리 계산:
        z_norm = torch.sum(z_e ** 2, dim=1, keepdim=True)          # [B, 1]
        e_norm = torch.sum(self.codebook.weight ** 2, dim=1)       # [K]

        dists = (
            z_norm
            + e_norm
            - 2 * torch.matmul(z_e, self.codebook.weight.t())
        )                                                         # [B, K]

        #코드북 선택 하나만
        indices = torch.argmin(dists, dim=1)                      # [B]
        z_q = self.codebook(indices)                              # [B, D]

        # 첫 번째: encoder output이 선택된 code에 붙도록 함
        commit_loss = torch.mean((z_q.detach() - z_e) ** 2)

        # 두 번째: codebook vector가 encoder output 쪽으로 움직이도록 함
        codebook_loss = torch.mean((z_q - z_e.detach()) ** 2)

        # 원문대로 beta가 두 번째 항에 붙음
        quant_loss = commit_loss + self.beta * codebook_loss

        # straight-through estimator
        # forward 값은 z_q,gradient는 z_e로 흐름
        z_q_st = z_e + (z_q - z_e).detach()

        # perplexity: codebook이 얼마나 다양하게 쓰였는지 확인 해보고
        counts = torch.bincount(
            indices,
            minlength=self.num_embeddings,
        ).float()

        avg_probs = counts / counts.sum().clamp_min(1.0)

        perplexity = torch.exp(
            -torch.sum(avg_probs * torch.log(avg_probs + 1e-10))
        )

        return quant_loss, z_q, z_q_st, indices, perplexity, commit_loss, codebook_loss

    #코드북 초기화 해준 다음에
    @torch.no_grad()
    def init_codebook(self, centers):
        """
        centers: [num_embeddings, embedding_dim]
        K-means로 codebook 초기화할 때 사용.
        """
        if not torch.is_tensor(centers):
            centers = torch.tensor(centers, dtype=self.codebook.weight.dtype)

        centers = centers.to(self.codebook.weight.device)

        assert centers.shape == self.codebook.weight.shape, (
            f"centers shape {centers.shape} != "
            f"codebook shape {self.codebook.weight.shape}"
        )

        self.codebook.weight.copy_(centers)

    def forward(self, x):
        z_e = self.encode(x)

        (
            quant_loss,
            z_q,
            z_q_st,
            indices,
            perplexity,
            commit_loss,
            codebook_loss,
        ) = self.quantize(z_e)

        # decoder에는 straight-through vector를 넣음
        x_recon = self.decode(z_q_st)

        recon_loss = F.mse_loss(x_recon, x)

        # VQ-VAE loss
        vq_loss = recon_loss + quant_loss

        return {
            "loss": vq_loss,
            "vq_loss": vq_loss,
            "quant_loss": quant_loss,
            "recon_loss": recon_loss,
            "commit_loss": commit_loss,
            "codebook_loss": codebook_loss,
            "perplexity": perplexity,
            "indices": indices,
            "x_recon": x_recon,
            "z_e": z_e,
            "z_q": z_q,
            "z_q_st": z_q_st,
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

        # classifier에도 straight-through vector를 넣음
        logits = self.classifier(out["z_q_st"])

        out["logits"] = logits

        return out