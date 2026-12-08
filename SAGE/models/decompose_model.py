from typing import List, Optional

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionMLP(nn.Module):

    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        self.use_residual = (input_dim == output_dim)

        layers = []
        dims = [input_dim] + hidden_dims + [output_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.use_residual:
            out = out + x
        return out


class SoftTripleHead(nn.Module):

    def __init__(self, dim: int, num_classes: int = 2, K: int = 2,
                 scale: float = 20.0, margin: float = 0.1, gamma: float = 0.1):
        super().__init__()
        self.K = K
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        self.gamma = gamma

        self.proxies = nn.Parameter(torch.randn(num_classes * K, dim))
        nn.init.xavier_uniform_(self.proxies)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        proxies = F.normalize(self.proxies, dim=-1)

        sim_all = features @ proxies.t()

        sim_reshaped = sim_all.view(-1, self.num_classes, self.K)
        attn = F.softmax(sim_reshaped / self.gamma, dim=-1)
        sim_class = (attn * sim_reshaped).sum(dim=-1)

        return sim_class * self.scale

    def forward_with_margin(self, features: torch.Tensor,
                            labels: torch.Tensor) -> torch.Tensor:
        sim_class = self.forward(features) / self.scale

        one_hot = F.one_hot(labels, self.num_classes).float()
        sim_class = sim_class - one_hot * self.margin

        return sim_class * self.scale


class DecomposeModel(nn.Module):

    def __init__(
        self,
        clip_model_name: str = "ViT-L-14",
        clip_pretrained: str = "openai",
        feature_dim: int = 768,
        bottleneck_dim: int = 256,
        mlp_hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
        num_classes: int = 2,
        K: int = 2,
        softtriple_scale: float = 20.0,
        softtriple_margin: float = 0.1,
        softtriple_gamma: float = 0.1,
        real_prompts: Optional[List[str]] = None,
        fake_prompts: Optional[List[str]] = None,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.bottleneck_dim = bottleneck_dim

        self.text_proxy = nn.Parameter(torch.randn(feature_dim))

        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_model_name, pretrained=clip_pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(clip_model_name)
        self.clip_model.eval()
        for p in self.clip_model.parameters():
            p.requires_grad = False

        if mlp_hidden_dims is None:
            mlp_hidden_dims = [512]
        self.projection_mlp = ProjectionMLP(
            feature_dim, mlp_hidden_dims, bottleneck_dim, dropout
        )

        self.head = SoftTripleHead(
            dim=bottleneck_dim,
            num_classes=num_classes,
            K=K,
            scale=softtriple_scale,
            margin=softtriple_margin,
            gamma=softtriple_gamma,
        )

        if real_prompts is None:
            real_prompts = ["a real photograph"]
        if fake_prompts is None:
            fake_prompts = ["an AI-generated image"]
        self._init_prompt_embeddings(real_prompts, fake_prompts)

    @torch.no_grad()
    def _init_prompt_embeddings(self, real_prompts: List[str], fake_prompts: List[str]):
        real_emb = self._encode_prompt_ensemble(real_prompts)
        fake_emb = self._encode_prompt_ensemble(fake_prompts)
        self.register_buffer("real_prompt_emb", real_emb)
        self.register_buffer("fake_prompt_emb", fake_emb)

    @torch.no_grad()
    def _encode_prompt_ensemble(self, prompts: List[str]) -> torch.Tensor:
        tokens = self.tokenizer(prompts)
        embeddings = self.clip_model.encode_text(tokens)
        embeddings = F.normalize(embeddings, dim=-1)
        mean_emb = embeddings.mean(dim=0)
        return F.normalize(mean_emb, dim=-1)

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError("Expected an image batch with shape [batch, channels, height, width].")
        return F.normalize(self.clip_model.encode_image(images), dim=-1)

    @torch.no_grad()
    def encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.clip_model.encode_text(text_tokens), dim=-1)

    def decompose(self, image_feat: torch.Tensor, text_feat: torch.Tensor) -> torch.Tensor:
        return image_feat - text_feat

    def _project(self, image_feat: torch.Tensor, text_feat: torch.Tensor) -> torch.Tensor:
        decomposed = self.decompose(image_feat, text_feat)
        projected = self.projection_mlp(decomposed)
        return F.normalize(projected, dim=-1)

    @torch.no_grad()
    def forward_proxy(self, image_feat: torch.Tensor,
                      labels: Optional[torch.Tensor] = None) -> dict:
        text_feat = F.normalize(self.text_proxy.unsqueeze(0), dim=-1).expand(
            image_feat.shape[0], -1
        )
        projected = self._project(image_feat, text_feat)

        if labels is not None:
            logits = self.head.forward_with_margin(projected, labels)
        else:
            logits = self.head(projected)

        return {
            "logits": logits,
            "projected": projected,
        }

    def forward(
        self,
        images: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        n_captions: Optional[List[int]] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        image_feat = self.encode_image(images)
        if text_tokens is None:
            if self.training:
                raise ValueError("Training requires images and their tokenized captions.")
            return self.forward_proxy(image_feat, labels)

        if n_captions is None or len(n_captions) != len(images) or any(n < 1 for n in n_captions):
            raise ValueError("Supply one positive caption count per image.")
        caption_features = self.encode_text(text_tokens)
        text_feat = torch.stack([
            F.normalize(group.mean(dim=0), dim=-1)
            for group in caption_features.split(n_captions)
        ])
        z_paired = self._project(image_feat, text_feat)
        z_proxy = self._project(
            image_feat,
            F.normalize(self.text_proxy.unsqueeze(0), dim=-1).expand(image_feat.shape[0], -1)
        )

        if labels is not None:
            logits_paired = self.head.forward_with_margin(z_paired, labels)
            logits_proxy = self.head.forward_with_margin(z_proxy, labels)
        else:
            logits_paired = self.head(z_paired)
            logits_proxy = self.head(z_proxy)

        return {
            "logits_paired": logits_paired,
            "logits_proxy": logits_proxy,
            "z_paired": z_paired,
            "z_proxy": z_proxy,
            "text_feat": text_feat,
        }
