import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def parse_temperatures(temperatures):
    if temperatures is None:
        return [1.0, 2.0, 4.0, 99.0]
    if isinstance(temperatures, str):
        values = [x.strip() for x in temperatures.split(",") if x.strip()]
        if not values:
            raise ValueError("csra_temperatures must not be empty.")
        return [float(x) for x in values]
    if isinstance(temperatures, (list, tuple)):
        if len(temperatures) == 0:
            raise ValueError("csra_temperatures must not be empty.")
        return [float(x) for x in temperatures]
    raise TypeError("csra_temperatures must be None, string, list, or tuple.")


class CSRAHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, temperatures=None, lam: float = 0.2):
        super().__init__()
        self.temperatures = parse_temperatures(temperatures)
        self.lam = float(lam)
        self.classifiers = nn.ModuleList(
            [nn.Conv2d(in_channels, num_classes, kernel_size=1, bias=True) for _ in self.temperatures]
        )

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        logits = None
        for temperature, classifier in zip(self.temperatures, self.classifiers):
            score_map = classifier(fmap)
            score_flat = score_map.flatten(2)
            base_logit = score_flat.mean(dim=2)

            if temperature >= 99.0:
                attn_logit = score_flat.max(dim=2).values
            else:
                attn = torch.softmax(score_flat * float(temperature), dim=2)
                attn_logit = (attn * score_flat).sum(dim=2)

            head_logit = base_logit + self.lam * attn_logit
            logits = head_logit if logits is None else logits + head_logit
        return logits


class MLDecoderHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        embed_dim: int = 512,
        num_layers: int = 1,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.input_proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=False)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.query_embed = nn.Parameter(torch.empty(self.num_classes, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Parameter(torch.empty(self.num_classes, embed_dim))
        self.bias = nn.Parameter(torch.zeros(self.num_classes))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.query_embed, std=0.02)
        nn.init.normal_(self.classifier, std=0.02)

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        memory = self.input_proj(fmap).flatten(2).transpose(1, 2)
        queries = self.query_embed.unsqueeze(0).expand(memory.shape[0], -1, -1)
        decoded = self.decoder(tgt=queries, memory=memory)
        decoded = self.norm(decoded)
        logits = (decoded * self.classifier.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)
        return logits


class MyModel(nn.Module):
    """
    ConvNeXt-Tiny multi-label model for the 4-class TBCT task.

    Output order:
        logits[:, 0] = temporal area (Rt)
        logits[:, 1] = temporal area (Lt)
        logits[:, 2] = otitis media  (Rt)
        logits[:, 3] = otitis media  (Lt)

    Notes:
        - model.py does not download pretrained weights.
        - General-image pretrained weights are loaded in train.py only.
        - The stem convolution can be expanded to accept multi-slice grayscale
          input such as 5-slice or 7-slice context.
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        dropout: float = 0.4,
        in_channels: int = 3,
        backbone_name: str = "convnext_tiny",
        head_type: str = "mlp",
        csra_lambda: float = 0.2,
        csra_temperatures=None,
        decoder_layers: int = 1,
        decoder_heads: int = 8,
        decoder_ffn_dim: int = 2048,
        decoder_dropout: float = 0.1,
        collaborative_dual_branch: bool = False,
    ):
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be >= 1.")

        self.in_channels = int(in_channels)
        self.backbone_name = str(backbone_name).strip().lower()
        self.head_type = str(head_type).strip().lower()
        self.collaborative_dual_branch = bool(collaborative_dual_branch)
        self.backbone = self._build_backbone(self.backbone_name)
        self._adapt_input_stem()
        feat_dim = self._get_feature_dim()

        if self.backbone_name == "convnext_tiny":
            self.backbone.classifier[-1] = nn.Identity()
        elif self.backbone_name == "densenet121":
            self.backbone.classifier = nn.Identity()
        else:
            raise ValueError("Unsupported backbone_name.")

        if self.collaborative_dual_branch:
            self.branch_heads = nn.ModuleList(
                [
                    self._build_head(
                        feat_dim=feat_dim,
                        hidden_dim=hidden_dim,
                        dropout=dropout,
                        csra_lambda=csra_lambda,
                        csra_temperatures=csra_temperatures,
                        decoder_layers=decoder_layers,
                        decoder_heads=decoder_heads,
                        decoder_ffn_dim=decoder_ffn_dim,
                        decoder_dropout=decoder_dropout,
                    )
                    for _ in range(2)
                ]
            )
        else:
            self.head = self._build_head(
                feat_dim=feat_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                csra_lambda=csra_lambda,
                csra_temperatures=csra_temperatures,
                decoder_layers=decoder_layers,
                decoder_heads=decoder_heads,
                decoder_ffn_dim=decoder_ffn_dim,
                decoder_dropout=decoder_dropout,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.collaborative_dual_branch:
            branch_logits = self.forward_branches(x)
            return torch.stack(branch_logits, dim=0).mean(dim=0)

        return self.forward_branch(x, branch_idx=0)

    def forward_branches(self, x: torch.Tensor):
        if not self.collaborative_dual_branch:
            return [self.forward_branch(x, branch_idx=0)]

        if self.head_type == "mlp":
            feat = self.extract_pooled_features(x)
            return [head(feat) for head in self.branch_heads]

        fmap = self.extract_feature_map(x)
        return [head(fmap) for head in self.branch_heads]

    def forward_branch(self, x: torch.Tensor, branch_idx: int = 0) -> torch.Tensor:
        head = self.branch_heads[branch_idx] if self.collaborative_dual_branch else self.head
        if self.head_type == "mlp":
            feat = self.extract_pooled_features(x)
            return head(feat)

        fmap = self.extract_feature_map(x)
        return head(fmap)

    def get_head_modules(self):
        if self.collaborative_dual_branch:
            return list(self.branch_heads)
        return [self.head]

    def _build_head(
        self,
        *,
        feat_dim: int,
        hidden_dim: int,
        dropout: float,
        csra_lambda: float,
        csra_temperatures,
        decoder_layers: int,
        decoder_heads: int,
        decoder_ffn_dim: int,
        decoder_dropout: float,
    ):
        if self.head_type == "mlp":
            return nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 4),
            )
        if self.head_type == "csra":
            return CSRAHead(
                in_channels=feat_dim,
                num_classes=4,
                temperatures=csra_temperatures,
                lam=csra_lambda,
            )
        if self.head_type == "ml_decoder":
            return MLDecoderHead(
                in_channels=feat_dim,
                num_classes=4,
                embed_dim=hidden_dim,
                num_layers=decoder_layers,
                num_heads=decoder_heads,
                ffn_dim=decoder_ffn_dim,
                dropout=decoder_dropout,
            )
        raise ValueError("head_type must be one of: mlp, csra, ml_decoder")

    def _build_backbone(self, backbone_name: str):
        if backbone_name == "convnext_tiny":
            return models.convnext_tiny(weights=None)
        if backbone_name == "densenet121":
            return models.densenet121(weights=None)
        raise ValueError("backbone_name must be one of: convnext_tiny, densenet121")

    def _adapt_input_stem(self):
        if self.backbone_name == "convnext_tiny":
            stem_conv = self.backbone.features[0][0]
            if self.in_channels != stem_conv.in_channels:
                self.backbone.features[0][0] = nn.Conv2d(
                    in_channels=self.in_channels,
                    out_channels=stem_conv.out_channels,
                    kernel_size=stem_conv.kernel_size,
                    stride=stem_conv.stride,
                    padding=stem_conv.padding,
                    bias=(stem_conv.bias is not None),
                )
            return

        if self.backbone_name == "densenet121":
            stem_conv = self.backbone.features.conv0
            if self.in_channels != stem_conv.in_channels:
                self.backbone.features.conv0 = nn.Conv2d(
                    in_channels=self.in_channels,
                    out_channels=stem_conv.out_channels,
                    kernel_size=stem_conv.kernel_size,
                    stride=stem_conv.stride,
                    padding=stem_conv.padding,
                    bias=(stem_conv.bias is not None),
                )
            return

        raise ValueError("Unsupported backbone_name.")

    def _get_feature_dim(self) -> int:
        if self.backbone_name == "convnext_tiny":
            return int(self.backbone.classifier[-1].in_features)
        if self.backbone_name == "densenet121":
            return int(self.backbone.classifier.in_features)
        raise ValueError("Unsupported backbone_name.")

    def extract_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "convnext_tiny":
            return self.backbone.features(x)
        if self.backbone_name == "densenet121":
            return F.relu(self.backbone.features(x), inplace=False)
        raise ValueError("Unsupported backbone_name.")

    def extract_pooled_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "convnext_tiny":
            return self.backbone(x)
        if self.backbone_name == "densenet121":
            fmap = self.extract_feature_map(x)
            return torch.flatten(F.adaptive_avg_pool2d(fmap, (1, 1)), 1)
        raise ValueError("Unsupported backbone_name.")


def get_model():
    return MyModel()
