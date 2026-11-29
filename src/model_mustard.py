import numpy as np
import dgl
from dgl.nn.pytorch import conv
import torch
from torch import nn
import torch.nn.functional as F

def calculate_js_divergence(text_distribution, image_distribution, audio_distribution):
    """Return one normalized JS-divergence score per graph in the batch.

    Each input has shape ``[batch, heads, feature_dim]``.  The probability
    distributions are normalized over the attention-head axis, matching the
    MCM equations in the paper.  The returned tensor has shape ``[batch]`` and
    remains connected to the computation graph.
    """
    distributions = torch.stack(
        [text_distribution, image_distribution, audio_distribution], dim=1
    ).float()
    probabilities = F.softmax(distributions, dim=2)
    mean_probability = probabilities.mean(dim=1, keepdim=True)

    eps = torch.finfo(probabilities.dtype).eps
    probabilities = probabilities.clamp_min(eps)
    mean_probability = mean_probability.clamp_min(eps)

    kl = (
        probabilities
        * (probabilities.log() - mean_probability.log())
    ).sum(dim=2)
    return kl.mean(dim=(1, 2)) / np.log(2.0)


class CrossModalAttention(nn.Module):
    def __init__(self, feature_dim=256, num_modalities=3):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_modalities = num_modalities
        self.transform_layer = nn.Linear(feature_dim, feature_dim)
        self.softmax = nn.Softmax(dim=-1)
        self.projection_layer = nn.Linear(num_modalities * feature_dim, feature_dim)
        self.modality_weights = nn.Parameter(torch.ones(num_modalities))
        self.layer_norm = nn.LayerNorm(feature_dim)

    def calculate_attention(self, query, key, value):
        """计算注意力特征"""
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / (query.size(-1) ** 0.5)
        attention_weights = self.softmax(attention_scores)
        return torch.matmul(attention_weights, value)

    def generate_mask(self, attended, attended_modalities):
        """根据各模态的注意力特征与共享特征的差异生成掩码"""
        differences = [torch.abs(attended - attended_modality) for attended_modality in attended_modalities]
        norm_differences = [self.layer_norm(diff) for diff in differences]
        weights = nn.functional.softmax(self.modality_weights, dim=0)
        combined_diff = sum(w * diff for w, diff in zip(weights, norm_differences))
        return torch.sigmoid(combined_diff)

    def forward(self, shared_features, text_features, image_features, audio_features):
        for features in [shared_features, text_features, image_features, audio_features]:
            assert features.size(-1) == self.feature_dim, f"Input feature dimension must be {self.feature_dim}"

        features = [shared_features, text_features, image_features, audio_features]
        transformed_features = [self.transform_layer(f) for f in features]

        query = transformed_features[0]
        keys = transformed_features[1:]
        values = transformed_features[1:]

        attended = self.calculate_attention(query, query, query)
        attended_modalities = [self.calculate_attention(query, key, value) for key, value in zip(keys, values)]

        mask = self.generate_mask(attended, attended_modalities)

        adjusted_modalities = [attended_modality * mask for attended_modality in attended_modalities]

        combined_features = torch.cat(adjusted_modalities, dim=-1)
        return self.projection_layer(combined_features)


class MModel(nn.Module):
    def __init__(self):
        super(MModel, self).__init__()

        self.mm_embedding_space = nn.Sequential(
            nn.Linear(768, 768),
            nn.ELU(),
            nn.Dropout(0.4)
        )

        self.gat_layer = conv.GATConv(
            in_feats=768,
            out_feats=256,
            num_heads=4,
            feat_drop=0.5,
            attn_drop=0.0,
            residual=True,
            activation=nn.ELU()
        )

        self.additional_modalities_projection =nn.Sequential(
                nn.Linear(768, 768),
                nn.ELU(),
                nn.Dropout(0.4)
            )

        self.cross_modal_attention = CrossModalAttention()

        self.sentimentGRU = nn.GRU(
            input_size=256,
            hidden_size=256,
            num_layers=1,
            batch_first=True
        )

        self.sarcasmGRU = nn.GRU(
            input_size=512,
            hidden_size=256,
            num_layers=1,
            batch_first=True
        )

        self.directSent = nn.Linear(
            in_features=256, out_features=3)

        self.directSar = nn.Linear(
            in_features=512, out_features=2)
        self.sent_gate = nn.Linear(256, 1)
        self.sar_gate_x = nn.Linear(512, 1)
        self.sar_gate_sent = nn.Linear(256, 1)
        self.sar_gate_sar = nn.Linear(256, 1)

    def forward(self, g, text_graph, image_graph, audio_graph):
        x = g.ndata['features']
        text_features = text_graph.ndata['features']
        image_features = image_graph.ndata['features']
        audio_features = audio_graph.ndata['features']

        x_shared = self.mm_embedding_space(x)

        x_fused = self.gat_layer(g, x_shared)
        x_fused = x_fused.mean(1)

        text_feature_nodes = self.additional_modalities_projection(text_features)
        text_feature_nodes = self.gat_layer(text_graph, text_feature_nodes)
        text_graph.ndata['mcm_features'] = text_feature_nodes
        text_mcm_feature = dgl.mean_nodes(text_graph, 'mcm_features')

        image_feature_nodes = self.additional_modalities_projection(image_features)
        image_feature_nodes = self.gat_layer(image_graph, image_feature_nodes)
        image_graph.ndata['mcm_features'] = image_feature_nodes
        image_mcm_feature = dgl.mean_nodes(image_graph, 'mcm_features')

        audio_feature_nodes = self.additional_modalities_projection(audio_features)
        audio_feature_nodes = self.gat_layer(audio_graph, audio_feature_nodes)
        audio_graph.ndata['mcm_features'] = audio_feature_nodes
        audio_mcm_feature = dgl.mean_nodes(audio_graph, 'mcm_features')

        g.ndata['features'] = x_fused
        x = dgl.mean_nodes(g, 'features')

        x_cross_per_graph = []
        x_fused_per_graph = torch.split(
            x_fused, g.batch_num_nodes().detach().cpu().tolist(), dim=0
        )
        for batch_index, shared_nodes in enumerate(x_fused_per_graph):
            x_cross_per_graph.append(
                self.cross_modal_attention(
                    shared_nodes.unsqueeze(0),
                    text_mcm_feature[batch_index].unsqueeze(0),
                    image_mcm_feature[batch_index].unsqueeze(0),
                    audio_mcm_feature[batch_index].unsqueeze(0),
                ).squeeze(0)
            )
        x_cross_nodes = torch.cat(x_cross_per_graph, dim=0)

        g.ndata['features'] = x_cross_nodes

        x_cross = dgl.mean_nodes(g, 'features')

        js_divergence = calculate_js_divergence(
            text_mcm_feature, image_mcm_feature, audio_mcm_feature
        )
        x = x.unsqueeze(1)


        sentGRU, sentHidden = self.sentimentGRU(x)

        sent_gate_value = torch.sigmoid(self.sent_gate(sentHidden[-1]))
        sentOutput = self.directSent(sent_gate_value * sentHidden[-1])

        sarInput = torch.cat([x, x_cross.unsqueeze(1)], dim=2)

        sar_gate_x_value = torch.sigmoid(self.sar_gate_x(sarInput))
        sarGRU, sarHidden = self.sarcasmGRU(sar_gate_x_value * sarInput)

        sar_gate_sent_value = torch.sigmoid(self.sar_gate_sent(sentHidden[-1]))
        sar_gate_sar_value = torch.sigmoid(self.sar_gate_sar(sarHidden[-1]))
        sarOutput = self.directSar(
            torch.cat([sar_gate_sar_value * sarHidden[-1], sar_gate_sent_value * sentHidden[-1]], dim=1))

        return sarOutput, sentOutput, js_divergence
