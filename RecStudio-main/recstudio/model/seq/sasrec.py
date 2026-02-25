from typing import OrderedDict
import torch
from recstudio.ann import sampler
from recstudio.data import dataset
from recstudio.model import basemodel, loss_func, module, scorer


class SASRecQueryEncoder(torch.nn.Module):
    def __init__(self, fiid, embed_dim, max_seq_len, n_head, hidden_size, dropout, activation, n_layer, item_encoder, user_feat_dim=None, attribute_norm=False) -> None:
        super().__init__()
        self.attribute_norm = attribute_norm
        self.fiid = fiid
        self.item_encoder = item_encoder
        self.position_emb = torch.nn.Embedding(max_seq_len, embed_dim)
        transformer_encoder = torch.nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_head,
            dim_feedforward=hidden_size,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=False
        )
        self.transformer_layer = torch.nn.TransformerEncoder(
            encoder_layer=transformer_encoder,
            num_layers=n_layer,
        )
        self.dropout = torch.nn.Dropout(p=dropout)
        self.gather_layer = module.SeqPoolingLayer(pooling_type='last')

        ####################################################################################
        # if user_feat_dim is not None:
        #     self.user_feat_emb = {}
        #     for feat_name, feat_dim in user_feat_dim.items():
        #         self.user_feat_emb[feat_name] = torch.nn.Embedding(feat_dim, embed_dim).to(device)
        if user_feat_dim is not None:
            self.user_feat_names = list(user_feat_dim.keys())
            self.user_feat_emb = torch.nn.ModuleList([
                torch.nn.Embedding(user_feat_dim[feat_name], embed_dim) for feat_name in self.user_feat_names
            ])
        ####################################################################################

    def forward(self, batch):
        user_hist = batch['in_'+self.fiid]
        positions = torch.arange(user_hist.size(1), dtype=torch.long, device=user_hist.device)
        positions = positions.unsqueeze(0).expand_as(user_hist)
        position_embs = self.position_emb(positions)
        seq_embs = self.item_encoder(user_hist)

        mask4padding = user_hist==0 # BxL
        L = user_hist.size(-1)
        attention_mask = ~torch.tril(torch.ones((L, L), dtype=torch.bool, device=user_hist.device))
        transformer_out = self.transformer_layer(
            src=self.dropout(seq_embs+position_embs), 
            mask=attention_mask, 
            src_key_padding_mask=mask4padding
        )  # BxLxD

        if hasattr(self, 'user_feat_emb') and not self.attribute_norm:
            feat_emb = None
            for i in range(len(self.user_feat_names)):
                feat_name = self.user_feat_names[i]
                feat_encoder = self.user_feat_emb[i]
                if feat_emb is None:
                    feat_emb = feat_encoder(batch[feat_name]).squeeze()
                else:
                    feat_emb += feat_encoder(batch[feat_name]).squeeze()
            return self.gather_layer(transformer_out, batch['seqlen']) + feat_emb / len(self.user_feat_names)
        else:
            return self.gather_layer(transformer_out, batch['seqlen'])




class SASRec(basemodel.BaseRetriever):
    r"""
    SASRec models user's sequence with a Transformer.

    Model hyper parameters:
        - ``embed_dim(int)``: The dimension of embedding layers. Default: ``64``.
        - ``hidden_size(int)``: The output size of Transformer layer. Default: ``128``.
        - ``layer_num(int)``: The number of layers for the Transformer. Default: ``2``.
        - ``dropout_rate(float)``:  The dropout probablity for dropout layers after item embedding
         | and in Transformer layer. Default: ``0.5``.
        - ``head_num(int)``: The number of heads for MultiHeadAttention in Transformer. Default: ``2``.
        - ``activation(str)``: The activation function in transformer. Default: ``"gelu"``.
        - ``layer_norm_eps``: The layer norm epsilon in transformer. Default: ``1e-12``.
    """

    def _get_dataset_class(self):
        r"""SeqDataset is used for SASRec."""
        return dataset.SeqDataset


    def _get_query_encoder(self, train_data):
        return SASRecQueryEncoder(
            fiid=self.fiid, embed_dim=self.embed_dim,
            max_seq_len=train_data.config['max_seq_len'], n_head=self.config['head_num'],
            hidden_size=self.config['hidden_size'], dropout=self.config['dropout_rate'],
            activation=self.config['activation'], n_layer=self.config['layer_num'],
            item_encoder=self.item_encoder,
            user_feat_dim=train_data.config['user_feat_dim'] if 'user_feat_dim' in train_data.config.keys() else None,
            attribute_norm=self.attribute_loss_weight > 0
        )


    def _get_score_func(self):
        r"""InnerProduct is used as the score function."""
        return scorer.InnerProductScorer()


    def _get_loss_func(self):
        r"""SoftmaxLoss is used as the loss function."""
        return loss_func.BinaryCrossEntropyLoss()
        

    def _get_sampler(self, train_data):
        r"""Uniform sampler is used as negative sampler."""
        return sampler.UniformSampler(train_data.num_items-1)