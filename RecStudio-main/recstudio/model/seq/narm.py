import imp
from re import M
import torch
from typing import List
from recstudio.model import basemodel, loss_func, scorer, module
from recstudio.data import dataset

r"""
Paper Reference:
##################
    Jing Li, et al. "Neural Attentive Session-based Recommendation" in CIKM 2017.
    https://dl.acm.org/doi/10.1145/3132847.3132926
"""



class NARMQueryEncoder(torch.nn.Module):
    
    def __init__(self, fiid, embed_dim, hidden_size, layer_num, dropout_rate: List, item_encoder=None, user_feat_dim=None, attribute_norm=False) -> None:
        super().__init__()
        self.attribute_norm = attribute_norm
        self.fiid = fiid
        self.item_encoder = item_encoder
        self.gru_layer = torch.nn.Sequential(
            self.item_encoder,
            torch.nn.Dropout(dropout_rate[0]),
            module.GRULayer(
                input_dim = embed_dim,
                output_dim = hidden_size,
                num_layer = layer_num,
            )
        )
        self.gather_layer = module.SeqPoolingLayer(pooling_type='last')
        self.attn_layer = module.AttentionLayer(q_dim=hidden_size, mlp_layers=[hidden_size], bias=False)

        self.fc = torch.nn.Sequential(
            torch.nn.Dropout(dropout_rate[1]),
            torch.nn.Linear(hidden_size*2, embed_dim, bias=False)
        )

        ####################################################################################
        if user_feat_dim is not None:
            self.user_feat_names = list(user_feat_dim.keys())
            self.user_feat_emb = torch.nn.ModuleList([
                torch.nn.Embedding(user_feat_dim[feat_name], embed_dim) for feat_name in self.user_feat_names
            ])
        ####################################################################################

    
    def forward(self, batch):
        gru_vec =  self.gru_layer(batch['in_'+ self.fiid])
        c_global = h_t = self.gather_layer(gru_vec, batch['seqlen']) # B x H

        c_local = self.attn_layer(query=h_t.unsqueeze(1), key=gru_vec, value=gru_vec, \
            key_padding_mask=batch['in_'+ self.fiid]==0, need_weight=False).squeeze(1)  # B x H

        c = torch.cat((c_global, c_local), dim=1)   # B x 2H
        query = self.fc(c)   # B x D

        if hasattr(self, 'user_feat_emb') and not self.attribute_norm:
            feat_emb = None
            for i in range(len(self.user_feat_names)):
                feat_name = self.user_feat_names[i]
                feat_encoder = self.user_feat_emb[i]
                if feat_emb is None:
                    feat_emb = feat_encoder(batch[feat_name]).squeeze()
                else:
                    feat_emb += feat_encoder(batch[feat_name]).squeeze()
            return query + feat_emb / len(self.user_feat_names)
        else:
            return query



class NARM(basemodel.BaseRetriever):
    r""" NARM a hybrid encoder with an attention mechanism to model the user’s sequential behavior
    and capture the user’s main purpose in the current session, which are combined as a unified
    session representation later.

    Model hyper parameters:
        - ``embed_dim(int)``: The dimension of embedding layers. Default: ``64``.
        - ``hidden_size(int)``: The output size of GRU layer. Default: ``128``.
        - ``dropout_rate(list[float])``:  The dropout probablity of two dropout layers: the first
         | is after item embedding layer, the second is between the GRU layer and the bi-linear
         | similarity layer. Default: ``[0.25, 0.5]``.
        - ``layer_num(int)``: The number of layers for the GRU. Default: ``1``.
    """

    def _get_dataset_class(self):
        r"""SeqDataset is used for NARM."""
        return dataset.SeqDataset


    def _get_query_encoder(self, train_data):
        return NARMQueryEncoder(
            fiid=self.fiid,
            embed_dim=self.config['embed_dim'],
            hidden_size=self.config['hidden_size'],
            layer_num=self.config['layer_num'],
            dropout_rate=self.config['dropout_rate'],
            item_encoder=self.item_encoder,
            user_feat_dim=train_data.config['user_feat_dim'] if 'user_feat_dim' in train_data.config.keys() else None,
            attribute_norm=self.attribute_loss_weight > 0
        )


    def _get_score_func(self):
        r"""InnerProduct is used as the score function."""
        return scorer.InnerProductScorer()


    def _get_loss_func(self):
        r"""SoftmaxLoss is used as the loss function."""
        return loss_func.SoftmaxLoss()


    def _get_sampler(self, train_data):
        return None
