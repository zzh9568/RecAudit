import torch
from recstudio.ann import sampler
from recstudio.data import dataset
from recstudio.model import basemodel, loss_func, module, scorer

r"""
GRU4Rec
############

Paper Reference:
    Balazs Hidasi, et al. "Session-Based Recommendations with Recurrent Neural Networks" in ICLR2016.
    https://arxiv.org/abs/1511.06939
"""

class GRU4RecQueryEncoder(torch.nn.Module):
    def __init__(self, fiid, dropout_rate, hidden_size, layer_num, embed_dim, item_encoder, user_feat_dim=None, attribute_norm=False) -> None:
        super().__init__()
        self.attribute_norm = attribute_norm
        self.vstacklayer=module.VStackLayer(
            module.HStackLayer(
                module.VStackLayer(
                    module.LambdaLayer(lambda x: x['in_'+fiid]),
                    item_encoder,
                    torch.nn.Dropout(dropout_rate),
                    module.GRULayer(embed_dim, hidden_size, layer_num),
                ),
                module.LambdaLayer(lambda_func=lambda x: x['seqlen']),
            ),
            module.SeqPoolingLayer(pooling_type='last'),
            torch.nn.Linear(hidden_size, embed_dim)
        )
        if user_feat_dim is not None:
            self.user_feat_names = list(user_feat_dim.keys())
            self.user_feat_emb = torch.nn.ModuleList([
                torch.nn.Embedding(user_feat_dim[feat_name], embed_dim) for feat_name in self.user_feat_names
            ])
        
    def forward(self, batch):
        if hasattr(self, 'user_feat_emb') and not self.attribute_norm:
            feat_emb = None
            for i in range(len(self.user_feat_names)):
                feat_name = self.user_feat_names[i]
                feat_encoder = self.user_feat_emb[i]
                if feat_emb is None:
                    feat_emb = feat_encoder(batch[feat_name]).squeeze()
                else:
                    feat_emb += feat_encoder(batch[feat_name]).squeeze()
            return self.vstacklayer(batch) + feat_emb / len(self.user_feat_names)
        
        else:
            return self.vstacklayer(batch)

class GRU4Rec(basemodel.BaseRetriever):
    r"""
    GRU4Rec apply RNN in Recommendation System, where sequential behavior of user is regarded as input
    of the RNN.
    """

    def _get_dataset_class(self):
        r"""The dataset is SeqDataset."""
        return dataset.SeqDataset

    
    # def _get_query_encoder(self, train_data):
    #     return module.VStackLayer(
    #         module.HStackLayer(
    #             module.VStackLayer(
    #                 module.LambdaLayer(lambda x: x['in_'+self.fiid]),
    #                 self.item_encoder,
    #                 torch.nn.Dropout(self.config['dropout_rate']),
    #                 module.GRULayer(self.embed_dim, self.config['hidden_size'], self.config['layer_num'] ),
    #             ),
    #             module.LambdaLayer(lambda_func=lambda x: x['seqlen']),
    #         ),
    #         module.SeqPoolingLayer(pooling_type='last'),
    #         torch.nn.Linear(self.config['hidden_size'], self.embed_dim)
    #     )

    def _get_query_encoder(self, train_data):
        return GRU4RecQueryEncoder(
            fiid=self.fiid,
            dropout_rate=self.config['dropout_rate'], 
            hidden_size=self.config['hidden_size'], 
            layer_num=self.config['layer_num'], 
            embed_dim=self.embed_dim,
            item_encoder=self.item_encoder,
            user_feat_dim=train_data.config['user_feat_dim'] if 'user_feat_dim' in train_data.config.keys() else None,
            attribute_norm=self.attribute_loss_weight > 0
        )
    
    def _get_score_func(self):
        return scorer.InnerProductScorer()


    def _get_loss_func(self):
        r"""SoftmaxLoss is used as the loss function."""
        return loss_func.BPRLoss()


    def _get_sampler(self, train_data):
        return sampler.UniformSampler(train_data.num_items-1)
