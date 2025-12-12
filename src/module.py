import math

import torch
from torch import nn

import config


# 位置编码
class PositionEncoder(nn.Module):
    def __init__(self, dim_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, dim_model)
        # 计算位置编码
        for pos in range(max_len):
            for _2i in range(0, dim_model, 2):
                pe[pos, _2i] = math.sin(pos / math.pow(10000, _2i / dim_model))
                pe[pos, _2i + 1] = math.cos(pos / math.pow(10000, _2i / dim_model))

        self.register_buffer('pe', pe)

    def forward(self, X):
        # X.shape = [batch_size,seq_len,d_model]
        seq_len = X.shape[1]
        # pe = [ max_len,d_model]
        pe_part = self.pe[0:seq_len]  # 与register_buffer注册名一致
        # pe_part = [seq_len,d_model]
        X += pe_part
        return X


class TranslateModel(nn.Module):
    def __init__(self, zh_vocab_size, en_vocab_size, zh_padding_index, en_padding_index):
        super().__init__()
        # 编码embed
        self.src_embedding = nn.Embedding(num_embeddings=zh_vocab_size,
                                          embedding_dim=config.DIM_MODEL,
                                          padding_idx=zh_padding_index)
        # 解码embed
        self.tgt_embedding = nn.Embedding(num_embeddings=en_vocab_size,
                                          embedding_dim=config.DIM_MODEL,
                                          padding_idx=en_padding_index)
        # 位置编码
        self.position_encoder = PositionEncoder(dim_model=config.DIM_MODEL)
        # Transformer
        self.transformer = nn.Transformer(d_model=config.DIM_MODEL,
                                          nhead=config.NUM_HEAD,
                                          num_encoder_layers=config.NUM_ENCODER_LAYER,
                                          num_decoder_layers=config.NUM_DECODER_LAYER,
                                          batch_first=True)
        self.linear = nn.Linear(in_features=config.DIM_MODEL, out_features=en_vocab_size)
        # 采用默认值
        # dropout: float = 0.1,
        # activation: F.relu,
        # layer_norm_eps: float = 1e-5,

    # 编码层前向传播过程
    def encoder(self, src, src_padding_mask):
        # src = [batch_size,seq_len]
        src_embed = self.src_embedding(src)
        # 位置编码
        src_embed = self.position_encoder(src_embed)
        # src_embed = [batch_size, seq_len]
        # 编码
        memory = self.transformer.encoder(src_embed, src_key_padding_mask=src_padding_mask)
        return memory

    # 解码层前向传播过程
    def decoder(self, tgt, memory, tgt_mask, tgt_key_padding_mask, memory_key_padding_mask):
        # tgt = [batch_size,seq_len]
        tgt_embed = self.tgt_embedding(tgt)
        # 位置编码
        tgt_embed = self.position_encoder(tgt_embed)
        # tgt_embed = [batch_size, seq_len]
        output = self.transformer.decoder(tgt_embed, memory,
                                          tgt_mask=tgt_mask,
                                          tgt_key_padding_mask=tgt_key_padding_mask,
                                          memory_key_padding_mask=memory_key_padding_mask)
        # output = [batch_size,seq_len,d_model]
        output = self.linear(output)
        # output = [batch_size,seq_len,vocab_size]
        return output

    # Transformer前向传播流程
    def forward(self, src, src_padding_mask, tgt, tgt_mask, tgt_key_padding_mask):
        memory = self.encoder(src, src_padding_mask)
        # memory = [batch_size,seq_len,d_model]
        output = self.decoder(tgt=tgt, memory=memory, tgt_mask=tgt_mask,
                              tgt_key_padding_mask=tgt_key_padding_mask,
                              memory_key_padding_mask=src_padding_mask)
        # output = [batch_size,seq_len,d_model]
        return output


if __name__ == '__main__':
    # 打印模型摘要
    model = TranslateModel(zh_vocab_size=100, en_vocab_size=100, zh_padding_index=0, en_padding_index=1)
    print(model)
