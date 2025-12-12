import time
from itertools import chain

import torch
from torch import optim, nn
from torch.utils.tensorboard import SummaryWriter
from torch.xpu import device_of
from tqdm import tqdm

from src.dataset import get_dataloader
from tokenizer import ChineseTokenizer
import config
from module import TranslateModel


def train_one_epoch(dataloader, model, optimizer, loss_fn, device):
    model.train()
    total_loss = 0
    for inputs, targets in tqdm(dataloader, desc='训练'):
        inputs = inputs.to(device)  # [batch_size,seq_len]
        targets = targets.to(device)  # [batch_size,seq_len]
        # 输入pad_mask
        src_pad_mask = (inputs == model.src_embedding.padding_idx)
        # 目标
        tgt = targets[:, :-1]  # batch_size,seq_len-1
        # 目标注意力掩码
        tgt_mask = model.transformer.generate_square_subsequent_mask(inputs.shape[1] - 1).to(device)
        # 目标pad掩码
        tgt_pad_mask = (tgt == model.tgt_embedding.padding_idx)
        output = model(src=inputs, src_padding_mask=src_pad_mask,
                       tgt=tgt, tgt_mask=tgt_mask,
                       tgt_key_padding_mask=tgt_pad_mask)
        # output = [batch_size,seq_len-1,vocab_size]
        target = targets[:, 1:]
        # target [batch_size,seq_len-1]
        # 计算损失
        loss = loss_fn(output.reshape(-1, output.shape[-1]), target.reshape(-1))
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def train():
    print('========== 训练开始 ==========')
    # =============================== 准备资源 ===============================
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 分词器对象
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESS_DIR / 'zh_vocab.txt')
    en_tokenizer = ChineseTokenizer.from_vocab(config.PROCESS_DIR / 'en_vocab.txt')
    # 模型创建
    model = TranslateModel(zh_vocab_size=zh_tokenizer.vocab_size,
                           en_vocab_size=en_tokenizer.vocab_size,
                           zh_padding_index=zh_tokenizer.pad_token_id,
                           en_padding_index=en_tokenizer.pad_token_id).to(device)
    # 获取数据
    dataloader = get_dataloader()
    # 创建损失函数：忽略目标值的pad
    loss_fn = nn.CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_id)
    # 准备优化器 将两个参数合起来
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    # 创建写入器
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime("%Y-%m-%d-%H-%M-%S"))
    # =============================== 准备结束 ===============================
    # =============================== 训练开始 ===============================
    best_loss = float('inf')
    for epoch in range(1, config.EPOCHS + 1):
        print(f"========== Epoch {epoch} ==========")
        avg_loss = train_one_epoch(dataloader, model, optimizer, loss_fn, device)
        writer.add_scalar('Loss', avg_loss, epoch)
        print(f'avg_loss：{avg_loss}')
        if best_loss > avg_loss:
            best_loss = avg_loss
            # 保存模型
            torch.save(model.state_dict(), config.MODELS_DIR / 'model.pt')
            print('模型保存成功')
        else:
            print('模型未保存')
        # =============================== 训练结束 ===============================
    print('========== 训练结束 ==========')


if __name__ == '__main__':
    train()
