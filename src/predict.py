import torch
import config
from tokenizer import ChineseTokenizer, EnglishTokenizer
from module import TranslateModel


def predict_batch(user_input, zh_tokenizer, en_tokenizer, model, device):
    model.eval()
    with torch.no_grad():
        # 掩码
        src_padding_mask = (user_input == zh_tokenizer.pad_token_id)
        # 编码层
        memory = model.encoder(user_input, src_padding_mask)
        # 解码层
        batch_size = user_input.shape[0]
        # 数据准备 第一个时间步
        decoder_input = torch.full((batch_size, 1), en_tokenizer.sos_token_id, device=device)
        # 输出数据
        predict_list = [[] for _ in range(batch_size)]
        is_end = [False for _ in range(batch_size)]
        for t in range(config.SEQ_LEN):
            tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_input.shape[1]).to(device)
            tgt_padding_mask = (decoder_input == en_tokenizer.pad_token_id)
            decoder_out = model.decoder(decoder_input, memory, tgt_mask, tgt_padding_mask, src_padding_mask)
            # 输出为一个时间步的所有输出，取最后一个输出
            last_decoder_output = decoder_out[:, -1, :]  # [batch_size,vocab_size]
            # 一批概率分布，贪心解码，取最大的
            predict_indexes = torch.argmax(last_decoder_output, dim=-1, keepdim=True)
            # predict_indexes [batch_size,vocab_size]
            # 处理中间生成的输出
            for i in range(batch_size):
                if is_end[i]:
                    continue
                if predict_indexes[i].item() == en_tokenizer.eos_token_id:
                    is_end[i] = True
                    continue
                predict_list[i].append(predict_indexes[i].item())

            if all(is_end):
                break

            decoder_input = torch.cat([decoder_input, predict_indexes], dim=1)

        return predict_list


def predict(user_input, zh_tokenizer, en_tokenizer, model, device):
    # 中文输入转换为id
    input_index = zh_tokenizer.encode(user_input, config.SEQ_LEN)
    user_input = torch.tensor([input_index]).to(device)  # [batch_size，seq_len]
    # 批量预测
    predict_list = predict_batch(user_input, zh_tokenizer, en_tokenizer, model, device)
    res = predict_list[0]
    return en_tokenizer.decode(res)


def run_predict():
    # 准备资源
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 准备分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESS_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESS_DIR / 'en_vocab.txt')
    # 模型创建
    model = TranslateModel(zh_vocab_size=zh_tokenizer.vocab_size,
                           en_vocab_size=en_tokenizer.vocab_size,
                           zh_padding_index=zh_tokenizer.pad_token_id,
                           en_padding_index=en_tokenizer.pad_token_id).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt'))

    print('请输入中文：【按q或quit退出】')
    while True:
        user_input = input('请输入>')
        if user_input in ['q', 'quit']:
            break
        if user_input.strip() == '':
            continue
        # 预测
        res = predict(user_input, zh_tokenizer, en_tokenizer, model, device)
        print('翻译为：', res)


if __name__ == '__main__':
    run_predict()
