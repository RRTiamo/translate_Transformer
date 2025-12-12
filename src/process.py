from unittest.mock import inplace

import pandas as pd
from sklearn.model_selection import train_test_split
from tokenizer import EnglishTokenizer, ChineseTokenizer

import config


def process():
    print("========== 数据预处理开始 ==========")
    # 读取数据文件
    df = pd.read_csv(config.RAW_DIR / 'cmn.txt', sep='\t', usecols=[0, 1], names=['en', 'zh'],
                     encoding='utf-8', header=None)
    # 过滤空数据 ne not equal
    df = df.dropna()
    # df = df[df['en'].str.strip().ne('') & df['zh'].str.strip().ne('')]
    print(df.head())
    # 划分数据集
    train_df, test_df = train_test_split(df, test_size=0.2)
    print(train_df.head())
    # 构建词表
    ChineseTokenizer.build_vocab(train_df['zh'], config.PROCESS_DIR / 'zh_vocab.txt')
    EnglishTokenizer.build_vocab(train_df['en'], config.PROCESS_DIR / 'en_vocab.txt')
    # 构建分词器对象
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESS_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESS_DIR / 'en_vocab.txt')
    # 计算词长度
    # zh_lens = train_df['zh'].apply(lambda x:len(zh_tokenizer.tokenizer(x))).max()
    # en_lens = train_df['en'].apply(lambda x:len(en_tokenizer.tokenizer(x))).max()
    # print(f'中文最大长度为：{zh_lens}，英文最大长度为：{en_lens}') 44 36

    # 保存数据集
    train_df['zh'] = train_df['zh'].apply(lambda x: zh_tokenizer.encode(x, config.SEQ_LEN, False))
    train_df['en'] = train_df['en'].apply(lambda x: en_tokenizer.encode(x, config.SEQ_LEN, True))
    train_df.to_json(config.PROCESS_DIR / 'index_train.jsonl', orient='records', lines=True)

    test_df['zh'] = test_df['zh'].apply(lambda x: zh_tokenizer.encode(x, config.SEQ_LEN, False))
    test_df['en'] = test_df['en'].apply(lambda x: en_tokenizer.encode(x, config.SEQ_LEN, True))
    test_df.to_json(config.PROCESS_DIR / 'index_test.jsonl', orient='records', lines=True)
    print("========== 数据预处理结束 ==========")


if __name__ == '__main__':
    process()
