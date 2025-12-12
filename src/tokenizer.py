from abc import abstractmethod, ABC

import nltk
from nltk import word_tokenize, TreebankWordDetokenizer
from tqdm import tqdm


# 下载完可以注释
# nltk.download('punkt_tab') #  C:\Users\24770\AppData\Roaming\nltk_data...

class BaseTokenizer(ABC):
    """
    自定义分词器
    """
    unk_token = '<unk>'
    pad_token = '<pad>'
    sos_token = '<sos>'
    eos_token = '<eos>'

    def __init__(self, vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)

        self.word2index = {word: index for index, word in enumerate(vocab_list)}
        self.index2word = {index: word for index, word in enumerate(vocab_list)}

        self.unk_token_id = self.word2index[self.unk_token]
        self.pad_token_id = self.word2index[self.pad_token]
        self.sos_token_id = self.word2index[self.sos_token]
        self.eos_token_id = self.word2index[self.eos_token]

    @staticmethod
    @abstractmethod
    def tokenizer(sentence):  # 分词 变为私有方法
        pass

    # 大于seq_len截断，小于seq_len填充 编码器
    def encode(self, sentence, seq_len, is_add=False):  # 转换为index_list 在句子前后加上sos和eos
        word_list = self.tokenizer(sentence)

        # 添加sos和eos
        if is_add:
            if len(word_list) == seq_len - 2:
                word_list = [self.sos_token] + word_list + [self.eos_token]
            elif len(word_list) > seq_len - 2:  # 256 > 126
                # 截断
                word_list = word_list[0:seq_len - 2]
                word_list = [self.sos_token] + word_list + [self.eos_token]
            else:
                # 在后面填充
                word_list = [self.sos_token] + word_list + [self.eos_token] + [self.pad_token] * (
                        seq_len - 2 - len(word_list))

        # 不添加sos和eos
        else:
            if len(word_list) > seq_len:
                # 截断
                word_list = word_list[0:seq_len]
            elif len(word_list) < seq_len:
                # 在后面填充
                word_list = word_list + [self.pad_token] * (seq_len - len(word_list))
        return [self.word2index.get(word, self.unk_token_id) for word in word_list]

    @abstractmethod  # 解码
    def decode(self, index_list):
        pass

    @classmethod
    def from_vocab(cls, vocab_file_path):  # 创建对象方法
        # 加载词表
        with open(vocab_file_path, 'r', encoding='utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]

        return cls(vocab_list)

    # 构建词表
    @classmethod
    def build_vocab(cls, sentence, vocab_file_path):
        # 基于训练集构建词表映射，id到词
        vocab = set()
        for sentence in tqdm(sentence, desc='构建词表'):
            for word in cls.tokenizer(sentence):
                if word.strip() != '':  # 去除不可见字符（空格和\t）
                    vocab.add(word)

        # 处理未登录词unk和填充词pad 加入填充词
        vocab_list = [cls.pad_token, cls.unk_token, cls.sos_token, cls.eos_token] + list(vocab)
        # 保存词表
        with open(vocab_file_path, 'w', encoding='utf8') as f:
            for word in vocab_list:
                f.write(word + '\n')
        print("词表保存完成")


class ChineseTokenizer(BaseTokenizer):
    @staticmethod
    def tokenizer(sentence):
        return list(sentence)  # 按字切词

    def decode(self, index_list):
        word_list = [self.index2word[index] for index in index_list]
        return ''.join(word_list)


class EnglishTokenizer(BaseTokenizer):
    @staticmethod
    def tokenizer(sentence):
        return word_tokenize(sentence)

    def decode(self, index_list):
        word_list = [self.index2word[index] for index in index_list]
        return TreebankWordDetokenizer().detokenize(word_list)


if __name__ == '__main__':
    print(ChineseTokenizer.tokenizer("我喜欢乘坐地铁"))
    # Resource punkt_tab not found 报错下载资源即可 第七行添加代码
    print(EnglishTokenizer.tokenizer("I'm very happy"))
