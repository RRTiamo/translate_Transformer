from pathlib import Path

# __file__为当前文件的目录
ROOT_DIR = Path(__file__).parent.parent

# 目录
PROCESS_DIR = ROOT_DIR / 'data' / 'processed'
RAW_DIR = ROOT_DIR / 'data' / 'raw'
LOGS_DIR = ROOT_DIR / 'logs'
MODELS_DIR = ROOT_DIR / 'models'

# 模型参数
DIM_MODEL = 128 # 512对于小数据而言是过拟合的
NUM_ENCODER_LAYER = 2
NUM_DECODER_LAYER = 2
NUM_HEAD = 4

# 训练参数
SEQ_LEN = 32
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
EPOCHS = 30
