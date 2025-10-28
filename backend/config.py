# Auto-generated config for DeepSeek OCR
BASE_SIZE = 1024
IMAGE_SIZE = 640
CROP_MODE = True
MIN_CROPS = 2
MAX_CROPS = 6
MAX_CONCURRENCY = 10
NUM_WORKERS = 32
PRINT_NUM_VIS_TOKENS = False
SKIP_REPEAT = True

MODEL_PATH = r'/data/model/DeepSeek-OCR'
INPUT_PATH = r'/data/H2017871/workspace/Aug/code/DeepSeek-OCR-Web/workspace/uploads/user_upload_20251028_084005_91008875.pdf'
OUTPUT_PATH = r'/data/H2017871/workspace/Aug/code/DeepSeek-OCR-Web/workspace/results/ocr_task_96f15eb7_20251028_084007_b0d8f5c3'
PROMPT = """<image>
<|grounding|>Convert the document to markdown."""

from transformers import AutoTokenizer
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)