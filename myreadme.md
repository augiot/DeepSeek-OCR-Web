# 1️⃣ 创建虚拟环境
uv init 
uv venv -p 3.12.9 [环境名称]
source .venv/bin/activate

# 2️⃣ 安装 PyTorch (CUDA 11.8)
uv add torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://mirrors.aliyun.com/pypi/simple/

# 3️⃣ 安装 vLLM
uv add vllm（为啥直接是0.8.5）

# 4️⃣ 安装 Python 项目依赖
requirments中的依赖库去掉！
transformers==4.46.3
tokenizers==0.20.3 去掉
cat requirements.txt | xargs uv add
uv add flash-attn==2.7.3 --no-build-isolation

# 5️⃣ 自动下载模型
uv pip install modelscope
mkdir -p ./deepseek-ocr
modelscope download --model deepseek-ai/DeepSeek-OCR --local_dir ./deepseek-ocr

# 6️⃣ 安装 Node.js（离线优先）

sudo mkdir -p /usr/local/lib/nodejs
packages/node-v22.21.0-linux-x64.tar.xz
SUDO tar -xJvf packages/node-v22.21.0-linux-x64.tar.xz -C /usr/local/lib/nodejs
export PATH=/usr/local/lib/nodejs/node-v22.21.0-linux-x64/bin:$PATH
        echo "export PATH=/usr/local/lib/nodejs/node-v22.21.0-linux-x64/bin:\$PATH" >> ~/.bashrc
        source ~/.bashrc

# 7️⃣ 配置 npm 国内镜像 + 安装前端依赖
npm config set registry https://registry.npmmirror.com

# 8️⃣ 创建 .env 文件

# 获取当前项目根目录的绝对路径
PROJECT_DIR=$(pwd)
MODEL_DIR="${PROJECT_DIR}/deepseek-ocr"


# 启动


# 1️⃣ 激活虚拟环境
source .venv/bin/activate

# 2️⃣ 启动后端服务

cd backend || cd .
nohup uvicorn main:app --host 0.0.0.0 --port 8002 --reload > ../backend.log 2>&1 &
cd ..

# 3️⃣ 启动前端服务
FRONTEND_PORT=3000

cd frontend
nohup npm run dev -- --host > ../frontend.log 2>&1 &
FRONT_PID=$!
echo -e "${GREEN}✅ 前端已启动 (PID: $FRONT_PID)，日志写入 frontend.log${RESET}"
cd ..

# 4️⃣ 启动完成信息
wait
