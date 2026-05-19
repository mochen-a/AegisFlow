# AegisFlow

## 启动

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

创建 `.env`

```env
OPENAI_API_KEY=你的OpenAIKey
```

### 3. 启动服务

```bash
uvicorn app:app --reload
```

### 4. Swagger

http://127.0.0.1:8000/docs

