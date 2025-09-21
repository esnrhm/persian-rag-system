# RAG System - سیستم پرسش و پاسخ مبتنی بر بازیابی اطلاعات

A Retrieval-Augmented Generation (RAG) system built with Ollama, Qdrant, and FastAPI for querying documents in Persian and other languages.

سیستم پرسش و پاسخ هوشمند مبتنی بر بازیابی اطلاعات که با استفاده از Ollama، Qdrant و FastAPI برای جستجو در اسناد فارسی و سایر زبان‌ها ساخته شده است.

## 🚀 Quick Start - شروع سریع

### Prerequisites - پیش‌نیازها

- Docker & Docker Compose
- Python 3.8+
- Git

### 1. Setup Environment - راه‌اندازی محیط

```bash
# Clone repository - کپی کردن مخزن
git clone <your-repo-url>
cd rag

# Install dependencies - نصب وابستگی‌ها
pip install -r requirement.txt

# Start services - شروع سرویس‌ها
docker-compose up -d
```

### 2. Download Models - دانلود مدل‌ها

```bash
# Pull required models - دانلود مدل‌های مورد نیاز
docker exec -it ollama_2 ollama pull nomic-embed-text
docker exec -it ollama_2 ollama pull gemma3
```

### 3. Ingest Documents - وارد کردن اسناد

#### Example with test.txt - مثال با فایل test.txt

```bash
python ingest_book.py \
    --input test.txt \
    --book-id "aftab-rules" \
    --title "آیین‌نامه مرکز فرهنگی آفتاب" \
    --lang fa
```

#### Example with test.pdf - مثال با فایل test.pdf

```bash
python ingest_book.py \
    --input test.pdf \
    --book-id "sample-pdf" \
    --title "نمونه سند PDF" \
    --lang fa
```

### 4. Start API Server - شروع سرور API

```bash
uvicorn ask:app --host 0.0.0.0 --port 8000 --reload
```

## 📖 Usage Examples - مثال‌های استفاده

### API Endpoints - نقاط پایانی API

#### 1. Health Check - بررسی سلامت سیستم

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "ollama": true,
  "qdrant": true,
  "collection": "books"
}
```

#### 2. Ask Question - پرسیدن سوال

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "id": "aftab-rules",
    "question": "هدف این آیین‌نامه چیست؟"
  }'
```

**Response:**
```json
{
  "answer": "هدف این آیین‌نامه، تنظیم حضور، مشارکت و بهره‌مندی از خدمات مرکز فرهنگی آفتاب بر اساس شرایط سنی، شغلی و اجتماعی مراجعان است.",
  "citations": ["[page 1]"],
  "hits": 6
}
```

#### 3. Stream Response - پاسخ جریانی

```bash
curl -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{
    "id": "aftab-rules",
    "question": "ماده ۲ در مورد چه کسانی صحبت می‌کند؟"
  }'
```

### Python Client Example - مثال کلاینت پایتون

```python
import requests

# Configuration - تنظیمات
API_BASE = "http://localhost:8000"
BOOK_ID = "aftab-rules"

def ask_question(question: str):
    response = requests.post(
        f"{API_BASE}/ask",
        json={"id": BOOK_ID, "question": question}
    )
    return response.json()

# Example usage - مثال استفاده
result = ask_question("آیین‌نامه شامل چه کسانی می‌شود؟")
print(f"Answer: {result['answer']}")
print(f"Citations: {result['citations']}")
```

### JavaScript/Web Client - کلاینت وب

```javascript
async function askQuestion(bookId, question) {
  const response = await fetch('http://localhost:8000/ask', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      id: bookId,
      question: question
    })
  });
  
  return await response.json();
}

// Example usage - مثال استفاده
askQuestion('aftab-rules', 'هدف این آیین‌نامه چیست؟')
  .then(result => {
    console.log('Answer:', result.answer);
    console.log('Citations:', result.citations);
  });
```

## ⚙️ Configuration - پیکربندی

### config.json Structure - ساختار فایل تنظیمات

```json
{
  "ollama_host": "http://localhost:11433",
  "embed_model": "nomic-embed-text",
  "gen_model": "gemma3",
  "qdrant_host": "localhost",
  "qdrant_port": 6333,
  "collection": "books",
  "chunk_max_chars": 900,
  "chunk_overlap_chars": 140,
  "top_k": 6,
  "temperature": 0.0,
  "max_new_tokens": 1000
}
```

### Key Parameters - پارامترهای کلیدی

- **chunk_max_chars**: Maximum characters per text chunk - حداکثر کاراکتر در هر بخش متن
- **chunk_overlap_chars**: Overlap between chunks - همپوشانی بین بخش‌های متن
- **top_k**: Number of retrieved chunks - تعداد بخش‌های بازیابی شده
- **temperature**: Model creativity (0.0 = deterministic) - خلاقیت مدل (۰ = قطعی)

## 📁 Supported File Formats - فرمت‌های فایل پشتیبانی شده

| Format | Extension | Description |
|--------|-----------|-------------|
| PDF | `.pdf` | Adobe PDF documents |
| Text | `.txt` | Plain text files |
| EPUB | `.epub` | E-book format |
| Word | `.docx` | Microsoft Word documents |

## 🔧 Advanced Usage - استفاده پیشرفته

### Multiple Books - چندین کتاب

```bash
# Ingest multiple documents - وارد کردن چندین سند
python ingest_book.py --input book1.pdf --book-id "book-1" --title "کتاب اول"
python ingest_book.py --input book2.txt --book-id "book-2" --title "کتاب دوم"

# Query specific book - جستجو در کتاب خاص
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"id": "book-1", "question": "سوال شما"}'
```

### Custom Chunking Strategy - استراتژی سفارشی تکه‌بندی

Modify `config.json` for domain-specific chunking:
```json
{
  "split_strategy": "regex",
  "split_regex": "(?=\\b(فصل|ماده|تبصره)\\b)",
  "chunk_max_chars": 1200,
  "chunk_overlap_chars": 200
}
```

### Model Selection - انتخاب مدل

Available models in your system:
- **Embedding**: `nomic-embed-text`, `mxbai-embed-large`
- **Generation**: `gemma3`, `deepseek-r1`, `llama3`

```bash
# List available models - لیست مدل‌های موجود
docker exec -it ollama_2 ollama list
```

## 🐛 Troubleshooting - عیب‌یابی

### Common Issues - مشکلات رایج

1. **Ollama not responding**:
   ```bash
   docker logs ollama_2
   docker restart ollama_2
   ```

2. **Qdrant connection failed**:
   ```bash
   docker logs qdrant
   curl http://localhost:6333/collections
   ```

3. **Model not found**:
   ```bash
   docker exec -it ollama_2 ollama pull <model-name>
   ```

4. **Empty responses**:
   - Check if documents are properly ingested
   - Verify book-id matches ingested documents
   - Review chunk content in Qdrant dashboard

### Monitoring - نظارت

Access Qdrant dashboard:
```
http://localhost:6333/dashboard
```

Check API documentation:
```
http://localhost:8000/docs
```

## 📊 Performance Tips - نکات عملکرد

1. **Chunk Size**: Adjust based on your content type
2. **Top-K**: Increase for broader context, decrease for precision
3. **Temperature**: Use 0.0 for factual answers, higher for creative responses
4. **Model Choice**: Larger models = better quality, slower response

## 🔐 Security Considerations - ملاحظات امنیتی

- API has no authentication by default
- Qdrant dashboard is publicly accessible
- Consider using environment variables for sensitive configs
- Add rate limiting for production use

## 📝 API Schema - طرحواره API

### Request Models - مدل‌های درخواست

```python
class AskIn(BaseModel):
    id: str          # Book identifier
    question: str    # User question
```

### Response Models - مدل‌های پاسخ

```python
class AskOut(BaseModel):
    answer: str           # Generated answer
    citations: List[str]  # Source page references
    hits: int            # Number of retrieved chunks
```

## 🚀 Production Deployment - استقرار تولید

### Docker Production Setup - راه‌اندازی تولید با Docker

```yaml
# docker-compose.prod.yml
services:
  ollama_2:
    image: ollama/ollama:latest
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    
  qdrant:
    image: qdrant/qdrant:latest
    volumes:
      - qdrant_storage:/qdrant/storage
    
  api:
    build: .
    environment:
      - OLLAMA_HOST=http://ollama_2:11434
      - QDRANT_HOST=qdrant
    ports:
      - "8000:8000"

volumes:
  qdrant_storage:
```

### Environment Variables - متغیرهای محیطی

```bash
export OLLAMA_HOST="http://localhost:11433"
export QDRANT_HOST="localhost"
export QDRANT_PORT="6333"
export COLLECTION_NAME="books"
```

## 📚 Contributing - مشارکت

1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature-name`
5. Submit pull request

## 📄 License - مجوز

This project is licensed under MIT License.

---

