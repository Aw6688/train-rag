FROM docker.1panel.live/library/python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --default-timeout=120 --index-url https://download.pytorch.org/whl/cpu torch && pip install transformers sentence-transformers -i https://pypi.tuna.tsinghua.edu.cn/simple && pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
COPY . .
EXPOSE 8030
CMD ["python", "-m", "uvicorn", "train_rag_query:app", "--host", "0.0.0.0", "--port", "8030"]
