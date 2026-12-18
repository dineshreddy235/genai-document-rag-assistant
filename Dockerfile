FROM python:3.12-slim
WORKDIR /app
COPY rag_assistant ./rag_assistant
COPY data ./data
COPY eval ./eval
EXPOSE 8000
CMD ["python", "-m", "rag_assistant", "serve", "--host", "0.0.0.0", "--port", "8000"]
