# LLM-CiteCraft inference/serving image (CPU). Build:  docker build -t llm-citecraft .
# Serve a trained model:
#   docker run -p 8000:8000 -v $PWD/models:/app/models -v $PWD/predictions:/app/predictions llm-citecraft \
#          python deploy/serve.py --model models/arxiv.pt --pred predictions/arxiv --host 0.0.0.0 --port 8000
# Full pipeline (needs data and, for the full method, an LLM key):
#   docker run -e ANTHROPIC_API_KEY=... -e INPUT=data/raw/arxiv.json -e NAME=arxiv -v $PWD/data:/app/data \
#          -v $PWD/models:/app/models -v $PWD/predictions:/app/predictions -p 8000:8000 llm-citecraft
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir numpy pandas scikit-learn scipy matplotlib sentence-transformers anthropic openai
COPY . /app
EXPOSE 8000
CMD ["bash", "deploy/pipeline.sh"]
