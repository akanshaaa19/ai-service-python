FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy every .py in the app rather than naming files one by one. The previous
# file-by-file list silently dropped graph.py/tools.py and the container
# crash-looped on ModuleNotFoundError the first time it was really rebuilt.
COPY *.py ./

EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
