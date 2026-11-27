FROM python:3.12-slim-trixie

RUN apt-get update && apt-get install -y --no-install-recommends \
    pandoc \
    curl \
    docker.io \
    epubcheck \
    default-jre-headless \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/* \
    && printf "#!/bin/sh\nexec java -jar /usr/share/java/epubcheck.jar \"\$@\"\n" > /usr/local/bin/epubcheck \
    && chmod +x /usr/local/bin/epubcheck

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "5000"]
