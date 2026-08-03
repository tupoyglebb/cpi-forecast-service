# Многостадийная сборка: колёса собираются в builder, в финальный образ
# попадают только установленные пакеты и код. Так образ меньше, а компилятор
# и заголовочные файлы не уезжают в продакшн.
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Сначала только метаданные проекта: слой с зависимостями кэшируется и не
# пересобирается при каждом изменении исходников.
COPY pyproject.toml README.md ./
COPY forecasting/__init__.py forecasting/__init__.py
COPY app/__init__.py app/__init__.py

RUN pip install --prefix=/install .

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Сервис не должен работать от root
RUN useradd --create-home --uid 1000 appuser

WORKDIR /srv

COPY --from=builder /install /usr/local
COPY app/ app/
COPY forecasting/ forecasting/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
