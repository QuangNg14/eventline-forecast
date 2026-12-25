# The forecast service only; it needs no packages. Mount a directory holding the two files at /data.
FROM python:3.13-slim
WORKDIR /app
COPY forecast/ forecast/
USER 65534:65534
EXPOSE 8080
ENTRYPOINT ["python", "-B", "-m", "forecast", "serve", "/data/events.csv", "/data/model-v1.json", "--host", "0.0.0.0"]
