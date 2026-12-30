FROM python:3.14-slim

WORKDIR /app

# LightGBM isn't needed here, only the app requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY templates/ templates/
COPY src/ src/
COPY artifacts/model.pkl artifacts/preprocessor.pkl artifacts/

EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--threads", "4", "app:app"]